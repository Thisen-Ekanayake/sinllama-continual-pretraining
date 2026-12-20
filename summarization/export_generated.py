#!/usr/bin/env python3
"""Export every generated summary to summarization/generated/<name>.csv, one file per run, plus manifest.csv.

File name: <setting>_<task>_<language>_<model>_<decoding>[_<hardware>].csv
  setting   finetuned (QLoRA per task, full test set) | oneshot100 (no fine-tuning, 100-item sample)
  decoding  reported_no-penalty           the runs in the reports (beam 4, no n-gram blocking)
            retrained_no-penalty          M2DS Sinhala: the re-trained adapter without the constraint
            retrained_with-penalty        M2DS: the re-trained adapter with the output-only no-repeat constraint
            same-adapter_with-penalty     XL-Sum instruct_mix: the reported adapter re-decoded with it
            no-penalty / with-penalty     1-shot, without / with the constraint
  hardware  1-shot only: lab-4070ti (lab RTX 4070 Ti SUPER) or a40 (RunPod A40)
Columns: setting, task, language, model, decoding, hardware, id, prediction, reference, new_tokens, hit_cap.
`id` is the test index (M2DS, 1-shot samples) or the XL-Sum article id. Predictions are as generated (M2DS English
keeps the scraped BBC promo fragment the scorer removes). Sources are the original .jsonl files under results/data/.
"""
import csv, json
from pathlib import Path

R = Path("/ml/SinLlama_CPT/results/data")
OUT = Path(__file__).resolve().parent / "generated"
MODELS = ["llama-3-8b", "SinLlama_v01", "SinLlama_wiki_uc_gen_mix", "SinLlama_instruct_mix"]
LANG = {"si": "sinhala", "en": "english"}
COLS = ["setting", "task", "language", "model", "decoding", "hardware", "id", "prediction", "reference", "new_tokens", "hit_cap"]
HW = {"finetuned": "lab-4070ti"}

jobs = []   # (setting, task, lang, model, decoding, hardware, source path)
for lang in ["sinhala", "english"]:
    for m in MODELS:
        jobs.append(("finetuned", "m2ds", lang, m, "reported_no-penalty", "lab-4070ti",
                     R / f"instruct_mix_lab_4070ti_20261122/scoring/m2ds/{lang}/preds/{m}.jsonl"))
        if lang == "sinhala":
            jobs.append(("finetuned", "m2ds", lang, m, "retrained_no-penalty", "lab-4070ti",
                         R / f"m2ds_norep_lab_20261128/{lang}/{m}/test_preds.jsonl"))
        jobs.append(("finetuned", "m2ds", lang, m, "retrained_with-penalty", "lab-4070ti",
                     R / f"m2ds_norep_lab_20261128/{lang}/{m}/test_preds_norep.jsonl"))
    for m in MODELS + ["SinLlama_textbook_mix"]:
        jobs.append(("finetuned", "xlsum", lang, m, "reported_no-penalty", "lab-4070ti",
                     R / f"instruct_mix_lab_4070ti_20261122/scoring/xlsum/{lang}/preds/{m}.jsonl"))
    jobs.append(("finetuned", "xlsum", lang, "SinLlama_instruct_mix", "same-adapter_with-penalty", "lab-4070ti",
                 R / f"m2ds_norep_lab_20261128/xlsum/{lang}/SinLlama_instruct_mix_norep.jsonl"))
for task in ["m2ds", "xlsum"]:
    for l in ["si", "en"]:
        for m in MODELS:
            jobs.append(("oneshot100", task, LANG[l], m, "no-penalty", "lab-4070ti", R / f"sum100_1shot/out/{task}_{l}/{m}.jsonl"))
            jobs.append(("oneshot100", task, LANG[l], m, "with-penalty", "lab-4070ti", R / f"sum100_1shot/out_norep/{task}_{l}/{m}.jsonl"))
            jobs.append(("oneshot100", task, LANG[l], m, "no-penalty", "a40", R / f"sum100_1shot/pod_a40/out_pod_nopen/{task}_{l}/{m}.jsonl"))
            jobs.append(("oneshot100", task, LANG[l], m, "with-penalty", "a40", R / f"sum100_1shot/pod_a40/out_pod_norep/{task}_{l}/{m}.jsonl"))

OUT.mkdir(exist_ok=True)
manifest = []
for setting, task, lang, m, dec, hw, src in jobs:
    if not src.exists():
        continue
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    if task == "m2ds" or setting == "oneshot100":            # integer test index -> test order
        rows.sort(key=lambda r: int(r["id"]))
    name = f"{setting}_{task}_{lang}_{m}_{dec}" + (f"_{hw}" if setting == "oneshot100" else "") + ".csv"
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            w.writerow([setting, task, lang, m, dec, hw, r["id"], r["prediction"], r.get("reference", ""),
                        r.get("new_tokens", ""), r.get("hit_cap", "")])
    manifest.append({"file": name, "setting": setting, "task": task, "language": lang, "model": m, "decoding": dec,
                     "hardware": hw, "n": len(rows), "source": str(src.relative_to(R.parent.parent))})
with open(OUT / "manifest.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(manifest[0]))
    w.writeheader()
    w.writerows(manifest)
print(len(manifest), "files,", sum(x["n"] for x in manifest), "summaries ->", OUT)

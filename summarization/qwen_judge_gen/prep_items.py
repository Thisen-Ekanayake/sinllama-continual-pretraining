#!/usr/bin/env python3
"""Build the judge work list from summarization/generated/{english,sinhala_translated}/*.csv.

English: candidate = prediction, reference = reference (M2DS: the scraped BBC promo sentence removed from both).
Sinhala: candidate = prediction_translated, reference = reference_translated (the user's translations), source =
NLLB-200 3.3B si->en: M2DS from ../qwen_judge_full/translated_en.json (all 275 test clusters), 1-shot XL-Sum from
../qwen_judge/translated_en.json, fine-tuned XL-Sum (500 test articles) translated on the lab box (si_texts.json
written here, key src|xlsum_si_full|<id>, filled in by judge_gen.py).
Fine-tuned M2DS English is limited to the fixed 500-cluster sample (../qwen_judge_full/samples/m2ds_en_ids.json).
wrong_language for Sinhala is decided by a script check on the original Sinhala prediction.
Output: items.jsonl, si_texts.json.
"""
import csv, glob, json, os, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUM = HERE.parent
ROOT = SUM.parent
PROMO = re.compile(r"[^.!?]*best of our journalism in one place[.!?]?")
SI = re.compile("[඀-෿]")
LAT = re.compile("[A-Za-z]")
norm = lambda t: " ".join(t.split())


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def is_sinhala(t):
    s, l = len(SI.findall(t)), len(LAT.findall(t))
    return s > 0 and s >= l          # Sinhala script at least as frequent as Latin letters


def m2ds_src(doc):
    return "\n\n".join(f"Article {k}: {norm(a)}" for k, a in enumerate([d for d in doc.split("|||||") if d.strip()], 1))


# English sources
m2ds_en = jl(ROOT / "results/data/m2ds_lab_4070ti_20261031/data/english_test.json")
xl_en_full = {x["id"]: x for x in jl(ROOT / "xlsum_eval/english_XLSum_v2.0_sample/english_test.jsonl")}
xl_en_1shot = {str(x["id"]): x for x in json.load(open(SUM / "samples/xlsum_en.json", encoding="utf-8"))["items"]}
m2ds_en_ids = {str(i) for i in json.load(open(SUM / "qwen_judge_full/samples/m2ds_en_ids.json"))}
assert len(m2ds_en_ids) == 500
# Sinhala sources (NLLB)
T_full = {r["image_id"]: r["translated_answer_en"] for r in json.load(open(SUM / "qwen_judge_full/translated_en.json", encoding="utf-8"))["records"]}
T_1shot = {r["image_id"]: r["translated_answer_en"] for r in json.load(open(SUM / "qwen_judge/translated_en.json", encoding="utf-8"))["records"]}
xl_si_full = {x["id"]: x for x in jl(ROOT / "xlsum_eval/sinhala_XLSum_v2.0/sinhala_test.jsonl")}

items, si_texts, need = [], [], set()
for lang_dir in ["english", "sinhala_translated"]:
    for f in sorted(glob.glob(str(SUM / "generated" / lang_dir / "*.csv"))):
        name = Path(f).stem
        for r in csv.DictReader(open(f, encoding="utf-8", newline="")):
            setting, task, lang, i = r["setting"], r["task"], r["language"], r["id"]
            x = {"file": name, "id": i, "setting": setting, "task": task, "lang": lang,
                 "model": r["model"], "decoding": r["decoding"], "hardware": r["hardware"]}
            if lang == "english":
                if task == "m2ds":
                    if setting == "finetuned" and i not in m2ds_en_ids:
                        continue
                    src = m2ds_src(m2ds_en[int(i)]["document"])
                    clean = lambda t: norm(PROMO.sub(" ", t))
                else:
                    it = xl_en_full[i] if setting == "finetuned" else xl_en_1shot[i]
                    src, clean = norm(it["text"]), norm
                    assert norm(it["summary"]) == norm(r["reference"]), (name, i)
                x.update(source=src, reference=clean(r["reference"]), candidate=clean(r["prediction"]))
            else:
                if task == "m2ds":
                    src = "\n\n".join(f"Article {k}: {a}" for k, a in
                                      enumerate(T_full[f"src|m2ds_si|{i}"].split("\n\n"), 1))
                    x["source"] = src
                elif setting == "oneshot100":
                    x["source"] = T_1shot[f"src|xlsum_si|{i}"]
                else:
                    key = f"src|xlsum_si_full|{i}"
                    x["source"], x["source_key"] = None, key
                    if key not in need:
                        need.add(key)
                        si_texts.append({"image_id": key, "question": "", "generated_answer": norm(xl_si_full[i]["text"])})
                cand = r["prediction_translated"] if r["prediction"].strip() else ""
                x.update(reference=norm(r["reference_translated"]), candidate=norm(cand),
                         wrong_language_script=bool(r["prediction"].strip()) and not is_sinhala(r["prediction"]))
            items.append(x)

with open(HERE / "items.jsonl", "w", encoding="utf-8") as fo:
    for x in items:
        fo.write(json.dumps(x, ensure_ascii=False) + "\n")
json.dump({"meta": {}, "records": si_texts}, open(HERE / "si_texts.json", "w", encoding="utf-8"), ensure_ascii=False)
from collections import Counter
print(len(items), "items,", len(si_texts), "Sinhala sources to translate")
for k, v in sorted(Counter((x["setting"], x["task"], x["lang"]) for x in items).items()):
    print(" ", k, v)
print("empty candidates:", sum(not x["candidate"] for x in items),
      " Sinhala wrong-language by script:", sum(x.get("wrong_language_script", False) for x in items))

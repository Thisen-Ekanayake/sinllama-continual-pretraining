#!/usr/bin/env python3
"""Collect every Sinhala text the judge needs in English (sources, references, and the predictions in
finetuned/ and one_shot/) into one records file for ../../VQA/sinllama_vqa_eval/translate_si_en.py
(sentence-level NLLB-200 3.3B si->en with its retry and hallucination checks).

Keys (the "image_id" field): src|<task>|<id>, ref|<task>|<id>, pred|<setting>|<file>|<id>.
M2DS articles are whitespace-normalized and joined with blank lines, so each one stays a paragraph and
can be split back out after translation.
Env: SETTINGS=a,b (pred subfolders, default finetuned,one_shot), PREDS_ONLY=1 (skip sources/references),
     SRC_TASKS=a,b (sample sets whose sources/references to translate, default xlsum_si,m2ds_si).
Usage: python prep_translate.py SAMPLES_DIR PRED_ROOT out.json
"""
import json, os, sys
from pathlib import Path

samples, root, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
norm = lambda t: " ".join(t.split())
recs = []
SETTINGS = os.environ.get("SETTINGS", "finetuned,one_shot").split(",")
for task in [] if os.environ.get("PREDS_ONLY") else os.environ.get("SRC_TASKS", "xlsum_si,m2ds_si").split(","):
    S = json.load(open(samples / f"{task}.json", encoding="utf-8"))
    for it in S["items"]:
        if task.startswith("xlsum"):
            src = norm(it["text"])
        else:
            src = "\n\n".join(norm(d) for d in it["document"].split("|||||") if d.strip())
        recs.append({"image_id": f"src|{task}|{it['id']}", "question": "", "generated_answer": src})
        recs.append({"image_id": f"ref|{task}|{it['id']}", "question": "", "generated_answer": norm(it["summary"])})
for setting in SETTINGS:
    for p in sorted((root / setting).glob("*_sinhala_*.jsonl")):
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            recs.append({"image_id": f"pred|{setting}|{p.name}|{r['id']}", "question": "",
                         "generated_answer": norm(r["prediction"])})
json.dump({"meta": {}, "records": recs}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print(len(recs), "texts")

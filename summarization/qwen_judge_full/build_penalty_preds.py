#!/usr/bin/env python3
"""preds/penalty/m2ds_<lang>_<model>.jsonl from the no-repeat re-run (~/m2ds_eval/out_norep/<lang>/<model>/
test_preds_norep.jsonl), restricted to the judged ids (samples/m2ds_{si,en}_ids.json). Incomplete runs are skipped."""
import json, os
from pathlib import Path
H = Path(__file__).resolve().parent
O = Path(os.path.expanduser("~/m2ds_eval/out_norep"))
(H / "preds" / "penalty").mkdir(parents=True, exist_ok=True)
for lang, key, n in [("sinhala", "m2ds_si", 275), ("english", "m2ds_en", 1687)]:
    ids = json.load(open(H / "samples" / f"{key}_ids.json"))
    for m in ["llama-3-8b", "SinLlama_v01", "SinLlama_wiki_uc_gen_mix", "SinLlama_instruct_mix"]:
        f = O / lang / m / "test_preds_norep.jsonl"
        rows = {r["id"]: r for r in map(json.loads, open(f, encoding="utf-8"))} if f.exists() else {}
        if len(rows) != n:
            print(f"SKIP {lang} {m}: {len(rows)}/{n}"); continue
        with open(H / "preds" / "penalty" / f"m2ds_{lang}_{m}.jsonl", "w", encoding="utf-8") as g:
            for i in ids:
                g.write(json.dumps({"id": i, "prediction": rows[i]["prediction"]}, ensure_ascii=False) + "\n")
        print(f"{lang} {m}: {len(ids)}")

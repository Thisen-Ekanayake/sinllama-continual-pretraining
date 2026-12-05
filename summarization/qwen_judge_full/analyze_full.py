#!/usr/bin/env python3
"""Paired analysis of the full Qwen judge run (judged/{reported,penalty}/m2ds_<lang>_<model>.jsonl):
means per criterion, flag counts, paired bootstrap (10,000, seed 1234) penalty - reported per model and
between models within the penalty run. Output: analysis_full.json."""
import json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent
MODELS = ["llama-3-8b", "SinLlama_v01", "SinLlama_wiki_uc_gen_mix", "SinLlama_instruct_mix"]
KEYS = ["overall", "faithfulness", "coverage", "conciseness", "fluency"]
FLAGS = ["hallucination", "repetition", "truncated"]
PAIRS = [("SinLlama_v01", "llama-3-8b"), ("SinLlama_wiki_uc_gen_mix", "SinLlama_v01"),
         ("SinLlama_instruct_mix", "SinLlama_wiki_uc_gen_mix"), ("llama-3-8b", "SinLlama_instruct_mix")]
def load(s, lang, m):
    return {r["id"]: r["verdict"] for r in map(json.loads, open(H / "judged" / s / f"m2ds_{lang}_{m}.jsonl"))}
def boot(d):
    d = np.asarray(d, float); rng = np.random.RandomState(1234)
    bs = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(10000)])
    return {"delta": round(float(d.mean()), 2), "p": round(float(min(1.0, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1e-4))), 4)}
res = {}
for lang in ["sinhala", "english"]:
    V = {(s, m): load(s, lang, m) for s in ["reported", "penalty"] for m in MODELS}
    ids = sorted(V[("reported", MODELS[0])])
    assert all(sorted(v) == ids for v in V.values())
    out = {"n": len(ids), "means": {}, "pen_minus_reported": {}, "between_models_pen": []}
    print(f"\n== M2DS {lang} (n={len(ids)})")
    for m in MODELS:
        for s in ["reported", "penalty"]:
            v = V[(s, m)]
            out["means"][f"{m}/{s}"] = {**{k: round(float(np.mean([v[i][k] for i in ids])), 2) for k in KEYS},
                                        **{f: sum(bool(v[i][f]) for i in ids) for f in FLAGS}}
            x = out["means"][f"{m}/{s}"]
            print(f"  {m:26s} {s:8s} " + " ".join(f"{k[:5]} {x[k]:.2f}" for k in KEYS) + " | " + " ".join(f"{f[:5]} {x[f]}" for f in FLAGS))
        a, b = V[("penalty", m)], V[("reported", m)]
        out["pen_minus_reported"][m] = {**{k: boot([a[i][k] - b[i][k] for i in ids]) for k in KEYS},
                                        **{f: boot([int(bool(a[i][f])) - int(bool(b[i][f])) for i in ids]) for f in FLAGS},
                                        "overall_better_same_worse": [sum(a[i]["overall"] > b[i]["overall"] for i in ids),
                                                                       sum(a[i]["overall"] == b[i]["overall"] for i in ids),
                                                                       sum(a[i]["overall"] < b[i]["overall"] for i in ids)]}
        d = out["pen_minus_reported"][m]
        print(f"    pen-rep: " + " ".join(f"{k[:5]} {d[k]['delta']:+.2f}(p={d[k]['p']})" for k in KEYS + ["hallucination"]) + f"  better/same/worse {d['overall_better_same_worse']}")
    for a_, b_ in PAIRS:
        a, b = V[("penalty", a_)], V[("penalty", b_)]
        row = {"a": a_, "b": b_, **{k: boot([a[i][k] - b[i][k] for i in ids]) for k in ["overall", "faithfulness", "coverage"]}}
        out["between_models_pen"].append(row)
        print(f"  pen {a_} - {b_}: " + " ".join(f"{k[:5]} {row[k]['delta']:+.2f}(p={row[k]['p']})" for k in ["overall", "faithfulness", "coverage"]))
    res[lang] = out
json.dump(res, open(H / "analysis_full.json", "w"), indent=1)

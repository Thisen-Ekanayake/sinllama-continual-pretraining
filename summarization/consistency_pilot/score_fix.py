#!/usr/bin/env python3
"""Score the stop / drop variants (make_variants.py) against the two runs they came from, fine-tuned M2DS:
  nopen  reported run, no penalty            (the report's "Before")
  pen    retrained adapter with the penalty  (the report's "After")
  stop   nopen cut at the first repeated sentence
  drop   pen without later sentences the source does not support
Same items for all four: Sinhala 275 test clusters, English the judge's 500-cluster sample.
ROUGE: XL-Sum multilingual rouge_score (lang=sinhala/english, use_stemmer) as in the reports, BootstrapAggregator
mid F1 x100; English with the BBC promo sentence removed (the judge items' candidate/reference already are).
Judge: Qwen3.5-9B verdicts (changed summaries from fix_judged/, unchanged ones reuse the source run's verdict).
Paired bootstrap (10,000 resamples, seed 0, two-sided p) on per-item values.
Usage: NLTK_DATA=... <rouge venv>/bin/python score_fix.py   -> fix_results.json + printed table
"""
import csv, json, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
from rouge_score import rouge_scorer, scoring

HERE = Path(__file__).resolve().parent
SUM = HERE.parent
MODELS = ["llama-3-8b", "SinLlama_v01", "SinLlama_wiki_uc_gen_mix", "SinLlama_instruct_mix"]
SRC = {"nopen": "reported_no-penalty", "pen": "retrained_with-penalty"}
JK = ["overall", "faithfulness", "coverage", "conciseness"]
RK = ["rouge1", "rouge2", "rougeL"]


def verdicts(d, f):
    p = d / f"{f}.jsonl"
    return {r["id"]: r["verdict"] for r in map(json.loads, filter(str.strip, open(p, encoding="utf-8")))} if p.exists() else {}


def boot(a, b, n=10000):
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].mean(1)
    return round(float(d.mean()), 3), round(float(min(1.0, max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1e-4))), 4)


items = {(x["file"], x["id"]): x for x in map(json.loads, open(SUM / "qwen_judge_gen/items.jsonl", encoding="utf-8"))
         if x["file"].startswith("finetuned_m2ds")}
V = {}
for v in map(json.loads, open(HERE / "variants.jsonl", encoding="utf-8")):
    V[(v["lang"], v["model"], v["variant"], v["id"])] = v
OLD, NEW = SUM / "qwen_judge_gen/judged", HERE / "fix_judged"

res = {}
for lang in ["sinhala", "english"]:
    sc = rouge_scorer.RougeScorer(RK, lang=lang, use_stemmer=True)
    for m in MODELS:
        sysd = {}
        for name in ["nopen", "pen", "stop", "drop"]:
            base = "nopen" if name in ("nopen", "stop") else "pen"
            f = f"finetuned_m2ds_{lang}_{m}_{SRC[base]}"
            rows = csv.DictReader(open(SUM / "generated" / ("english" if lang == "english" else "sinhala_translated") / f"{f}.csv", encoding="utf-8"))
            rows = {r["id"]: r for r in rows}
            ids = sorted((i for i in rows if (f, i) in items), key=int)
            vo, vn = verdicts(OLD, f), verdicts(NEW, f"{f}_{name}")
            preds, refs, J = [], [], []
            for i in ids:
                it = items[(f, i)]
                if name in ("stop", "drop"):
                    v = V[(lang, m, name, i)]
                    preds.append(v["prediction"]); refs.append(v["reference"])
                    J.append(vn.get(i) if v["changed"] else vo.get(i))
                else:
                    preds.append(rows[i]["prediction"] if lang == "sinhala" else it["candidate"])
                    refs.append(rows[i]["reference"] if lang == "sinhala" else it["reference"])
                    J.append(vo.get(i))
            agg, per = scoring.BootstrapAggregator(), {k: [] for k in RK}
            for p, r in zip(preds, refs):
                s = sc.score(r, p); agg.add_scores(s)
                for k in RK:
                    per[k].append(100 * s[k].fmeasure)
            A = agg.aggregate()
            missing = sum(j is None for j in J)
            Jok = [j for j in J if j]
            sysd[name] = {"ids": ids, "rouge_item": per, "judge": J, "summary": {
                "n": len(ids), "judged": len(Jok), "missing_verdicts": missing,
                **{k: round(A[k].mid.fmeasure * 100, 2) for k in RK},
                **{k: round(float(np.mean([j[k] for j in Jok])), 3) for k in JK},
                "hallucination_pct": round(100 * np.mean([bool(j["hallucination"]) for j in Jok]), 1),
                "repetition_pct": round(100 * np.mean([bool(j["repetition"]) for j in Jok]), 1),
                "words": round(float(np.mean([len(p.split()) for p in preds])), 1)}}
        comps = {}
        for a, b in [("stop", "nopen"), ("stop", "pen"), ("drop", "pen"), ("drop", "nopen"), ("pen", "nopen")]:
            A_, B_ = sysd[a], sysd[b]
            assert A_["ids"] == B_["ids"]
            ok = [k for k, (x, y) in enumerate(zip(A_["judge"], B_["judge"])) if x and y]
            c = {k: boot(A_["rouge_item"][k], B_["rouge_item"][k]) for k in ["rouge1", "rougeL"]}
            for k in ["overall", "faithfulness", "coverage"]:
                c[k] = boot([A_["judge"][q][k] for q in ok], [B_["judge"][q][k] for q in ok])
            c["hallucination_pp"] = boot([100 * bool(A_["judge"][q]["hallucination"]) for q in ok],
                                         [100 * bool(B_["judge"][q]["hallucination"]) for q in ok])
            comps[f"{a}-{b}"] = c
        res[f"{lang}/{m}"] = {"systems": {k: v["summary"] for k, v in sysd.items()}, "comparisons": comps}

json.dump(res, open(HERE / "fix_results.json", "w"), indent=1)
for g, r in res.items():
    print(f"\n== {g}")
    for k, s in r["systems"].items():
        print(f"  {k:6s} R1 {s['rouge1']:6.2f} R2 {s['rouge2']:6.2f} RL {s['rougeL']:6.2f} | overall {s['overall']:.2f} faith {s['faithfulness']:.2f} "
              f"cover {s['coverage']:.2f} | halluc {s['hallucination_pct']:5.1f}% rep {s['repetition_pct']:5.1f}% | words {s['words']:6.1f}"
              + (f"  [missing verdicts {s['missing_verdicts']}]" if s["missing_verdicts"] else ""))
    for k, c in r["comparisons"].items():
        print(f"  {k:11s} " + "  ".join(f"{x} {v[0]:+.2f} (p={v[1]})" for x, v in c.items()))

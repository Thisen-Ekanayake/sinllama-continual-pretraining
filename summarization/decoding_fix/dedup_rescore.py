#!/usr/bin/env python3
"""Post-hoc check of the repetition problem: drop exact repeated sentences from each prediction (keep the
first occurrence) and rescore ROUGE-1/2/L with the reports' scorer, for the fine-tuned M2DS/XL-Sum test sets
(full) and the 1-shot 100-item outputs. No generation; a lower bound on what a decoding fix can recover.
Usage: NLTK_DATA=... PYTHONPATH=<m2ds scripts>/pkgs python dedup_rescore.py out.json"""
import json, re, sys, warnings
warnings.filterwarnings("ignore")
from rouge_score import rouge_scorer, scoring
R = "/ml/SinLlama_CPT/results/data"
SP = re.compile(r"(?<=[.!?])\s+")
PROMO = re.compile(r"[^.!?]*best of our journalism in one place[.!?]?")
MODELS = ["llama-3-8b", "SinLlama_v01", "SinLlama_wiki_uc_gen_mix", "SinLlama_instruct_mix"]
def dedup(t):
    seen, out = set(), []
    for s in SP.split(t):
        k = " ".join(s.split())
        if k and k not in seen:
            seen.add(k); out.append(k)
    return " ".join(out)
res = {}
for setting, task, lang, path in [(s, t, l, p) for t in ["m2ds", "xlsum"] for l in ["sinhala", "english"] for s, p in
                                  [("finetuned_full", f"{R}/instruct_mix_lab_4070ti_20261122/scoring/{t}/{l}/preds/{{m}}.jsonl"),
                                   ("one_shot_100", f"{R}/sum100_1shot/out/{t}_{l[:2]}/{{m}}.jsonl")]]:
    clean = (lambda x: " ".join(PROMO.sub(" ", x).split())) if (task, lang) == ("m2ds", "english") else (lambda x: " ".join(x.split()))
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], lang=lang, use_stemmer=True)
    for m in MODELS:
        rows = [json.loads(l) for l in open(path.format(m=m), encoding="utf-8")]
        a, b = scoring.BootstrapAggregator(), scoring.BootstrapAggregator()
        changed = 0
        for r in rows:
            ref, p = clean(r["reference"]), clean(r["prediction"])
            d = dedup(p); changed += d != " ".join(SP.split(p)) and d != p
            a.add_scores(sc.score(ref, p)); b.add_scores(sc.score(ref, d))
        A, B = a.aggregate(), b.aggregate()
        f = lambda X: [round(float(X[k].mid.fmeasure) * 100, 2) for k in ["rouge1", "rouge2", "rougeL"]]
        res[f"{setting}/{task}_{lang}/{m}"] = {"orig": f(A), "dedup": f(B), "changed": changed, "n": len(rows)}
        print(f"{setting:14s} {task}_{lang:8s} {m:25s} orig {f(A)} dedup {f(B)} changed {changed}/{len(rows)}", flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)

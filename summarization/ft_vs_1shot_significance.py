#!/usr/bin/env python3
"""Fine-tuned vs 1-shot on the same 100 items per task: paired bootstrap (10k resamples, seed 0) of per-item
ROUGE-1/2/L F1 (the reports' multilingual scorer; M2DS En promo stripped) and of the Qwen-judge overall /
faithfulness / coverage. One-shot = original decoding; for M2DS also one_shot_norep (decoding fix).
Two-sided p = 2*min(P(d<=0), P(d>=0)). Usage: NLTK_DATA=... PYTHONPATH=<pkgs> python ft_vs_1shot_significance.py out.json"""
import json, re, sys, random, warnings
warnings.filterwarnings("ignore")
from rouge_score import rouge_scorer
H = "/ml/SinLlama_CPT/summarization"
PROMO = re.compile(r"[^.!?]*best of our journalism in one place[.!?]?")
MODELS = ["llama-3-8b", "SinLlama_v01", "SinLlama_wiki_uc_gen_mix", "SinLlama_instruct_mix"]
RK, JK = ["rouge1", "rouge2", "rougeL"], ["overall", "faithfulness", "coverage"]
def boot(d, n=10000):
    rng, N = random.Random(0), len(d); m = sum(d) / N
    bs = sorted(sum(d[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    p = min(1.0, 2 * min(sum(b <= 0 for b in bs), sum(b >= 0 for b in bs)) / n)
    return {"delta": round(m, 2), "ci": [round(bs[int(.025 * n)], 2), round(bs[int(.975 * n)], 2)], "p": round(max(p, 1 / n), 4)}
load = lambda p: {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}
res = {}
for task in ["xlsum", "m2ds"]:
    for lang in ["sinhala", "english"]:
        clean = (lambda t: " ".join(PROMO.sub(" ", t).split())) if (task, lang) == ("m2ds", "english") else (lambda t: t)
        sc = rouge_scorer.RougeScorer(RK, lang=lang, use_stemmer=True)
        for m in MODELS:
            f = f"{task}_{lang}_{m}"
            ft, os_ = load(f"{H}/finetuned/{f}.jsonl"), load(f"{H}/one_shot/{f}.jsonl")
            ids = sorted(os_)
            ref = {i: clean(os_[i]["reference"]) for i in ids}
            R = lambda P: {i: sc.score(ref[i], clean(P[i]["prediction"])) for i in ids}
            J = lambda s: {i: r["verdict"] for i, r in load(f"{H}/qwen_judge/judged/{s}/{f}.jsonl").items()}
            others = [("one_shot", os_)] + ([("one_shot_norep", load(f"{H}/one_shot_norep/{f}.jsonl"))] if task == "m2ds" else [])
            rf, jf = R(ft), J("finetuned")
            out = {"finetuned": {**{k: round(100 * sum(rf[i][k].fmeasure for i in ids) / 100, 2) for k in RK},
                                 **{k: round(sum(jf[i][k] for i in ids) / 100, 2) for k in JK}}}
            for name, P in others:
                ro, jo = R(P), J(name)
                out[name] = {**{k: round(100 * sum(ro[i][k].fmeasure for i in ids) / 100, 2) for k in RK},
                             **{k: round(sum(jo[i][k] for i in ids) / 100, 2) for k in JK}}
                out[f"ft_minus_{name}"] = {**{k: boot([100 * (rf[i][k].fmeasure - ro[i][k].fmeasure) for i in ids]) for k in RK},
                                           **{k: boot([jf[i][k] - jo[i][k] for i in ids]) for k in JK}}
            res[f] = out
            d = out["ft_minus_one_shot"]
            print(f"{f:40s} " + " ".join(f"{k} {d[k]['delta']:+.2f} p={d[k]['p']}" for k in ["rouge1", "rougeL", "overall", "faithfulness", "coverage"]), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)

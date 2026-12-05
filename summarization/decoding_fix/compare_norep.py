#!/usr/bin/env python3
"""Decoding-fix check on the 1-shot M2DS outputs: original (out/) vs output-only no-repeat n-grams (out_norep/,
OUT_NGRAM_WORDS=4). ROUGE from result.json / result_norep.json (score_sum100.py), plus repetition rates:
preds with a repeated sentence, share of duplicate sentences, share of repeated word 4-grams.
Usage: python compare_norep.py out.json"""
import json, re, sys
R = "/ml/SinLlama_CPT/results/data/sum100_1shot"
SP = re.compile(r"(?<=[.!?])\s+")
PROMO = re.compile(r"[^.!?]*best of our journalism in one place[.!?]?")
MODELS = ["llama-3-8b", "SinLlama_v01", "SinLlama_wiki_uc_gen_mix", "SinLlama_instruct_mix"]
def rep(t):
    s = [" ".join(x.split()) for x in SP.split(t) if x.strip()]
    w = t.split(); g = [tuple(w[i:i + 4]) for i in range(len(w) - 3)]
    return len(s) != len(set(s)), len(s) - len(set(s)), len(s), len(g) - len(set(g)), len(g), len(w)
res, rouge = {}, {k: json.load(open(f"{R}/{f}")) for k, f in [("orig", "result.json"), ("norep", "result_norep.json")]}
for task in ["m2ds_si", "m2ds_en"]:
    for m in MODELS:
        for k, d in [("orig", "out"), ("norep", "out_norep")]:
            rows = [json.loads(l) for l in open(f"{R}/{d}/{task}/{m}.jsonl", encoding="utf-8")]
            st = [rep(" ".join(PROMO.sub(" ", r["prediction"]).split())) for r in rows]
            ro = rouge[k][task][m]
            res[f"{task}/{m}/{k}"] = x = {
                "R1": ro["rouge1"], "R2": ro["rouge2"], "RL": ro["rougeL"],
                "preds_with_dup_sentence": sum(a[0] for a in st),
                "dup_sentence_pct": round(100 * sum(a[1] for a in st) / max(1, sum(a[2] for a in st)), 1),
                "dup_4gram_pct": round(100 * sum(a[3] for a in st) / max(1, sum(a[4] for a in st)), 1),
                "mean_words": round(sum(a[5] for a in st) / len(st), 1)}
            print(f"{task} {m:25s} {k:5s} R1 {x['R1']:6.2f} R2 {x['R2']:5.2f} RL {x['RL']:6.2f} | dup-sent preds "
                  f"{x['preds_with_dup_sentence']:3d} dup-sent {x['dup_sentence_pct']:5.1f}% dup-4g {x['dup_4gram_pct']:5.1f}% words {x['mean_words']}")
json.dump(res, open(sys.argv[1], "w"), indent=1)

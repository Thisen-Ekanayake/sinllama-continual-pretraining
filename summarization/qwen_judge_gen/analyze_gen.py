#!/usr/bin/env python3
"""Analysis of the Qwen3.5-9B judge of summarization/generated/ (judged/*.jsonl + items.jsonl).
Per-file means of the five 1-5 scores and flag rates, and paired comparisons (same items, paired bootstrap,
10k resamples, two-sided p) for decoding (penalty vs none), hardware (A40 vs lab), and models within a group.
Output: analysis.json, printed tables.
"""
import json, statistics
import numpy as np
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ["faithfulness", "coverage", "conciseness", "fluency", "overall"]
FLAGS = ["wrong_language", "hallucination", "repetition", "truncated"]
MODELS = ["llama-3-8b", "SinLlama_v01", "SinLlama_wiki_uc_gen_mix", "SinLlama_instruct_mix", "SinLlama_textbook_mix"]

meta = {}
for x in map(json.loads, open(HERE / "items.jsonl", encoding="utf-8")):
    meta.setdefault(x["file"], {k: x[k] for k in ["setting", "task", "lang", "model", "decoding", "hardware"]})
V = defaultdict(dict)
for f in sorted((HERE / "judged").glob("*.jsonl")):
    for l in open(f, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); V[f.stem][r["id"]] = r["verdict"]


def boot(a, b, n=10000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (n, len(d)))].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return round(float(d.mean()), 3), [round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)], round(min(1.0, float(p)), 4)


per_file = {}
for f, vs in V.items():
    rows = list(vs.values())
    per_file[f] = {**meta[f], "n": len(rows),
                   **{k: round(statistics.mean(r[k] for r in rows), 3) for k in KEYS},
                   **{k + "_pct": round(100 * sum(bool(r[k]) for r in rows) / len(rows), 1) for k in FLAGS}}


def fname(setting, task, lang, model, dec, hw=None):
    base = f"{setting}_{task}_{lang}_{model}_{dec}"
    return base + (f"_{hw}" if hw else "")


def compare(fa, fb, label):
    ids = sorted(set(V[fa]) & set(V[fb]))
    out = {"a": fa, "b": fb, "n": len(ids), "label": label}
    for k in ["overall", "faithfulness", "coverage", "conciseness"]:
        out[k] = boot([V[fa][i][k] for i in ids], [V[fb][i][k] for i in ids])
    for k in ["hallucination", "repetition"]:
        out[k + "_pp"] = round(100 * (sum(V[fa][i][k] for i in ids) - sum(V[fb][i][k] for i in ids)) / len(ids), 1)
    return out


comps = []
for lang in ["sinhala", "english"]:
    for m in MODELS[:4]:
        # fine-tuned M2DS: re-trained adapter with penalty vs reported run
        comps.append(compare(fname("finetuned", "m2ds", lang, m, "retrained_with-penalty"),
                             fname("finetuned", "m2ds", lang, m, "reported_no-penalty"), "M2DS FT: penalty - reported"))
        if lang == "sinhala":
            comps.append(compare(fname("finetuned", "m2ds", lang, m, "retrained_with-penalty"),
                                 fname("finetuned", "m2ds", lang, m, "retrained_no-penalty"), "M2DS FT: penalty - same adapter no penalty"))
        for task in ["m2ds", "xlsum"]:
            hw = "a40" if (task == "xlsum" and m in ("llama-3-8b", "SinLlama_v01")) else "lab-4070ti"
            a, b = fname("oneshot100", task, lang, m, "with-penalty", hw), fname("oneshot100", task, lang, m, "no-penalty", hw)
            if a in V and b in V:
                comps.append(compare(a, b, f"1-shot {task}: penalty - no penalty ({hw})"))
        a, b = fname("oneshot100", "xlsum", lang, m, "no-penalty", "a40"), fname("oneshot100", "xlsum", lang, m, "no-penalty", "lab-4070ti")
        if a in V and b in V:
            comps.append(compare(a, b, "1-shot xlsum no penalty: A40 - lab"))
    comps.append(compare(fname("finetuned", "xlsum", lang, "SinLlama_instruct_mix", "same-adapter_with-penalty"),
                         fname("finetuned", "xlsum", lang, "SinLlama_instruct_mix", "reported_no-penalty"), "XL-Sum FT instruct: penalty - reported"))

# model contrasts within each group: every SinLlama vs llama-3-8b, and each pair of SinLlamas
groups = defaultdict(dict)
for f, m in meta.items():
    groups[(m["setting"], m["task"], m["lang"], m["decoding"], m["hardware"] if m["setting"] == "oneshot100" else "")][m["model"]] = f
model_comps = []
for g, fm in sorted(groups.items()):
    ms = [m for m in MODELS if m in fm]
    for i, a in enumerate(ms):
        for b in ms[i + 1:]:
            c = compare(fm[a], fm[b], "model"); c["group"] = "/".join(x for x in g if x); c["models"] = [a, b]
            model_comps.append(c)

json.dump({"per_file": per_file, "comparisons": comps, "model_comparisons": model_comps},
          open(HERE / "analysis.json", "w"), indent=1)

short = {"llama-3-8b": "llama3", "SinLlama_v01": "v01", "SinLlama_wiki_uc_gen_mix": "wiki", "SinLlama_instruct_mix": "instr",
         "SinLlama_textbook_mix": "textbk"}
print("== per file (mean 1-5; flags %)")
for g, fm in sorted(groups.items()):
    print("/".join(x for x in g if x))
    for m in MODELS:
        if m in fm:
            r = per_file[fm[m]]
            print(f"   {short[m]:7s} n={r['n']:4d} overall {r['overall']:.2f} faith {r['faithfulness']:.2f} cover {r['coverage']:.2f} "
                  f"concise {r['conciseness']:.2f} fluency {r['fluency']:.2f} | halluc {r['hallucination_pct']:5.1f} rep {r['repetition_pct']:5.1f} "
                  f"trunc {r['truncated_pct']:5.1f} wrongL {r['wrong_language_pct']:4.1f}")
print("\n== paired comparisons (diff, 95% CI, p)")
for c in comps:
    print(f"{c['label']:48s} {meta[c['a']]['lang'][:2]} {short[meta[c['a']]['model']]:6s} n={c['n']:3d} overall {c['overall'][0]:+.2f} p={c['overall'][2]:<6} "
          f"faith {c['faithfulness'][0]:+.2f} cover {c['coverage'][0]:+.2f} concise {c['conciseness'][0]:+.2f} halluc {c['hallucination_pp']:+.1f}pp rep {c['repetition_pp']:+.1f}pp")

#!/usr/bin/env python3
"""Two post-hoc fixes for the hallucinations the no-repeat penalty brought in, built from existing summaries
(fine-tuned M2DS, 4 models; Sinhala all 275 test clusters, English the judge's 500-cluster sample):

  stop  reported run WITHOUT the penalty, cut at the first sentence that repeats an earlier one
        ("let the model stop" instead of forcing new content). A sentence repeats if it equals an earlier
        sentence after whitespace/punctuation normalisation, or >= 50 % of its word 4-grams already occurred.
  drop  penalty run (retrained adapter, WITH the penalty), keep the first sentence and drop every later
        sentence the source does not support: NLI P(entailment) < 0.5 against every source chunk
        (scores.jsonl from nli_pilot.py; English text, Sinhala via the user's English translation).

Sinhala: decisions are made per sentence group aligned between the Sinhala prediction and its English
translation (monotonic length-based alignment allowing 1-1 / 1-2 / 2-1), so the Sinhala text (ROUGE) and its
translation (judge) are cut at the same place. Repeats are detected on the Sinhala side, support on the English.

Outputs (this directory):
  variants.jsonl   per item: file, id, lang, model, variant, prediction (Sinhala or English, for ROUGE),
                   reference (for ROUGE), changed (bool)
  items_fix.jsonl  judge items (qwen_judge_gen format) for the CHANGED summaries only; unchanged ones reuse
                   the existing verdict of the summary they came from
"""
import csv, json, math, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUM = HERE.parent
sys.path.insert(0, str(HERE))
MODELS = ["llama-3-8b", "SinLlama_v01", "SinLlama_wiki_uc_gen_mix", "SinLlama_instruct_mix"]
ENT_T, REP_T = 0.5, 0.5
SI_SPLIT = re.compile(r"(?<=[.!?])\s+")
EN_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")
SIN = re.compile(r"[඀-෿]"); LAT = re.compile(r"[A-Za-z]")
PROMO = re.compile(r"[^.!?]*best of our journalism in one place[.!?]?")


def split(t, rx):
    return [s.strip() for s in rx.split(t.strip()) if s.strip()]


def key(s):
    return re.sub(r"[\W_]+", " ", s.lower()).strip()


def is_sinhala(t):
    s, l = len(SIN.findall(t)), len(LAT.findall(t))
    return s > 0 and s >= l


def first_repeat(sents):
    """Index of the first sentence that repeats earlier text, or len(sents)."""
    seen_s, seen_g = set(), set()
    for i, s in enumerate(sents):
        k, w = key(s), key(s).split()
        g = {tuple(w[j:j + 4]) for j in range(len(w) - 3)}
        if k and (k in seen_s or (g and len(g & seen_g) / len(g) >= REP_T)):
            return i
        seen_s.add(k); seen_g |= g
    return len(sents)


def align(a, b, r):
    """Monotonic alignment of Sinhala sentences a to English sentences b -> list of (a_idx list, b_idx list)."""
    if len(a) == len(b):
        return [([i], [i]) for i in range(len(a))]
    n, m, INF = len(a), len(b), float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]; P = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    la, lb = [len(x) for x in a], [len(x) for x in b]
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i][j] == INF:
                continue
            for di, dj, pen in ((1, 1, 0), (1, 2, .3), (2, 1, .3), (1, 0, 2), (0, 1, 2)):
                ii, jj = i + di, j + dj
                if ii > n or jj > m:
                    continue
                sa, sb = sum(la[i:ii]), sum(lb[j:jj])
                c = D[i][j] + pen + (abs(math.log((sb + 5) / (r * sa + 5))) if di and dj else 0)
                if c < D[ii][jj]:
                    D[ii][jj], P[ii][jj] = c, (i, j)
    out, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj = P[i][j]; out.append((list(range(pi, i)), list(range(pj, j)))); i, j = pi, pj
    return out[::-1]


def csv_rows(lang, m, dec):
    d = "english" if lang == "english" else "sinhala_translated"
    return {r["id"]: r for r in csv.DictReader(open(SUM / "generated" / d / f"finetuned_m2ds_{lang}_{m}_{dec}.csv", encoding="utf-8"))}


items = {(x["file"], x["id"]): x for x in map(json.loads, open(SUM / "qwen_judge_gen/items.jsonl", encoding="utf-8"))
         if x["file"].startswith("finetuned_m2ds")}
nli = {(r["file"], r["id"]): {s["sent"]: s["src_ent"] for s in r["sents"]}
       for r in map(json.loads, open(HERE / "scores.jsonl", encoding="utf-8"))}

# English/Sinhala character-length ratio from summaries whose sentence counts already match
rs = []
for m in MODELS:
    for r in csv_rows("sinhala", m, "retrained_with-penalty").values():
        a, b = split(r["prediction"], SI_SPLIT), split(r["prediction_translated"], EN_SPLIT)
        if len(a) == len(b):
            rs += [len(y) / max(1, len(x)) for x, y in zip(a, b)]
R = sorted(rs)[len(rs) // 2]

var, judge, stats = [], [], {}
for lang in ["sinhala", "english"]:
    for m in MODELS:
        for variant, dec in [("stop", "reported_no-penalty"), ("drop", "retrained_with-penalty")]:
            src_file = f"finetuned_m2ds_{lang}_{m}_{dec}"
            rows = csv_rows(lang, m, dec)
            n = ch = removed = total = 0
            for i, r in rows.items():
                it = items.get((src_file, i))
                if it is None:                      # English: only the judge's 500-cluster sample
                    continue
                n += 1
                if lang == "english":
                    en = split(it["candidate"], EN_SPLIT)
                    groups = [([k], [k]) for k in range(len(en))]
                    si = en
                else:
                    si, en = split(r["prediction"], SI_SPLIT), split(r["prediction_translated"], EN_SPLIT)
                    groups = align(si, en, R) if si and en else [(list(range(len(si))), list(range(len(en))))]
                if variant == "stop":
                    cut = first_repeat(si)                       # first repeated Sinhala (or English) sentence
                    keep = [g for g in groups if g[0] and max(g[0]) < cut] or groups[:1]
                else:
                    sc = nli.get((src_file, i), {})
                    keep = [g for gi, g in enumerate(groups)
                            if gi == 0 or all(sc.get(en[k], 1.0) >= ENT_T for k in g[1])]
                total += len(groups); removed += len(groups) - len(keep)
                new_si = " ".join(si[k] for g in keep for k in g[0])
                new_en = " ".join(en[k] for g in keep for k in g[1])
                changed = len(keep) != len(groups)
                ch += changed
                pred = new_si if lang == "sinhala" else new_en
                ref = r["reference"] if lang == "sinhala" else it["reference"]
                if lang == "sinhala" and not changed:
                    pred = r["prediction"]
                var.append({"file": src_file, "id": i, "lang": lang, "model": m, "variant": variant,
                            "prediction": pred, "reference": ref, "changed": changed})
                if changed:
                    x = dict(it, file=f"{src_file}_{variant}", decoding=f"{dec}_{variant}", candidate=new_en)
                    if lang == "sinhala":
                        x["wrong_language_script"] = bool(new_si.strip()) and not is_sinhala(new_si)
                    judge.append(x)
            stats[f"{lang}/{m}/{variant}"] = {"n": n, "changed": ch, "groups_removed_pct": round(100 * removed / max(1, total), 1)}
            print(f"{lang:8s} {m:26s} {variant:5s} n={n:3d} changed {ch:3d} ({100 * ch / n:4.1f}%), sentences removed {100 * removed / max(1, total):4.1f}%")

with open(HERE / "variants.jsonl", "w", encoding="utf-8") as f:
    for v in var:
        f.write(json.dumps(v, ensure_ascii=False) + "\n")
with open(HERE / "items_fix.jsonl", "w", encoding="utf-8") as f:
    for x in judge:
        f.write(json.dumps(x, ensure_ascii=False) + "\n")
json.dump({"en_si_char_ratio": R, "stats": stats}, open(HERE / "variants_stats.json", "w"), indent=1)
print(f"en/si char ratio {R:.2f}; {len(judge)} changed summaries to judge -> items_fix.jsonl")

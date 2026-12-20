#!/usr/bin/env python3
"""Relate the NLI sentence scores (scores.jsonl from nli_pilot.py) to the Qwen judge hallucination flag
(../qwen_judge_gen/judged/). Questions:
 1. How well does each criterion rank hallucinated summaries (AUROC): max contradiction with an earlier sentence
    (supervisor's proposal) vs min source support?
 2. Of the summaries the judge flags as hallucinated, how many would each criterion catch at a fixed threshold?
 3. Sinhala same adapter: are the sentences the penalty newly forced out ("new" = not in the same adapter's
    no-penalty summary) less supported by the source / more contradictory than the shared ones?
Output: printed tables + analysis.json.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
J = HERE.parent / "qwen_judge_gen" / "judged"
CON_T, ENT_T = 0.5, 0.5          # prev_con > CON_T = contradicts an earlier sentence; src_ent < ENT_T = unsupported

S = {(r["file"], r["id"]): r for r in map(json.loads, open(HERE / "scores.jsonl", encoding="utf-8"))}
H = {}
for f in {k[0] for k in S}:
    for l in open(J / f"{f}.jsonl", encoding="utf-8"):
        if l.strip():
            r = json.loads(l); H[(f, r["id"])] = bool(r["verdict"]["hallucination"])


def auroc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    r = score.argsort().argsort().astype(float)
    for v in np.unique(score):                       # average ranks for ties
        m = score == v; r[m] = r[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 - 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def feats(r):
    ss = r["sents"]
    later = ss[1:] or ss
    return {"max_prev_con": max((s["prev_con"] for s in ss), default=0.0),
            "min_src_ent": min((s["src_ent"] for s in ss), default=1.0),
            "any_contra_prev": any(s["prev_con"] > CON_T for s in ss),
            "any_unsupported": any(s["src_ent"] < ENT_T for s in ss),
            "n_sents": len(ss), "frac_unsupported": np.mean([s["src_ent"] < ENT_T for s in ss]) if ss else 0.0}


groups = defaultdict(list)
for k, r in S.items():
    if k in H:
        lang = "sinhala" if "_sinhala_" in k[0] else "english"
        dec = "with-penalty" if k[0].endswith("with-penalty") else "no-penalty"   # no-penalty pools reported + same adapter
        groups[(lang, dec)].append((feats(r), H[k]))

out = {"thresholds": {"prev_con": CON_T, "src_ent": ENT_T}, "groups": {}}
print(f"{'group':28s} {'n':>5s} {'halluc%':>7s} | AUROC prev-contra  src-unsupport | caught by: prev-contra  unsupported | "
      f"flag rate if prev-contra / unsupported")
for g, rows in sorted(groups.items()):
    F, y = [f for f, _ in rows], np.array([h for _, h in rows])
    a_con = auroc([f["max_prev_con"] for f in F], y)
    a_sup = auroc([-f["min_src_ent"] for f in F], y)
    con, uns = np.array([f["any_contra_prev"] for f in F]), np.array([f["any_unsupported"] for f in F])
    d = {"n": len(rows), "halluc_pct": round(100 * y.mean(), 1), "auroc_prev_con": round(a_con, 3), "auroc_unsupported": round(a_sup, 3),
         "caught_prev_con_pct": round(100 * (con & y).sum() / y.sum(), 1), "caught_unsupported_pct": round(100 * (uns & y).sum() / y.sum(), 1),
         "flag_rate_when_prev_con": round(100 * y[con].mean(), 1) if con.any() else None,
         "flag_rate_when_unsupported": round(100 * y[uns].mean(), 1) if uns.any() else None,
         "pct_with_prev_con": round(100 * con.mean(), 1), "pct_with_unsupported": round(100 * uns.mean(), 1)}
    out["groups"]["/".join(g)] = d
    print(f"{'/'.join(g):28s} {d['n']:5d} {d['halluc_pct']:7.1f} | {a_con:17.3f} {a_sup:14.3f} | "
          f"{d['caught_prev_con_pct']:21.1f}% {d['caught_unsupported_pct']:10.1f}% | {d['flag_rate_when_prev_con']} / {d['flag_rate_when_unsupported']}")

# 3. sentences the penalty newly produced (Sinhala, same adapter)
print("\nSinhala same adapter: sentences only in the penalty summary vs sentences also in the no-penalty summary")
nw = defaultdict(lambda: defaultdict(list))
for (f, i), r in S.items():
    if "_sinhala_" in f and f.endswith("retrained_with-penalty"):
        base = S.get((f.replace("with-penalty", "no-penalty"), i))
        if not base:
            continue
        old = {s["sent"] for s in base["sents"]}
        m = f.split("_sinhala_")[1].rsplit("_retrained", 1)[0]
        for s in r["sents"]:
            kind = "shared" if s["sent"] in old else "new"
            nw[m][kind].append(s)
out["new_vs_shared"] = {}
for m, d in nw.items():
    row = {}
    for kind in ("shared", "new"):
        ss = d[kind]
        row[kind] = {"n": len(ss), "unsupported_pct": round(100 * np.mean([s["src_ent"] < ENT_T for s in ss]), 1),
                     "contra_prev_pct": round(100 * np.mean([s["prev_con"] > CON_T for s in ss]), 1),
                     "median_src_ent": round(float(np.median([s["src_ent"] for s in ss])), 3)}
    out["new_vs_shared"][m] = row
    print(f"  {m:26s} shared n={row['shared']['n']:4d} unsupported {row['shared']['unsupported_pct']:5.1f}% contra-prev {row['shared']['contra_prev_pct']:4.1f}%"
          f" | new n={row['new']['n']:4d} unsupported {row['new']['unsupported_pct']:5.1f}% contra-prev {row['new']['contra_prev_pct']:4.1f}%")
json.dump(out, open(HERE / "analysis.json", "w"), indent=1)

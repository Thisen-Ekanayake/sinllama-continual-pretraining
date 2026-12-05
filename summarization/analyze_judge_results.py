#!/usr/bin/env python3
"""Aggregate and analyze LLM judge evaluation results."""

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def bootstrap_ci(vals, n_boot=1000, ci=0.95):
    import random
    if not vals:
        return 0.0, 0.0
    means = []
    n = len(vals)
    for _ in range(n_boot):
        sample = [random.choice(vals) for _ in range(n)]
        means.append(st.mean(sample))
    means.sort()
    low_idx = int((1 - ci) / 2 * n_boot)
    high_idx = int((1 + ci) / 2 * n_boot)
    return round(means[low_idx], 2), round(means[high_idx], 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="judged_results.jsonl")
    p.add_argument("--out", default="judge_report.json")
    args = p.parse_args()

    records = []
    for line in open(args.input, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            if "scores" in d and d["scores"]:
                records.append(d)

    print(f"Loaded {len(records)} judged records.")
    if not records:
        return

    # Group by (setting, task, model)
    groups = defaultdict(list)
    for r in records:
        key = (r["setting"], r["task"], r["model"])
        groups[key].append(r)

    score_keys = ["faithfulness", "coverage", "conciseness", "fluency", "overall"]
    flag_keys = ["wrong_language", "hallucination", "repetition", "truncated"]

    summary = {}
    for (setting, task, model), items in sorted(groups.items()):
        if setting not in summary:
            summary[setting] = {}
        if task not in summary[setting]:
            summary[setting][task] = {}

        metrics = {
            "n": len(items),
            "means": {k: round(st.mean(it["scores"][k] for it in items), 2) for k in score_keys},
            "flags": {k: round(sum(bool(it["scores"].get(k, False)) for it in items) / len(items) * 100, 1) for k in flag_keys}
        }
        summary[setting][task][model] = metrics

    # Print formatted markdown table
    print("\n" + "=" * 90)
    print(f"{'Setting':10s} | {'Task':15s} | {'Model':25s} | {'Faith':5s} {'Cov':5s} {'Conc':5s} {'Flu':5s} {'Over':5s} | {'Halluc %':8s}")
    print("-" * 90)
    for setting in summary:
        for task in summary[setting]:
            for model, m in summary[setting][task].items():
                s = m["means"]
                f = m["flags"]
                print(f"{setting:10s} | {task:15s} | {model:25s} | {s['faithfulness']:5.2f} {s['coverage']:5.2f} {s['conciseness']:5.2f} {s['fluency']:5.2f} {s['overall']:5.2f} | {f['hallucination']:8.1f}%")
    print("=" * 90)

    json.dump(summary, open(args.out, "w", encoding="utf-8"), indent=2)
    print(f"\nSaved full report to {args.out}")


if __name__ == "__main__":
    main()

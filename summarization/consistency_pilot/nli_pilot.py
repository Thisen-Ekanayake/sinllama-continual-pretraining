#!/usr/bin/env python3
"""Pilot for the supervisor's question: would a penalty on later summary sentences that are inconsistent with
earlier sentences catch the hallucinations that came in with the output-only no-repeat penalty?

For every fine-tuned M2DS summary judged by the Qwen3.5-9B judge (qwen_judge_gen: Sinhala 275 x 3 decodings via
the user's English translations, English 500-cluster sample x 2 decodings) each summary sentence gets two NLI scores
from an English NLI cross-encoder:
  prev_con  max P(contradiction | earlier sentence s_j -> s_i) over j < i   (the supervisor's criterion)
  support   max over source chunks of P(entail) - P(contradiction)        (SummaC-ZS style source grounding)
Output: scores.jsonl, one line per summary with per-sentence scores. analyze.py relates them to the judge flags.

usage: python nli_pilot.py items_m2ds.jsonl scores.jsonl
"""
import json, os, re, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
CHUNK_WORDS, BATCH, MAXLEN = 120, 32, 512
SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


def sents(t):
    return [s.strip() for s in SENT.split(t.strip()) if len(s.strip().split()) >= 3]


def chunks(src):
    """Source -> chunks of consecutive sentences (<= CHUNK_WORDS words) that never cross an 'Article N:' boundary."""
    out = []
    for doc in re.split(r"Article \d+:\s*", src):
        cur = []
        for s in sents(doc):
            if cur and len(" ".join(cur + [s]).split()) > CHUNK_WORDS:
                out.append(" ".join(cur)); cur = []
            cur.append(s)
        if cur:
            out.append(" ".join(cur))
    return out


def main(inp, outp):
    items = [json.loads(l) for l in open(inp, encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    lab = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    ie, ic = lab["entailment"], lab["contradiction"]

    pairs = {}                     # (premise, hypothesis) -> (p_ent, p_con), deduplicated across files
    plan = []
    for x in items:
        ss, cs = sents(x["candidate"]), chunks(x["source"])
        plan.append((x, ss, cs))
        for i, s in enumerate(ss):
            for c in cs:
                pairs[(c, s)] = None
            for p in ss[:i]:
                pairs[(p, s)] = None
    cache = outp + ".pairs.jsonl"                 # resumable: finished pairs are appended here batch by batch
    if os.path.exists(cache):
        for l in open(cache, encoding="utf-8"):
            try:
                pr, hy, e, c = json.loads(l)
            except ValueError:
                continue
            if (pr, hy) in pairs:
                pairs[(pr, hy)] = (e, c)
    keys = sorted((k for k in pairs if pairs[k] is None), key=lambda k: len(k[0]) + len(k[1]))
    print(f"{len(items)} summaries, {len(pairs)} unique NLI pairs, {len(keys)} to score", flush=True)
    t0, cf = time.time(), open(cache, "a", encoding="utf-8")
    with torch.inference_mode():
        for b in range(0, len(keys), BATCH):
            kb = keys[b:b + BATCH]
            enc = tok([k[0] for k in kb], [k[1] for k in kb], truncation="longest_first", max_length=MAXLEN,
                      padding=True, return_tensors="pt").to("cuda")
            pr = model(**enc).logits.float().softmax(-1).cpu()
            for k, p in zip(kb, pr):
                pairs[k] = (round(float(p[ie]), 4), round(float(p[ic]), 4))
                cf.write(json.dumps([k[0], k[1], *pairs[k]], ensure_ascii=False) + "\n")
            cf.flush()
            if b // BATCH % 500 == 0:
                print(f"  {b + len(kb)}/{len(keys)}  {time.time() - t0:.0f}s", flush=True)

    with open(outp, "w", encoding="utf-8") as f:
        for x, ss, cs in plan:
            rows = []
            for i, s in enumerate(ss):
                src = [pairs[(c, s)] for c in cs]
                rows.append({"sent": s,
                             "support": round(max((e - c for e, c in src), default=0.0), 4),
                             "src_ent": max((e for e, _ in src), default=0.0),
                             "prev_con": max((pairs[(p, s)][1] for p in ss[:i]), default=0.0),
                             "prev_ent": max((pairs[(p, s)][0] for p in ss[:i]), default=0.0)})
            f.write(json.dumps({"file": x["file"], "id": x["id"], "n_chunks": len(cs), "sents": rows},
                               ensure_ascii=False) + "\n")
    print(f"done in {time.time() - t0:.0f}s -> {outp}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])

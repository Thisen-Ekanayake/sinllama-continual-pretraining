#!/usr/bin/env python3
"""Qwen3.5-9B (Q4_K_M, llama-server) judge of summarization/generated/, with the rubric of ../judge_prompt.md
plus four agreed changes (2026-12-06):
  1. Sinhala items are read in English translation: an MT note, wrong_language decided by a script check on the
     original Sinhala prediction and stated to the judge, and fluency judged only on what survives translation.
  2. Sinhala sources are NLLB-200 translations, while the candidate and reference come from another translator:
     the judge is told not to count spelling/wording differences of names and terms as errors.
  3. The rationale goes inside a JSON-schema-constrained object (rationale first, at most 120 words).
  4. M2DS English: the scraped BBC promo sentence is removed from reference and candidate (done in prep_items.py).
Temperature 0, thinking off, items shuffled, judge blind to model/setting/decoding. Empty candidates score 1
everywhere without a call. Resumable: judged/<file>.jsonl, keyed by id.
Usage: python judge_gen.py [--trans translated_xlsum_si.json] [--limit N] [--workers 2] [--dump-prompt F]
       python judge_gen.py --summary
"""
import argparse, json, random, statistics, time, zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

KEYS = ["faithfulness", "coverage", "conciseness", "fluency", "overall"]
FLAGS = ["wrong_language", "hallucination", "repetition", "truncated"]
SRC_CHARS = 40000
TASKDESC = {"xlsum": "a single news article, summarized in one sentence",
            "m2ds": "a cluster of related news articles, summarized in a few sentences"}
SYSTEM = """You are an expert evaluator of news summaries in Sinhala and English. You judge one candidate summary
at a time against its source and a human-written reference summary. You are strict, consistent and
evidence-based: every score must be justified by specific content in the source, the reference or the
candidate. You never reward length for its own sake, and you are not swayed by fluent wording that is
unsupported by the source."""
MT_NOTE = """
The original source, reference and candidate are in Sinhala. You are reading English machine translations of
them: the source was translated by one system (NLLB-200), the reference and the candidate by another, so the
same name, place, number format or term may be spelled or worded differently between the source and the
summaries. Do not count such spelling or wording differences as errors, and ignore translation artifacts
(awkward wording, odd word choices, transliterated names) unless they make the meaning impossible to recover.
Judge the content that the original Sinhala expressed.
An automatic script check found that the original candidate {wl}.
"""
FLUENCY_EN = """4. Fluency and language: is it grammatical, natural English?
   5 = natural and correct; 3 = understandable with clear errors (wrong word forms, awkward literal
   phrasing, broken script); 1 = largely ungrammatical or unreadable.
   If the candidate is not in English (or is mostly in another language), score 1 here AND cap all
   other criteria at 2."""
FLUENCY_SI = """4. Fluency and language: is it well-formed, readable text? You see a translation, so judge only what
   survives translation: repetition, broken or run-on text, garbled or meaningless phrases. Do not penalize
   translation style.
   5 = clean and readable; 3 = understandable with clear problems; 1 = largely garbled or unreadable.
   If the script check above says the original candidate is NOT written in Sinhala, score 1 here AND cap
   all other criteria at 2, and set wrong_language to true."""
PROMPT = """## Task
The candidate summary below was written for {task_description}. The summary must be in {language}.
{mt_note}
## Source{trunc}
<source>
{source}
</source>

## Reference summary (written by a human journalist)
<reference>
{reference}
</reference>

## Candidate summary
<candidate>
{candidate}
</candidate>

## How to evaluate
Read the source first, then the reference, then the candidate. The reference shows what a good summary
covers and how long it is, but the source is the ground truth: a candidate may state a fact the reference
omits, as long as the source supports it. If the source was truncated, do not penalize the candidate for
missing content that appears only in the reference.

Rate each criterion on an integer scale from 1 to 5:

1. Faithfulness: is every claim in the candidate supported by the source?
   5 = all claims supported; 4 = one minor imprecision (e.g. a rounded number); 3 = one clear unsupported
   or wrong detail; 2 = several errors or one error that changes the main point; 1 = mostly fabricated or
   about a different story.
   Contradictions, invented names, numbers, dates, quotes or events count as errors.

2. Coverage: does the candidate capture the main point(s) of the source, as the reference does?
   5 = all key points of the reference (or equivalent key points from the source); 3 = the main event
   but misses important points; 1 = misses the main point entirely.
   For multi-article clusters, a summary that covers only one article when the others add key
   information should not score above 3.

3. Conciseness: is it free of padding, repetition and irrelevant detail, at a length suited to the task?
   Target length: XL-Sum one sentence (roughly the reference's length); M2DS a few sentences (roughly the
   reference's length).
   5 = tight and on target; 3 = noticeably too long, or includes some irrelevant or copied background;
   1 = rambling, a repetition loop, text that runs on into another article or a new "Article:" /
   "Summary:" block, or text cut off mid-sentence.
   A summary that copies long passages of the source verbatim, rather than summarizing, scores at most 3.

{fluency}

Then give an overall score from 1 to 5: your holistic judgement of how useful this summary would be to a
reader who has not seen the source. It need not be the average, but a summary with Faithfulness <= 2
cannot have an overall score above 2.

Special cases:
- An empty candidate, or one that only restates the instruction: all scores 1.
- A candidate that is a summary of a different story than the source (e.g. it copies an unrelated example):
  Faithfulness 1, Coverage 1, Overall 1.

## Output
Output one JSON object only. Its first field, "rationale", is a brief analysis (at most 120 words, in
English) listing the specific errors, omissions and problems you found, quoting the candidate where useful.
Then the integer scores faithfulness, coverage, conciseness, fluency, overall (1-5) and the booleans
wrong_language, hallucination, repetition, truncated, where hallucination = at least one claim not supported
by the source; repetition = a phrase or sentence repeated; truncated = the candidate ends mid-sentence."""
SCHEMA = {"type": "object",
          "properties": {"rationale": {"type": "string"},
                         **{k: {"type": "integer", "minimum": 1, "maximum": 5} for k in KEYS},
                         **{k: {"type": "boolean"} for k in FLAGS}},
          "required": ["rationale"] + KEYS + FLAGS, "additionalProperties": False}
HERE = Path(__file__).resolve().parent
OUT = HERE / "judged"


def prompt(x):
    src, trunc = x["source"], ""
    if len(src) > SRC_CHARS:
        src, trunc = src[:SRC_CHARS] + " [...]", " (truncated for length)"
    si = x["lang"] == "sinhala"
    mt = MT_NOTE.format(wl="is NOT written in Sinhala" if x.get("wrong_language_script") else "is written in Sinhala") if si else ""
    return PROMPT.format(task_description=TASKDESC[x["task"]], language=x["lang"].capitalize(), mt_note=mt,
                         trunc=trunc, source=src, reference=x["reference"], candidate=x["candidate"],
                         fluency=FLUENCY_SI if si else FLUENCY_EN)


def call(server, user):
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "max_tokens": 600, "temperature": 0.0, "top_k": 1, "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "schema": SCHEMA}}}
    err = None
    for a in range(4):
        body["max_tokens"] = 600 * (a + 1)          # a cut-off rationale fails the parse: grow the budget,
        if a >= 2:                                  # and from the third try add a little sampling
            body.update(temperature=0.3, top_k=40, seed=a)
        try:
            r = requests.post(server + "/v1/chat/completions", json=body, timeout=900)
            r.raise_for_status()
            d = r.json()
            j = json.loads(d["choices"][0]["message"]["content"])
            if all(isinstance(j.get(k), int) and 1 <= j[k] <= 5 for k in KEYS):
                return j, d.get("usage", {}), None
            err = f"bad scores {j}"
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:300]
        time.sleep(3 * (a + 1))
    return None, None, err


def summary():
    res = {}
    for f in sorted(OUT.glob("*.jsonl")):
        rows = list({r["id"]: r for r in map(json.loads, open(f, encoding="utf-8")) if r.get("verdict")}.values())
        res[f.stem] = {"n": len(rows), **{k: round(statistics.mean(r["verdict"][k] for r in rows), 3) for k in KEYS},
                       **{k: sum(bool(r["verdict"][k]) for r in rows) for k in FLAGS}}
    json.dump(res, open(HERE / "summary.json", "w"), indent=1)
    for k, v in res.items():
        print(f"{k:75s} " + " ".join(f"{x[:5]} {v[x]}" for x in v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=str(HERE / "items.jsonl")); ap.add_argument("--trans")
    ap.add_argument("--server", default="http://127.0.0.1:8080"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--dump-prompt"); ap.add_argument("--only", help="substring filter on file name (smoke tests)")
    ap.add_argument("--shard", help="K/N: judge only items with crc32(file|id) %% N == K (split across machines)")
    a = ap.parse_args()
    if a.summary:
        return summary()
    xs = [json.loads(l) for l in open(a.items, encoding="utf-8")]
    if a.only:
        xs = [x for x in xs if a.only in x["file"]]
    if a.shard:                                   # "K/N" = that shard only, "!K/N" = everything except it
        neg = a.shard.startswith("!")
        k, n = map(int, a.shard.lstrip("!").split("/"))
        xs = [x for x in xs if (zlib.crc32(f"{x['file']}|{x['id']}".encode()) % n == k) != neg]
    if any(x["source"] is None for x in xs):
        T = {r["image_id"]: r["translated_answer_en"] for r in json.load(open(a.trans, encoding="utf-8"))["records"]}
        for x in xs:
            if x["source"] is None:
                x["source"] = T[x["source_key"]]
    if a.dump_prompt:
        seen, out = set(), []
        for x in xs:
            k = (x["setting"], x["task"], x["lang"])
            if k not in seen:
                seen.add(k); out.append({"key": "/".join(k), "file": x["file"], "id": x["id"], "user": prompt(x)})
        json.dump({"system": SYSTEM, "schema": SCHEMA, "prompts": out}, open(a.dump_prompt, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        return
    OUT.mkdir(exist_ok=True)
    done = set()
    for f in OUT.glob("*.jsonl"):
        done |= {(f.stem, r["id"]) for r in map(json.loads, filter(str.strip, open(f, encoding="utf-8"))) if r.get("verdict")}
    todo = [x for x in xs if (x["file"], x["id"]) not in done]
    random.Random(0).shuffle(todo)
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} to judge ({len(done)} done)", flush=True)

    def work(x):
        if not x["candidate"].strip():
            return x, {"rationale": "Empty candidate.", **{k: 1 for k in KEYS}, **{k: False for k in FLAGS}}, {}, None
        return (x, *call(a.server, prompt(x)))

    t0, n, fail, ptok = time.time(), 0, 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fu in as_completed([ex.submit(work, x) for x in todo]):
            x, v, u, err = fu.result()
            n += 1
            if v is None:
                fail += 1; print(f"  FAILED {x['file']}/{x['id']}: {err}", flush=True); continue
            if x["lang"] == "sinhala":
                v["wrong_language_judge"] = v["wrong_language"]
                v["wrong_language"] = bool(x.get("wrong_language_script"))
            with open(OUT / f"{x['file']}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": x["id"], "verdict": v, "prompt_tokens": (u or {}).get("prompt_tokens")},
                                   ensure_ascii=False) + "\n")
            ptok += (u or {}).get("prompt_tokens") or 0
            if n % 200 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)} {el / 60:.1f} min, ETA {el / n * (len(todo) - n) / 60:.0f} min, "
                      f"{fail} failed, mean prompt {ptok / max(1, n - fail):.0f} tok", flush=True)
    if fail:
        raise SystemExit(f"{fail} failed; rerun to retry")


if __name__ == "__main__":
    main()

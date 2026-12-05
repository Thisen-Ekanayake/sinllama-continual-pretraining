#!/usr/bin/env python3
"""LLM judge for the summarization outputs: Qwen3.5-9B Q4_K_M on llama-server (thinking off, temperature 0,
JSON-schema-constrained output), with the rubric of ../judge_prompt.md.

The judge reads everything in English. For Sinhala tasks, the source, the reference and the candidate are
NLLB-200 3.3B translations (translated_en.json from prep_translate.py + translate_si_en.py), and the judge is
told to ignore translation artifacts. The judge is blind to model and setting, and items go out in shuffled
order. Empty candidates score 1 on everything without a call.
Output: judged/<setting>/<file>.jsonl (resumable by id), then summary.json.
Usage: python judge_qwen.py --pred-root DIR --samples DIR --trans translated_en.json [--limit N] [--workers 2]
       python judge_qwen.py --summary
Env: SETTINGS=a,b (pred subfolders under --pred-root, default finetuned,one_shot).
"""
import argparse, json, os, random, re, statistics, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests

KEYS = ["faithfulness", "coverage", "conciseness", "fluency", "overall"]
FLAGS = ["wrong_language", "hallucination", "repetition", "truncated"]
PROMO = re.compile(r"[^.!?]*best of our journalism in one place[.!?]?")
SRC_CHARS = 40000          # about 10k tokens; longer sources are cut and the judge is told
TASKDESC = {"xlsum": "a single news article, summarized in one sentence",
            "m2ds": "a cluster of related news articles, summarized in a few sentences"}
SYSTEM = ("You are an expert evaluator of news summaries. You judge one candidate summary at a time against its "
          "source and a human-written reference summary. You are strict, consistent and evidence-based. You never "
          "reward length for its own sake, and you are not swayed by fluent wording that the source does not support.")
MT_NOTE = ("The original texts are in Sinhala. The source, the reference and the candidate below are all machine "
           "translations into English (NLLB-200). Ignore translation artifacts (awkward wording, odd word choices, "
           "transliterated names, grammar slips) unless they make the meaning impossible to recover, and judge the "
           "content the original Sinhala expressed. Judge fluency as the fluency of the Sinhala original would show "
           "through the translation: penalize repetition, broken or run-on text, but not translation style.")
PROMPT = """## Task
The candidate summary below was written for {task_description}. The original summary was written in {language}.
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
Read the source first, then the reference, then the candidate. The reference shows what a good summary covers
and how long it is, but the source is the ground truth: a candidate may state a fact the reference omits, as long
as the source supports it.

Rate each criterion on an integer scale from 1 to 5:
1. faithfulness: is every claim in the candidate supported by the source? 5 = all claims supported; 4 = one minor
   imprecision; 3 = one clear unsupported or wrong detail; 2 = several errors or one that changes the main point;
   1 = mostly fabricated or about a different story. Invented names, numbers, dates, quotes or events are errors.
2. coverage: does it capture the main point(s) of the source, as the reference does? 5 = all key points; 3 = the
   main event but misses important points; 1 = misses the main point. For multi-article clusters, a summary that
   covers only one article when the others add key information scores at most 3.
3. conciseness: free of padding, repetition and irrelevant detail, at a length suited to the task (XL-Sum: one
   sentence of about the reference's length; M2DS: a few sentences of about the reference's length)? 5 = tight and
   on target; 3 = noticeably too long or with irrelevant or copied background; 1 = rambling, a repetition loop,
   text running on into another article or a new "Article:" / "Summary:" block, or cut off mid-sentence. Copying
   long passages of the source verbatim instead of summarizing scores at most 3.
4. fluency: grammatical, clear and readable? 5 = natural and correct; 3 = understandable with clear errors;
   1 = largely unreadable.
5. overall: holistic usefulness to a reader who has not seen the source. Not necessarily the average, but if
   faithfulness <= 2 then overall <= 2.
Special cases: an empty candidate, or one that only restates the instruction, scores 1 everywhere. A candidate
about a different story than the source scores faithfulness 1, coverage 1, overall 1. If the original candidate
was not in {language} (e.g. it is in English for a Sinhala task), set wrong_language true, fluency 1 and cap the
other scores at 2.
Flags: hallucination = at least one claim not supported by the source; repetition = a phrase or sentence repeated;
truncated = the candidate ends mid-sentence.

First write a brief rationale (at most 80 words) naming the specific errors and omissions, then the scores and
flags. Output JSON only."""
SCHEMA = {"type": "object",
          "properties": {"rationale": {"type": "string"},
                         **{k: {"type": "integer", "minimum": 1, "maximum": 5} for k in KEYS},
                         **{k: {"type": "boolean"} for k in FLAGS}},
          "required": ["rationale"] + KEYS + FLAGS, "additionalProperties": False}
HERE = Path(__file__).resolve().parent
OUT = HERE / "judged"


def items(pred_root, samples, trans):
    T = {r["image_id"]: r for r in json.load(open(trans, encoding="utf-8"))["records"]} if trans else {}
    tr = lambda k: T[k]["translated_answer_en"]
    S = {f: {it["id"]: it for it in json.load(open(samples / f"{f}.json", encoding="utf-8"))["items"]}
         for f in ["xlsum_si", "xlsum_en", "m2ds_si", "m2ds_en"]}
    out = []
    for setting in os.environ.get("SETTINGS", "finetuned,one_shot").split(","):
        for p in sorted((pred_root / setting).glob("*.jsonl")):
            task, lang = p.stem.split("_")[:2]
            key = f"{task}_{lang[:2]}"
            clean = (lambda t: " ".join(PROMO.sub(" ", t).split())) if key == "m2ds_en" else (lambda t: " ".join(t.split()))
            for l in open(p, encoding="utf-8"):
                r = json.loads(l)
                it, i = S[key][r["id"]], r["id"]
                if lang == "sinhala":
                    src, ref = tr(f"src|{key}|{i}"), tr(f"ref|{key}|{i}")
                    cand = tr(f"pred|{setting}|{p.name}|{i}") if r["prediction"].strip() else ""
                    if task == "m2ds":
                        src = "\n\n".join(f"Article {k}: {a}" for k, a in enumerate(src.split("\n\n"), 1))
                else:
                    src = it["text"] if task == "xlsum" else "\n\n".join(
                        f"Article {k}: {' '.join(a.split())}" for k, a in
                        enumerate([d for d in it["document"].split("|||||") if d.strip()], 1))
                    ref, cand = clean(it["summary"]), clean(r["prediction"])
                out.append({"setting": setting, "file": p.name, "id": i, "task": task, "lang": lang,
                            "source": src, "reference": ref, "candidate": cand,
                            "candidate_original": r["prediction"]})
    return out


def prompt(x):
    src, trunc = x["source"], ""
    if len(src) > SRC_CHARS:
        src, trunc = src[:SRC_CHARS] + " [...]", (" (truncated for length; do not penalize the candidate for "
                                                  "content that appears only in the reference)")
    return PROMPT.format(task_description=TASKDESC[x["task"]], language=x["lang"].capitalize(),
                         mt_note=("\n" + MT_NOTE + "\n") if x["lang"] == "sinhala" else "", trunc=trunc,
                         source=src, reference=x["reference"], candidate=x["candidate"])


def call(server, user):
    body = {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "max_tokens": 600, "temperature": 0.0, "top_k": 1, "seed": 0,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "verdict", "schema": SCHEMA}}}
    err = None
    for a in range(4):
        # a cut-off rationale (max_tokens) fails the JSON parse and greedy decoding would repeat it:
        # later attempts get a larger budget and, from the third on, a little sampling
        body["max_tokens"] = 600 * (a + 1)
        if a >= 2:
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
    for f in sorted(OUT.glob("*/*.jsonl")):
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        rows = list({r["id"]: r for r in rows if r.get("verdict")}.values())
        res[f"{f.parent.name}/{f.stem}"] = {"n": len(rows),
                                            **{k: round(statistics.mean(r["verdict"][k] for r in rows), 2) for k in KEYS},
                                            **{k: sum(bool(r["verdict"][k]) for r in rows) for k in FLAGS}}
    json.dump(res, open(HERE / "summary.json", "w"), indent=1)
    for k, v in res.items():
        print(f"{k:55s} " + " ".join(f"{x[:5]} {v[x]}" for x in v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", type=Path); ap.add_argument("--samples", type=Path); ap.add_argument("--trans")
    ap.add_argument("--server", default="http://127.0.0.1:8080"); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--summary", action="store_true")
    ap.add_argument("--dump-prompt", help="write one filled prompt per task to this file and exit")
    a = ap.parse_args()
    if a.summary:
        return summary()
    xs = items(a.pred_root, a.samples, a.trans)
    if a.dump_prompt:
        seen, out = set(), []
        for x in xs:
            if (x["task"], x["lang"]) not in seen:
                seen.add((x["task"], x["lang"])); out.append({"system": SYSTEM, "user": prompt(x), "schema": SCHEMA})
        json.dump(out, open(a.dump_prompt, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return
    done = set()
    for f in OUT.glob("*/*.jsonl"):
        done |= {(f.parent.name, f.name, r["id"]) for r in map(json.loads, open(f, encoding="utf-8")) if r.get("verdict")}
    todo = [x for x in xs if (x["setting"], x["file"], x["id"]) not in done]
    random.Random(0).shuffle(todo)
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} to judge ({len(done)} done)", flush=True)

    def work(x):
        if not x["candidate"].strip():
            v = {"rationale": "Empty candidate.", **{k: 1 for k in KEYS}, **{k: False for k in FLAGS}}
            return x, v, {}, None
        v, u, err = call(a.server, prompt(x))
        return x, v, u, err

    t0, n, fail, ptok = time.time(), 0, 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fu in as_completed([ex.submit(work, x) for x in todo]):
            x, v, u, err = fu.result()
            n += 1
            if v is None:
                fail += 1; print(f"  FAILED {x['setting']}/{x['file']}/{x['id']}: {err}", flush=True); continue
            (OUT / x["setting"]).mkdir(parents=True, exist_ok=True)
            with open(OUT / x["setting"] / x["file"], "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": x["id"], "verdict": v, "candidate_en": x["candidate"],
                                    "prompt_tokens": (u or {}).get("prompt_tokens")}, ensure_ascii=False) + "\n")
            ptok += (u or {}).get("prompt_tokens") or 0
            if n % 100 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"{n}/{len(todo)} {el / 60:.1f} min, ETA {el / n * (len(todo) - n) / 60:.0f} min, "
                      f"{fail} failed, mean prompt {ptok / max(1, n - fail):.0f} tok", flush=True)
    if fail:
        raise SystemExit(f"{fail} failed; rerun to retry")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""LLM-judge evaluation runner for summarization outputs based on judge_prompt.md.

Supports:
- Gemini API (google-genai or direct REST API)
- OpenAI-compatible endpoints (OpenAI, vLLM, llama-server)

Features:
- Full compliance with judge_prompt.md prompt format and criteria.
- Blind evaluation: model and setting (finetuned vs one_shot) are hidden from the judge.
- Shuffled execution order with reproducible seed.
- Resumable: writes to judged_eval.jsonl incrementally; resumes interrupted runs.
- Aggregate report generation: per model, setting, task, and language.
"""

import argparse
import glob
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

SYSTEM_PROMPT = """You are an expert evaluator of news summaries in Sinhala and English. You judge one candidate summary at a time against its source and a human-written reference summary. You are strict, consistent and evidence-based: every score must be justified by specific content in the source, the reference or the candidate. You never reward length for its own sake, and you are not swayed by fluent wording that is unsupported by the source."""

USER_PROMPT_TEMPLATE = """## Task
The candidate summary below was written for {task_description}. The summary must be in {language}.

## Source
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
Read the source first, then the reference, then the candidate. The reference shows what a good summary covers and how long it is, but the source is the ground truth: a candidate may state a fact the reference omits, as long as the source supports it. If the source was truncated, do not penalize the candidate for missing content that appears only in the reference.

Rate each criterion on an integer scale from 1 to 5:

1. Faithfulness: is every claim in the candidate supported by the source?
   5 = all claims supported; 4 = one minor imprecision (e.g. a rounded number); 3 = one clear unsupported or wrong detail; 2 = several errors or one error that changes the main point; 1 = mostly fabricated or about a different story.
   Contradictions, invented names, numbers, dates, quotes or events count as errors.

2. Coverage: does the candidate capture the main point(s) of the source, as the reference does?
   5 = all key points of the reference (or equivalent key points from the source); 3 = the main event but misses important points; 1 = misses the main point entirely.
   For multi-article clusters, a summary that covers only one article when the others add key information should not score above 3.

3. Conciseness: is it free of padding, repetition and irrelevant detail, at a length suited to the task?
   Target length: XL-Sum one sentence (roughly the reference's length); M2DS a few sentences (roughly the reference's length).
   5 = tight and on target; 3 = noticeably too long, or includes some irrelevant or copied background; 1 = rambling, a repetition loop, text that runs on into another article or a new "Article:" / "Summary:" block, or text cut off mid-sentence.
   A summary that copies long passages of the source verbatim, rather than summarizing, scores at most 3.

4. Fluency and language: is it grammatical, natural {language}?
   5 = natural and correct; 3 = understandable with clear errors (wrong word forms, awkward literal phrasing, broken script); 1 = largely ungrammatical or unreadable.
   If the candidate is not in {language} (or is mostly in another language), score 1 here AND cap all other criteria at 2.

Then give an overall score from 1 to 5: your holistic judgement of how useful this summary would be to a reader who has not seen the source. It need not be the average, but a summary with Faithfulness <= 2 cannot have an overall score above 2.

Special cases:
- An empty candidate, or one that only restates the instruction: all scores 1.
- A candidate that is a summary of a different story than the source (e.g. it copies an unrelated example): Faithfulness 1, Coverage 1, Overall 1.

## Output
First write a brief analysis (at most 120 words, in English) listing the specific errors, omissions and problems you found, quoting the candidate where useful. Then output exactly one JSON object on the last line, and nothing after it:

{"faithfulness": <1-5>, "coverage": <1-5>, "conciseness": <1-5>, "fluency": <1-5>, "overall": <1-5>, "wrong_language": <true|false>, "hallucination": <true|false>, "repetition": <true|false>, "truncated": <true|false>}

where hallucination = at least one claim not supported by the source; repetition = a phrase or sentence repeated; truncated = the candidate ends mid-sentence."""

PROMO = re.compile(r"[^.!?]*best of our journalism in one place[.!?]?")


def clean_reference(task_code: str, summary: str) -> str:
    if task_code == "m2ds_en":
        return " ".join(PROMO.sub(" ", summary).split())
    return summary


def format_source(task_code: str, item: dict) -> str:
    if "xlsum" in task_code:
        return item["text"]
    else:
        docs = item["document"].split("|||||")
        return "\n\n".join(f"Article {i+1}:\n{d.strip()}" for i, d in enumerate(docs))


def extract_verdict(text: str):
    """Extract analysis and JSON score dict from LLM response."""
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return None, None
    for line in reversed(lines):
        if line.startswith("{") and line.endswith("}"):
            try:
                data = json.loads(line)
                req_keys = ["faithfulness", "coverage", "conciseness", "fluency", "overall",
                            "wrong_language", "hallucination", "repetition", "truncated"]
                if all(k in data for k in req_keys):
                    analysis = "\n".join(lines[:-1]) if len(lines) > 1 else ""
                    return analysis, data
            except json.JSONDecodeError:
                pass
    # Try finding json via regex
    match = re.search(r"\{[^{}]*\"faithfulness\"[^{}]*\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            analysis = text[:match.start()].strip()
            return analysis, data
        except json.JSONDecodeError:
            pass
    return None, None


def call_gemini(api_key: str, model: str, prompt: str, session: requests.Session, max_retries: int = 5):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 600,
        }
    }
    for attempt in range(max_retries):
        try:
            resp = session.post(url, json=body, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
                return text, None
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(2 ** attempt + random.random(), 30)
                time.sleep(wait)
                continue
            return None, f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as e:
            if attempt == max_retries - 1:
                return None, str(e)
            time.sleep(2)
    return None, "Max retries exceeded"


def call_openai_compat(base_url: str, api_key: str, model: str, prompt: str, session: requests.Session, max_retries: int = 5):
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.0,
        "max_tokens": 600,
    }
    for attempt in range(max_retries):
        try:
            resp = session.post(url, headers=headers, json=body, timeout=120)
            if resp.status_code == 200:
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                return text, None
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** attempt + 1, 30))
                continue
            return None, f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as e:
            if attempt == max_retries - 1:
                return None, str(e)
            time.sleep(2)
    return None, "Max retries exceeded"


def load_all_items(base_dir: Path):
    """Load all 3200 candidate items and match them with sources."""
    task_map = {
        "xlsum_sinhala": ("xlsum_si", "a single news article, summarized in one sentence", "Sinhala"),
        "xlsum_english": ("xlsum_en", "a single news article, summarized in one sentence", "English"),
        "m2ds_sinhala": ("m2ds_si", "a cluster of related news articles, summarized in a few sentences", "Sinhala"),
        "m2ds_english": ("m2ds_en", "a cluster of related news articles, summarized in a few sentences", "English"),
    }

    # Load sources
    samples = {}
    for task_code in ["xlsum_si", "xlsum_en", "m2ds_si", "m2ds_en"]:
        sample_path = base_dir / f"samples/{task_code}.json"
        if not sample_path.exists():
            raise FileNotFoundError(f"Missing sample file: {sample_path}")
        s_data = json.load(open(sample_path, encoding="utf-8"))
        samples[task_code] = {it["id"]: it for it in s_data["items"]}

    items = []
    for setting in ["finetuned", "one_shot"]:
        folder = base_dir / setting
        for fpath in sorted(folder.glob("*.jsonl")):
            fname = fpath.stem
            # Match task prefix
            matched_task = None
            for t_prefix in ["xlsum_sinhala", "xlsum_english", "m2ds_sinhala", "m2ds_english"]:
                if fname.startswith(t_prefix):
                    matched_task = t_prefix
                    model_name = fname[len(t_prefix) + 1:]
                    break
            if not matched_task:
                continue

            task_code, task_desc, lang = task_map[matched_task]
            source_dict = samples[task_code]

            for line in open(fpath, encoding="utf-8"):
                if not line.strip():
                    continue
                row = json.loads(line)
                row_id = row["id"]
                cand = row["prediction"]
                src_item = source_dict[row_id]
                source_text = format_source(task_code, src_item)
                ref_text = clean_reference(task_code, src_item["summary"])

                item_uid = f"{setting}:{matched_task}:{model_name}:{row_id}"
                prompt = USER_PROMPT_TEMPLATE.format(
                    task_description=task_desc,
                    language=lang,
                    source=source_text,
                    reference=ref_text,
                    candidate=cand
                )

                items.append({
                    "uid": item_uid,
                    "setting": setting,
                    "task": matched_task,
                    "task_code": task_code,
                    "model": model_name,
                    "id": row_id,
                    "prompt": prompt,
                    "candidate": cand,
                    "reference": ref_text,
                })
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["gemini", "openai", "llama"], default="gemini")
    p.add_argument("--model", default="gemini-2.5-flash")
    p.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY", os.environ.get("OPENAI_API_KEY", "")))
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--out", default="judged_results.jsonl")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="Judge only first N items for testing")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    base_dir = Path(__file__).resolve().parent
    items = load_all_items(base_dir)
    print(f"Loaded {len(items)} items across all settings and models.")

    # Shuffle for blindness and fair distribution
    random.seed(args.seed)
    random.shuffle(items)

    if args.limit:
        items = items[:args.limit]
        print(f"Limited run to {len(items)} items.")

    out_path = base_dir / args.out
    done = {}
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                if d.get("scores"):
                    done[d["uid"]] = d
        print(f"Resuming: {len(done)} items already judged.")

    todo = [it for it in items if it["uid"] not in done]
    print(f"{len(todo)} items remaining to evaluate.")

    if not todo:
        print("Nothing to evaluate!")
        return

    session = requests.Session()

    def evaluate(item):
        # Special case: empty candidate
        if not item["candidate"].strip():
            return {
                "uid": item["uid"],
                "setting": item["setting"],
                "task": item["task"],
                "model": item["model"],
                "id": item["id"],
                "analysis": "Empty candidate.",
                "scores": {
                    "faithfulness": 1, "coverage": 1, "conciseness": 1, "fluency": 1, "overall": 1,
                    "wrong_language": False, "hallucination": False, "repetition": False, "truncated": False
                }
            }

        if args.backend == "gemini":
            raw_text, err = call_gemini(args.api_key, args.model, item["prompt"], session)
        else:
            raw_text, err = call_openai_compat(args.base_url, args.api_key, args.model, item["prompt"], session)

        if err or not raw_text:
            return {"uid": item["uid"], "error": err or "No response"}

        analysis, scores = extract_verdict(raw_text)
        if not scores:
            return {"uid": item["uid"], "error": f"Failed to parse verdict from: {raw_text[:200]}"}

        return {
            "uid": item["uid"],
            "setting": item["setting"],
            "task": item["task"],
            "model": item["model"],
            "id": item["id"],
            "analysis": analysis,
            "scores": scores
        }

    t0 = time.time()
    n_done = 0
    with open(out_path, "a", encoding="utf-8") as f_out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(evaluate, it): it for it in todo}
        for future in as_completed(futures):
            res = future.result()
            n_done += 1
            f_out.write(json.dumps(res, ensure_ascii=False) + "\n")
            f_out.flush()
            if "scores" in res:
                s = res["scores"]
                print(f"[{n_done}/{len(todo)}] {res['uid']}: overall={s['overall']} F={s['faithfulness']} C={s['coverage']} L={s['conciseness']} Fl={s['fluency']}")
            else:
                print(f"[{n_done}/{len(todo)}] {res['uid']}: ERROR {res.get('error')}")

    print(f"Finished evaluating in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()

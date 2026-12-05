#!/usr/bin/env python3
"""LLM judge (judge_prompt.md) over summarization/{finetuned,one_shot}/*.jsonl, via the OpenAI API.

The key is read from the OPENAI_API_KEY env var and is never written anywhere. The judge is blind to model and
setting: calls go out in shuffled order, and only source, reference and candidate are sent. Resumable: verdicts
are appended to judge_out/<setting>/<file>.jsonl, keyed by id.
Usage: OPENAI_API_KEY=... python judge.py [--model gpt-5.5] [--effort medium] [--workers 8] [--limit N]
       python judge.py --summary            (aggregate means only, no API calls)
"""
import argparse, json, os, random, re, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parent / "results/data/sum100_1shot/samples"
OUT = HERE / "judge_out"
PROMO = re.compile(r"[^.!?]*best of our journalism in one place[.!?]?")
KEYS = ["faithfulness", "coverage", "conciseness", "fluency", "overall"]

doc = (HERE / "judge_prompt.md").read_text(encoding="utf-8")
blocks = re.findall(r"```\n(.*?)```", doc, re.S)
SYSTEM, USER = blocks[0].strip(), blocks[1].strip()
TASKDESC = {"xlsum": "a single news article, summarized in one sentence",
            "m2ds": "a cluster of related news articles, summarized in a few sentences"}


def source_text(task, item):
    if task.startswith("xlsum"):
        return item["text"]
    docs = [d.strip() for d in item["document"].split("|||||") if d.strip()]
    return "\n\n".join(f"Article {k}: {d}" for k, d in enumerate(docs, 1))


def jobs():
    S = {}
    for f in ["xlsum_si", "xlsum_en", "m2ds_si", "m2ds_en"]:
        s = json.load(open(SAMPLES / f"{f}.json", encoding="utf-8"))
        S[(f.split("_")[0], "sinhala" if f.endswith("_si") else "english")] = {it["id"]: it for it in s["items"]}
    out = []
    for setting in ["finetuned", "one_shot"]:
        for p in sorted((HERE / setting).glob("*.jsonl")):
            task, lang = p.stem.split("_")[:2]
            items = S[(task, lang)]
            for l in open(p, encoding="utf-8"):
                r = json.loads(l)
                it = items[r["id"]]
                clean = (lambda t: " ".join(PROMO.sub(" ", t).split())) if (task, lang) == ("m2ds", "english") \
                    else (lambda t: " ".join(t.split()))
                user = (USER.replace("{task_description}", TASKDESC[task]).replace("{language}", lang.capitalize())
                        .replace("{source}", source_text(task, it)).replace("{reference}", clean(it["summary"]))
                        .replace("{candidate}", clean(r["prediction"]) or "(empty)"))
                out.append((setting, p.name, r["id"], user))
    return out


def call(model, effort, user, key):
    body = {"model": model, "reasoning": {"effort": effort},
            "input": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
    req = urllib.request.Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for a in range(6):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                d = json.load(r)
            text = "".join(c.get("text", "") for o in d.get("output", []) if o.get("type") == "message"
                           for c in o.get("content", []))
            m = re.findall(r"\{[^{}]*\"faithfulness\"[^{}]*\}", text, re.S)
            v = json.loads(m[-1])
            assert all(isinstance(v[k], int) and 1 <= v[k] <= 5 for k in KEYS)
            return {"verdict": v, "analysis": text[:text.rfind(m[-1])].strip(), "usage": d.get("usage", {})}
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code in (400, 401, 403, 404):
                raise RuntimeError(f"HTTP {e.code}: {msg}")
            time.sleep(min(60, 5 * 2 ** a))
        except Exception:
            time.sleep(min(60, 5 * 2 ** a))
    return None


def summary():
    res = {}
    for f in sorted(OUT.glob("*/*.jsonl")):
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        res[f"{f.parent.name}/{f.stem}"] = {"n": len(rows), **{k: round(sum(r["verdict"][k] for r in rows) / len(rows), 2)
                                            for k in KEYS},
                                            **{k: sum(bool(r["verdict"].get(k)) for r in rows)
                                               for k in ["wrong_language", "hallucination", "repetition", "truncated"]}}
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)
    for k, v in res.items():
        print(f"{k:52s} " + " ".join(f"{x[:5]} {v[x]}" for x in v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5.5"); ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    key = os.environ["OPENAI_API_KEY"]
    done = set()
    for f in OUT.glob("*/*.jsonl"):
        done |= {(f.parent.name, f.name, json.loads(l)["id"]) for l in open(f, encoding="utf-8")}
    todo = [j for j in jobs() if j[:3] not in done]
    random.Random(0).shuffle(todo)
    if a.limit:
        todo = todo[:a.limit]
    print(f"{len(todo)} to judge ({len(done)} done), model {a.model}, effort {a.effort}", flush=True)
    lock, tok, n, fail = threading.Lock(), [0, 0], 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(call, a.model, a.effort, j[3], key): j for j in todo}
        for fu in as_completed(futs):
            setting, name, i, _ = futs[fu]
            r = fu.result()
            with lock:
                if r is None:
                    fail += 1; continue
                (OUT / setting).mkdir(parents=True, exist_ok=True)
                with open(OUT / setting / name, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": i, **r, "judge": a.model, "effort": a.effort}, ensure_ascii=False) + "\n")
                tok[0] += r["usage"].get("input_tokens", 0); tok[1] += r["usage"].get("output_tokens", 0); n += 1
                if n % 50 == 0 or n == len(todo):
                    print(f"{n}/{len(todo)} judged, {fail} failed, tokens in {tok[0]} out {tok[1]}", flush=True)
    print(f"done: {n} judged, {fail} failed, tokens in {tok[0]} out {tok[1]}")


main()

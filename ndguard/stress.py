"""ndguard stress protocol (phase P4): ST-1, long prompts in a long session. Standard library only.

Does a server give the same answer to the same long prompt over a long session? Prompts are saved token ids (12 prompts: 6 simulated
fault-explanation sources cut at 1,400 and 2,500 tokens; Llama 3 tokenizer, so they are valid for Llama-3-family models; pass --prompts
for another model). Sending ids fixes the chat template's date by construction. Calls: /completion, temperature 0, seed 0, no prompt cache,
16 answer tokens, top-20 log-probabilities; rep-major over the prompts. The session's first SKIP calls are set aside.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

SKIP = 2          # first calls of a session set aside (a cold start is not the question)
LATE = 100        # an odd call at index >= LATE is "late"
N_PREDICT = 16
TOP_K = 20
DEFAULT_PROMPTS = Path(__file__).parent / "data" / "st1_prompts.json"


def load_prompts(path=None) -> dict:
    return json.load(open(path or DEFAULT_PROMPTS))


def completion_call(url: str, ids: list[int], timeout_s: float = 120.0) -> dict:
    body = {"prompt": ids, "n_predict": N_PREDICT, "temperature": 0.0, "seed": 0, "cache_prompt": False, "stream": False, "n_probs": TOP_K}
    r = urllib.request.Request(url.rstrip("/") + "/completion", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(r, timeout=timeout_s) as f:
            resp = json.loads(f.read())
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        return {"status": "error", "error": str(e)[:300], "tokens": [], "latency_ms": (time.perf_counter() - t0) * 1000}
    toks = [{"id": t["id"], "logprob": t["logprob"], "top": {a["id"]: a["logprob"] for a in t.get("top_logprobs", [])}}
            for t in resp.get("completion_probabilities") or []]
    return {"status": "ok", "reply": resp.get("content"), "tokens": toks, "latency_ms": (time.perf_counter() - t0) * 1000}


def run(doc: dict, url: str, session: str, reps: int, out_path: str, temp_fn: Optional[Callable[[], float]] = None,
        temp_every: int = 12, caller: Callable = completion_call) -> dict:
    """reps passes over the prompts; one row per call in out_path; a temperature row every temp_every calls in <out>.temps.jsonl."""
    counts, n = collections.Counter(), 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a") as f, open(out_path.replace(".jsonl", ".temps.jsonl"), "a") as ft:
        for rep in range(reps):
            for req in doc["requests"]:
                if temp_fn is not None and n % temp_every == 0:
                    try:
                        ft.write(json.dumps({"session": session, "call": n, "temp_c": temp_fn()}) + "\n"); ft.flush()
                    except Exception as e:      # a missed reading is logged, never fatal
                        ft.write(json.dumps({"session": session, "call": n, "error": str(e)[:200]}) + "\n")
                res = caller(url, req["ids"])
                counts[res["status"]] += 1
                f.write(json.dumps({"id": req["id"], "length": req.get("length"), "session": session, "rep": rep, "call": n} | res) + "\n")
                f.flush()
                n += 1
    return dict(counts)


def fingerprint(r: dict) -> Optional[str]:
    """Bit-level fingerprint of a call: the full token record, else the reply text (engines without log-probabilities)."""
    if r.get("status") != "ok":
        return None
    if r.get("tokens"):
        return hashlib.sha256(json.dumps(r["tokens"], sort_keys=True).encode()).hexdigest()
    if r.get("reply") is not None:
        return hashlib.sha256(r["reply"].encode()).hexdigest()
    return None


def garbage(r: dict) -> bool:
    """The known failure: '@' bursts (NaN logits) or a missing / non-finite log-probability."""
    if "@@@" in (r.get("reply") or ""):
        return True
    for t in r.get("tokens") or []:
        lp = t.get("logprob")
        if lp is None or (isinstance(lp, float) and not math.isfinite(lp)):
            return True
    return False


def analyse_session(rows: list[dict]) -> dict:
    rows = sorted(rows, key=lambda r: r.get("call", r.get("_i", 0)))
    seq, failed = collections.defaultdict(list), 0
    for i, r in list(enumerate(rows))[SKIP:]:
        k = fingerprint(r)
        if k is None:
            failed += 1
            continue
        seq[r["id"]].append((i, k))
    odd = []
    for calls in seq.values():
        mode = collections.Counter(k for _, k in calls).most_common(1)[0][0]
        odd += [i for i, k in calls if k != mode]
    varying = sorted(pid for pid, calls in seq.items() if len({k for _, k in calls}) > 1)
    lat = [r["latency_ms"] for r in rows if r.get("latency_ms")]
    if not varying and not failed:
        reading = "holds"
    elif odd and min(odd) >= LATE and not failed:
        reading = "late failures"
    else:
        reading = "varies"
    return {"calls": len(rows), "prompts": len(seq), "varying": len(varying), "varying_ids": varying, "odd": len(odd),
            "first_odd_call": min(odd) if odd else None, "odd_after_100": sum(i >= LATE for i in odd), "failed": failed,
            "garbage": sum(garbage(r) for r in rows), "median_s": round(statistics.median(lat) / 1000, 3) if lat else None, "reading": reading}


def analyse(rows: list[dict]) -> dict:
    for i, r in enumerate(rows):
        r.setdefault("_i", i)
    return {s: analyse_session([r for r in rows if r["session"] == s]) for s in sorted({r["session"] for r in rows})}

"""ndguard client (phase P2): canary calls to an OpenAI-compatible llama.cpp server. Standard library only.

The request body mirrors the research harness (bench.nd_probs.body): chat endpoint, temperature 0, seed 0, no prompt cache, no streaming,
logprobs with the 20 best alternatives, optional grammar and a pinned date for chat templates that write today's date into the prompt.
The returned call has the shape core.record() reads: {"status": "ok"|"error", "reply", "tokens": [{"id","logprob","top"}], "latency_ms"}.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

TOP_K = 20


def body(req: dict, date_string: str | None = None) -> dict:
    msgs = req.get("messages") or [{"role": "user", "content": req["prompt"]}]
    b = {"messages": msgs, "max_tokens": req["max_tokens"], "temperature": 0.0, "seed": 0, "cache_prompt": False,
         "stream": False, "logprobs": True, "top_logprobs": TOP_K}
    if req.get("grammar") is not None:
        b["grammar"] = req["grammar"]
    if date_string:
        b["chat_template_kwargs"] = {"date_string": date_string}
    return b


def tokens_of(resp: dict) -> list[dict]:
    content = ((resp.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
    return [{"id": t["id"], "logprob": t["logprob"], "top": {str(a["id"]): a["logprob"] for a in t.get("top_logprobs", [])}}
            for t in content]


def chat_call(url: str, req: dict, timeout_s: float = 120.0, date_string: str | None = None) -> dict:
    data = json.dumps(body(req, date_string)).encode()
    r = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=data,
                               headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(r, timeout=timeout_s) as f:
            resp = json.loads(f.read())
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        return {"status": "error", "error": str(e)[:300], "reply": None, "tokens": [], "latency_ms": (time.perf_counter() - t0) * 1000}
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    return {"status": "ok", "reply": msg.get("content"), "tokens": tokens_of(resp), "latency_ms": (time.perf_counter() - t0) * 1000}


def wait_healthy(url: str, timeout_s: float = 300.0, poll_s: float = 2.0) -> bool:
    """True once GET /health answers with 'ok' (llama-server's own readiness check)."""
    end = time.time() + timeout_s
    while time.time() < end:
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=2) as f:
                if b"ok" in f.read():
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(poll_s)
    return False

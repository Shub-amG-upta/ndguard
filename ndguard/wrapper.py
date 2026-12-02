"""ndguard GuardedClient (phase P5): call a llama.cpp server through the guard from your own Python agent. Standard library only.

    client = GuardedClient(url, Guard(url, canary_request, switch, startup_log=...))
    reply = client.chat({"prompt": "...", "max_tokens": 60})        # same call dict as ndguard.client.chat_call

Before every core.BLOCK-th call (the first call included) the guard sends the canary pair and, if it differs, restarts the server with the
fix. Calls are serialized under one lock, so no request is in flight while the server restarts. A guard error (no fix in this build, the
restart did not come back) never crashes the agent unless strict=True: the call goes on unguarded, `client.errors` records why and
reply["ndguard"]["unguarded"] is True from then on, so the agent can tell.
"""
from __future__ import annotations

import threading
from typing import Callable

from . import core
from .client import chat_call
from .guard import Guard, NoFixInBuild, SwitchFailed


class GuardedClient:
    def __init__(self, url: str, guard: Guard, call_fn: Callable = chat_call, strict: bool = False, block: int = core.BLOCK,
                 serializer=None):
        self.url, self.guard, self._call, self.strict, self.block = url, guard, call_fn, strict, block
        self.serializer = serializer          # runtimes.SerializeCalls: once its remedy is applied, calls run under its lock
        self.calls, self.events, self.errors, self.unguarded = 0, [], [], False
        self._lock = threading.RLock()

    def _check_if_due(self) -> None:
        if self.calls % self.block != 0:
            return
        try:
            ev = self.guard.before_block()
            ev["call"] = self.calls
            self.events.append(ev)
            self.unguarded = False
        except (NoFixInBuild, SwitchFailed) as e:
            self.errors.append({"call": self.calls, "error": f"{type(e).__name__}: {e}"})
            self.unguarded = True
            if self.strict:
                raise

    def chat(self, req: dict, **kw) -> dict:
        with self._lock:
            self._check_if_due()
            self.calls += 1
            fn = lambda: self._call(self.url, req, **kw)  # noqa: E731
            reply = self.serializer.run(fn) if self.serializer is not None else fn()
            reply["ndguard"] = {"capped": self.guard.policy.capped, "switches": self.guard.policy.switches, "unguarded": self.unguarded}
            if self.guard.triggers:
                reply["ndguard"]["trigger_actions"] = self.guard.trigger_actions
            return reply

    def status(self) -> dict:
        p = self.guard.policy
        return {"calls": self.calls, "block": self.block, "capped": p.capped, "switches": p.switches, "false_alarms": p.false_alarms,
                "unguarded": self.unguarded, "events": self.events[-50:], "errors": self.errors[-50:]}

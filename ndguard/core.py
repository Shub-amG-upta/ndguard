"""ndguard core (phase P1): the canary check and the switch policy. Standard library only.

A *call* is a dict as written by the research harness (bench.nd_probs) or by a client built on the same shape:
{"status": "ok", "tokens": [{"id": int, "logprob": float, "top": {...}}, ...], ...}.
The record of a call is its token list exactly (ids, log-probabilities, top candidates); a call that did not return ok has no record.

Canary check = the same prompt sent twice to the same server: "equal" if both calls are ok and have the same record, else "differ"
(a failed call counts as "differ", exactly as the M9-S162 driver decided; a server that fails its canary is not trusted).

Policy (M9-S162 / M9-S170, registered): before every block of BLOCK calls send the canary twice; if the pair differs and the server is
not capped, switch (restart with the fix, ND_HMX_NHVX=1) and re-check the canary pair there; a pair that differs on a capped server
is logged and nothing else happens (no further action, no second switch).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

BLOCK = 20                     # registered: one block = one pass of the 20 agent prompts
FIX_ENV = {"ND_HMX_NHVX": "1"}  # the switch for llama.cpp's Hexagon backend: HMX matrix multiplies on one thread


def record(call: dict) -> str | None:
    """Canonical key of a call's token record, or None when the call has no usable record."""
    if call.get("status") != "ok" or not call.get("tokens"):
        return None
    return json.dumps(call["tokens"], sort_keys=True)


def canary_verdict(a: dict, b: dict) -> str:
    ka, kb = record(a), record(b)
    return "equal" if ka is not None and ka == kb else "differ"


@dataclass
class Policy:
    capped: bool = False                 # is the server already running with the fix?
    block: int = 0                       # blocks started so far
    switches: int = 0
    false_alarms: int = 0                # pairs that differed on a capped server
    log: list = field(default_factory=list)

    def check(self, a: dict, b: dict) -> str:
        """Feed one canary pair; returns "go" (equal), "switch" (restart with the fix, then call after_switch) or "logged" (differs while capped)."""
        v = canary_verdict(a, b)
        k = self.block
        self.block += 1
        if v == "equal":
            act = "go"
        elif not self.capped:
            act = "switch"
        else:
            act = "logged"
            self.false_alarms += 1
        self.log.append({"block": k, "canary_equal": v == "equal", "action": act})
        return act

    def after_switch(self, a: dict, b: dict) -> bool:
        """Call after the restart with the fix: records the switch and re-checks the pair there; returns True if the pair is equal."""
        self.capped = True
        self.switches += 1
        ok = canary_verdict(a, b) == "equal"
        self.log[-1]["canary_after_equal"] = ok
        return ok

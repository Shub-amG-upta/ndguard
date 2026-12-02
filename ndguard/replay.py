"""Replay a stored guard run (M9-S162 / M9-S170 layout) through the Policy and compare with what the driver did.

    python -m ndguard.replay <run dir>            # e.g. results/nd/m9_s162_sm8650
Per arm (AD_a, AC_a, AC_b, AD_b): blocks 0-4, canary pair in <arm>.canary<k>.jsonl, the driver's decision in <arm>.events.jsonl.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .core import Policy

ARMS = ("AD_a", "AC_a", "AC_b", "AD_b")


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path) if x.strip()]


def replay_arm(d: Path, arm: str) -> dict:
    pol = Policy(capped=arm.startswith("AC"))
    events = load(d / f"{arm}.events.jsonl")
    out = []
    for e in events:
        k = e["block"]
        pair = load(d / f"{arm}.canary{k}.jsonl")
        act = pol.check(pair[0], pair[1])
        if act == "switch":
            after = load(d / f"{arm}.canary{k}.after.jsonl")
            pol.after_switch(after[0], after[1])
        out.append({"block": k, "policy_switched": act == "switch", "driver_switched": bool(e["switched"])})
    return {"arm": arm, "blocks": out, "agree": all(o["policy_switched"] == o["driver_switched"] for o in out),
            "switches": pol.switches, "false_alarms": pol.false_alarms,
            "first_switch_check": next((o["block"] + 1 for o in out if o["policy_switched"]), None)}


def replay(d: Path) -> dict:
    return {a: replay_arm(d, a) for a in ARMS}


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=1))

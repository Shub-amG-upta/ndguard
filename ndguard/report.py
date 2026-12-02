"""ndguard report (phase P4): one JSON document and one text rendering for every screening command."""
from __future__ import annotations

import datetime
import json

from . import __version__

READ = {"holds": "no changed calls: the engine repeated in this session",
        "varies": "changed calls: the engine does NOT repeat in this session",
        "late failures": "changed calls only after call 100: a long session breaks it, a short test would pass"}


def build(kind: str, result: dict, device: dict | None = None) -> dict:
    return {"tool": "ndguard", "version": __version__, "kind": kind,
            "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "device": device or {}, "result": result}


def to_text(rep: dict) -> str:
    k, r = rep["kind"], rep["result"]
    lines = [f"ndguard {rep['version']} {k} ({rep['time_utc']})"]
    if rep["device"]:
        lines.append("device: " + ", ".join(f"{a}={b}" for a, b in rep["device"].items()))
    if k == "stress":
        for sess, s in r.items():
            lines.append(f"[{sess}] {s['reading'].upper()}: {READ.get(s['reading'], '')}")
            lines.append(f"    calls {s['calls']}, prompts varying {s['varying']} of {s['prompts']}, odd calls {s['odd']} "
                         f"(first at call {s['first_odd_call']}, after 100: {s['odd_after_100']}), failed {s['failed']}, garbage {s['garbage']}, median {s['median_s']} s")
    elif k == "race-test":
        lines.append(f"verdict: {r['verdict']} ({r['prompts_varying']} prompts vary in the default, {r['prompts_read']} read, {len(r['prompts_undetermined'])} undetermined)")
        for pid, p in sorted(r["per_prompt"].items()):
            lines.append(f"    {pid}: {p['changed_calls']} changed of {p['calls']}, {p['variants']} variants, {p['recurring_variants']} recurring, "
                         f"mode equals fixed: {p['mode_equals_fixed']}")
    elif k == "phone-plan":
        lines += [f"{a}: {b}" for a, b in r.items()]
    else:
        lines.append(json.dumps(r, indent=1))
    return "\n".join(lines)

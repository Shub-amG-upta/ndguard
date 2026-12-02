"""ndguard race-free-answer test (phase P4). Two configurations are enough.

Input: the calls of a default configuration (D) and of a fixed configuration (C) over the same prompts (rows with id, status, tokens/reply).
Per prompt that varies in D: the *race-free answer* is D's most common record. Evidence for a corruption race: (a) D's changed calls never
recur (every changed record is unique), and (b) D's most common record equals the fixed configuration's record. Recurring changed records
point to a choice between code paths instead.
A prompt whose default calls are all different has no most common record: it is left out ("undetermined"); with every varying prompt undetermined there is no reading.
Verdict: "corruption race" (every read prompt shows (a) and (b)), "choice between code paths" (some prompt has a recurring changed
record), "fixed configuration not repeatable" (C varies; no reading), "no variation in the default" (nothing to explain), else "mixed".
"""
from __future__ import annotations

import collections

from .stress import SKIP, fingerprint

MIN_READ = 3      # a choice, not derived: fewer read prompts than this gives no verdict (one prompt can look like a race by chance)


def _by_prompt(rows):
    out = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: r.get("call", 0))[SKIP:]:
        k = fingerprint(r)
        if k is not None:
            out[r["id"]].append(k)
    return out


def race_test(default_rows: list[dict], fixed_rows: list[dict]) -> dict:
    d, c = _by_prompt(default_rows), _by_prompt(fixed_rows)
    fixed_rec, bad_fix = {}, []
    for pid, ks in c.items():
        if len(set(ks)) > 1:
            bad_fix.append(pid)
        fixed_rec[pid] = collections.Counter(ks).most_common(1)[0][0]
    per, undetermined = {}, []
    for pid, ks in d.items():
        cnt = collections.Counter(ks)
        if len(cnt) < 2:
            continue
        mode, mode_n = cnt.most_common(1)[0]
        if mode_n < 2:                      # every call differs: there is no most common record to compare with the fixed one
            undetermined.append(pid)
            continue
        changed = {k: n for k, n in cnt.items() if k != mode}
        per[pid] = {"calls": len(ks), "changed_calls": sum(changed.values()), "variants": len(changed),
                    "recurring_variants": sum(n >= 2 for n in changed.values()), "mode_calls": mode_n,
                    "mode_equals_fixed": mode == fixed_rec.get(pid)}
    if bad_fix:
        verdict = "fixed configuration not repeatable"
    elif not per and undetermined:
        verdict = "no reading: the default never repeats a record (use shorter prompts or fewer answer tokens)"
    elif not per:
        verdict = "no variation in the default"
    elif len(per) < MIN_READ:
        verdict = f"no reading: only {len(per)} prompt(s) have a repeated record in the default (need {MIN_READ}); add calls"
    elif all(p["recurring_variants"] == 0 and p["mode_equals_fixed"] for p in per.values()):
        verdict = "corruption race"
    elif any(p["recurring_variants"] > 0 for p in per.values()):
        verdict = "choice between code paths"
    else:
        verdict = "mixed"
    return {"verdict": verdict, "prompts_varying": len(per) + len(undetermined), "prompts_read": len(per), "prompts_undetermined": sorted(undetermined),
            "fixed_not_repeatable": sorted(bad_fix), "per_prompt": per}

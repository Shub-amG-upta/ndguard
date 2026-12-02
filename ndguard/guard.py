"""ndguard Guard (phase P2): canary client + policy + switch + startup verifier in one object. Standard library only.

    g = Guard(url, canary_request, switch, startup_log=lambda: open(log_path).read())
    event = g.before_block()      # call before every block of core.BLOCK calls; returns the event dict

before_block(): the canary pair -> core.Policy; on "switch": refuse if the build has no fix, restart with core.FIX_ENV, wait until healthy,
send WARMUP canary calls (sent, not used: the first calls after a start differ for reasons that are not the race), check the startup log shows
the fix on, then the pair(s) again. canary_request may be one request or a list: the block differs if ANY canary pair differs (M9-S183 compares one canary with three).
Event keys: block, canary_equal, switched, canary_after_equal (as the M9-S162 events file) plus canaries, canaries_differing, canaries_differing_after.

Phase P8 (runtimes without a source fix, ndguard.runtimes): `triggers` = [(trigger, remedy), ...] are checked before the canary in every
block; a trigger that fires has its remedy applied at once (event key "triggers"). `remedy` replaces the llama.cpp restart on a canary
"switch" (e.g. StopOtherNpuClients for LiteRT, SerializeCalls for Genie): no startup-log check, no restart. Both default to off, which keeps
the llama.cpp behaviour exactly as registered.
"""
from __future__ import annotations

from typing import Callable, Optional

from . import core, verify
from .client import chat_call, wait_healthy

WARMUP = 2            # registered (M9-S162): two warm-up calls of the canary prompt after every server start


class NoFixInBuild(RuntimeError):
    """The canary pair differs, but this server build has no fix to switch on."""


class SwitchFailed(RuntimeError):
    """The restart did not give a healthy server with the fix on."""


class Guard:
    def __init__(self, url: str, canary_request: dict, switch, startup_log: Optional[Callable[[], str]] = None,
                 policy: Optional[core.Policy] = None, call_fn: Callable = chat_call, health_fn: Callable = wait_healthy,
                 date_string: Optional[str] = None, healthy_timeout_s: float = 300.0, triggers=(), remedy=None):
        self.url, self.switch, self.startup_log = url, switch, startup_log
        self.reqs = list(canary_request) if isinstance(canary_request, (list, tuple)) else [canary_request]   # one canary or several
        self.req = self.reqs[0]
        self.policy = policy or core.Policy()
        self._call, self._health, self.date_string, self.healthy_timeout_s = call_fn, health_fn, date_string, healthy_timeout_s
        self.triggers, self.remedy, self.trigger_actions = list(triggers), remedy, 0

    def _one(self, req: Optional[dict] = None) -> dict:
        req = req or self.req
        return self._call(self.url, req, date_string=self.date_string) if self.date_string else self._call(self.url, req)

    def pair(self, req: Optional[dict] = None) -> tuple[dict, dict]:
        return self._one(req), self._one(req)

    def pairs(self) -> list[tuple[dict, dict]]:
        """One canary pair per canary prompt, in order."""
        return [self.pair(r) for r in self.reqs]

    @staticmethod
    def _representative(pairs: list[tuple[dict, dict]]) -> tuple[dict, dict]:
        """The first pair that differs, else the first pair: the policy sees one pair per block (any canary differing = the block differs)."""
        for a, b in pairs:
            if core.canary_verdict(a, b) == "differ":
                return a, b
        return pairs[0]

    def _fire_triggers(self) -> list[dict]:
        out = []
        for trig, rem in self.triggers:
            why = trig.fired()
            if why:
                out.append({"trigger": trig.name, "why": why, "remedy": rem.name, **rem.apply()})
                self.trigger_actions += 1
        return out

    def before_block(self) -> dict:
        fired = self._fire_triggers()
        pairs = self.pairs()
        act = self.policy.check(*self._representative(pairs))
        ev = {"block": self.policy.log[-1]["block"], "canary_equal": act == "go", "switched": False, "canary_after_equal": None,
              "canaries": len(pairs), "canaries_differing": sum(core.canary_verdict(a, b) == "differ" for a, b in pairs)}
        if self.triggers:
            ev["triggers"] = fired
        if act != "switch":
            return ev
        if self.remedy is not None:
            ev["remedy"] = {"name": self.remedy.name, **self.remedy.apply()}
            after = self.pairs()
            ev["switched"] = True
            ev["canary_after_equal"] = self.policy.after_switch(*self._representative(after))
            ev["canaries_differing_after"] = sum(core.canary_verdict(a, b) == "differ" for a, b in after)
            return ev
        if self.startup_log is not None and not verify.check_startup(self.startup_log())["build_has_fix"]:
            raise NoFixInBuild("canary pair differs, and the server's startup log has no 'nd hmxcap' line: this build cannot switch the fix on")
        self.switch.restart(core.FIX_ENV)
        if not self._health(self.url, self.healthy_timeout_s):
            raise SwitchFailed("server not healthy after the restart")
        for _ in range(WARMUP):
            self._one(self.reqs[0])
        if self.startup_log is not None:
            v = verify.check_startup(self.startup_log(), want_fix=True)
            if not v["ok"]:
                raise SwitchFailed("; ".join(v["reasons"]))
        after = self.pairs()
        ev["switched"] = True
        ev["canary_after_equal"] = self.policy.after_switch(*self._representative(after))
        ev["canaries_differing_after"] = sum(core.canary_verdict(a, b) == "differ" for a, b in after)
        return ev

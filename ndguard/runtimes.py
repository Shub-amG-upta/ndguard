"""ndguard runtimes (phase P8): cause-aware triggers and remedies for runtimes without a source-level fix (Genie, LiteRT).

Why (M9-S227r, 8 Gen 3, LiteRT, two processes): the canary policy switched only at check 2 / 8 (one canary) and 4 / 3 (three canaries).
LiteRT changes are sparse: 62 of 800 unguarded calls (7.7 %; canary prompt 8: 4 / 40) differed from the one-process reference, so a
check of 2 to 6 calls often sees no change. Predicted from the unguarded arms alone: first switch at check 5.3 (one canary), 2.1 (three);
observed mean 5.0 and 3.5. Every canary call that changed also made its pair differ, so pair comparison hid nothing; the canary is late
because there is little to see. On these runtimes the trigger itself is known and visible, so the guard can watch for it:

  trigger            seen on                                        remedy (what the registered runs did)
  npu_sharing        LiteRT 2 processes; Genie overlapping calls    LiteRT: StopOtherNpuClients (M9-S119 A1, one process: 0 / 598)
                                                                    Genie:  SerializeCalls (M9-G1b / S219: sequential 0 / 144)
  heat               Genie: 88 of 89 hot changes started > 85 C     CoolDown (NOT validated as a remedy: no registered run yet)

Triggers are checked before every block, before the canary; the canary policy (core.Policy) stays as the net for causes nobody listed.
Limits: npu_clients() sees only processes of the adb shell's own uid (other apps' /proc/<pid>/fd is not readable without root), so on a
phone it sees the processes an app or harness started itself, not other apps. Standard library only; every device call is injectable.
"""
from __future__ import annotations

import fcntl
import os
import subprocess
import tempfile
import threading
import time
from typing import Callable, Optional

NPU_NODE = "/dev/fastrpc-cdsp"   # Hexagon NPU (cDSP) FastRPC device node; held open by every process with an NPU session (seen on the SM8750)
HEAT_C = 85.0                    # cited: Genie on the 8 Elite changed 89 of ~2,100 stress calls, 88 of them started above 85 C (paper §4)
RESUME_C = 60.0                  # the cool-start gate of the Genie overlap runs (M9-S212r / S219: every start <= 60 C); range 42-80 C
                                 # (42 = our cool start, 80 = M9-G1b's hold); affects how long CoolDown waits, not what it detects


# ---------------------------------------------------------------- what is on the NPU
def npu_clients(serial: str, node: str = NPU_NODE, run: Callable = subprocess.run) -> list[dict]:
    """Processes (of the adb shell's uid) that hold the NPU node open: [{"pid", "cmd"}]."""
    # One `find` over every fd link (about 0.07 s on the SM8750). The first version ran `ls` once per process (about 4 s per scan,
    # longer than a 4.4 s Genie call) and saw no Genie process in M9-S227c's probe (S, 3 Dec 2026). Output format unchanged.
    script = (f'for p in $(find /proc/[0-9]*/fd -lname {node} 2>/dev/null | cut -d/ -f3 | sort -u); do '
              f'echo "$p $(tr "\\0" " " < /proc/$p/cmdline | cut -c1-200)"; done')
    p = run(["adb", "-s", serial, "shell", script], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    out = []
    for ln in (p.stdout or "").splitlines():
        pid, _, cmd = ln.strip().partition(" ")
        if pid.isdigit():
            out.append({"pid": int(pid), "cmd": cmd.strip()})
    return out


# ---------------------------------------------------------------- triggers: fired() -> reason or None
class NpuSharing:
    name = "npu_sharing"

    def __init__(self, clients_fn: Callable[[], list], max_clients: int = 1):
        self.clients_fn, self.max_clients = clients_fn, max_clients

    def fired(self) -> Optional[str]:
        cs = self.clients_fn()
        if len(cs) > self.max_clients:
            return f"{len(cs)} processes hold the NPU (pids {', '.join(str(c['pid']) for c in cs)})"
        return None


class WatchedSharing:
    """NpuSharing for runtimes that start one process per call (Genie's genie-t2t-run): a single look before a block can fall between
    two calls, so a background thread polls every poll_s and fired() reports the largest count seen since the previous fired()."""
    name = "npu_sharing"

    def __init__(self, clients_fn: Callable[[], list], max_clients: int = 1, poll_s: float = 2.0):
        self.clients_fn, self.max_clients, self.poll_s = clients_fn, max_clients, poll_s
        self._peak, self._pids, self._m, self._stop = 0, set(), threading.Lock(), threading.Event()
        self._t = None

    def sample(self) -> None:
        cs = self.clients_fn()
        with self._m:
            if len(cs) > self._peak:
                self._peak, self._pids = len(cs), {c["pid"] for c in cs}

    def start(self) -> "WatchedSharing":
        def loop():
            while not self._stop.is_set():
                self.sample()
                self._stop.wait(self.poll_s)
        self._t = threading.Thread(target=loop, daemon=True)
        self._t.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def fired(self) -> Optional[str]:
        self.sample()
        with self._m:
            peak, pids, self._peak, self._pids = self._peak, self._pids, 0, set()
        if peak > self.max_clients:
            return f"up to {peak} processes held the NPU since the last check (pids {', '.join(map(str, sorted(pids)))})"
        return None


class Heat:
    name = "heat"

    def __init__(self, temp_fn: Callable[[], Optional[float]], limit_c: float = HEAT_C):
        self.temp_fn, self.limit_c = temp_fn, limit_c

    def fired(self) -> Optional[str]:
        c = self.temp_fn()
        return f"chip at {c} C >= {self.limit_c} C" if c is not None and c >= self.limit_c else None


# ---------------------------------------------------------------- remedies: apply() -> dict (logged in the event)
class StopOtherNpuClients:
    """LiteRT's remedy: end every NPU client except the guarded one (keep(client) -> True)."""
    name = "stop_other_npu_clients"

    def __init__(self, serial: str, clients_fn: Callable[[], list], keep: Callable[[dict], bool], run: Callable = subprocess.run):
        self.serial, self.clients_fn, self.keep, self._run = serial, clients_fn, keep, run

    def apply(self) -> dict:
        stopped = [c["pid"] for c in self.clients_fn() if not self.keep(c)]
        for pid in stopped:
            self._run(["adb", "-s", self.serial, "shell", f"kill {pid}"], capture_output=True, stdin=subprocess.DEVNULL, timeout=30)
        return {"stopped": stopped}


class HostLock:
    """A lock shared by every process on this host that opens the same path (fcntl.flock), and by threads of this process."""

    def __init__(self, path: Optional[str] = None):
        self.path = path or os.path.join(tempfile.gettempdir(), "ndguard_npu.lock")
        self._t = threading.Lock()

    def __enter__(self):
        self._t.acquire()
        self._f = open(self.path, "a")
        fcntl.flock(self._f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self._f, fcntl.LOCK_UN)
        self._f.close()
        self._t.release()


class SerializeCalls:
    """Genie's remedy: once applied, every guarded call runs under one lock, so calls of guarded clients never overlap."""
    name = "serialize_calls"

    def __init__(self, lock=None):
        self.lock, self.on = lock or HostLock(), False

    def apply(self) -> dict:
        self.on = True
        return {"serialized": True}

    def run(self, fn: Callable):
        if not self.on:
            return fn()
        with self.lock:
            return fn()


class CoolDown:
    """Heat: wait until the chip is at or below resume_c. NOT validated as a remedy (no registered run); logged as such."""
    name = "cool_down"

    def __init__(self, temp_fn: Callable[[], Optional[float]], resume_c: float = RESUME_C, poll_s: float = 15.0,
                 max_wait_s: float = 1800.0, sleep: Callable = time.sleep):
        self.temp_fn, self.resume_c, self.poll_s, self.max_wait_s, self._sleep = temp_fn, resume_c, poll_s, max_wait_s, sleep

    def apply(self) -> dict:
        waited, c = 0.0, self.temp_fn()
        while (c is None or c > self.resume_c) and waited < self.max_wait_s:
            self._sleep(self.poll_s)
            waited += self.poll_s
            c = self.temp_fn()
        return {"waited_s": waited, "cpu_c": c, "cooled": c is not None and c <= self.resume_c, "validated": False}


# ---------------------------------------------------------------- calls whose record is the reply text (no log-probabilities)
def text_call(reply: Optional[str], ok: bool = True) -> dict:
    """A call dict core.record() can read, for runtimes that return only text (Genie, LiteRT's C / Java API)."""
    return {"status": "ok" if ok and reply is not None else "error", "reply": reply,
            "tokens": [{"text": reply}] if ok and reply is not None else []}


def genie_reply(stdout: str) -> Optional[str]:
    """genie-t2t-run prints the answer between "[BEGIN]:" and "[END]"."""
    b = stdout.find("[BEGIN]:")
    e = stdout.find("[END]", b + 1) if b >= 0 else -1
    return stdout[b + len("[BEGIN]:"):e].strip() if b >= 0 and e >= 0 else None


class GenieCall:
    """call_fn for Guard / GuardedClient: one genie-t2t-run process per call over adb (the prompt is pushed as a file, never a shell argument).
    req = {"prompt": <full prompt text, chat template applied>}; the url argument is ignored."""

    def __init__(self, serial: str, bundle: str, config: str, lib_path: str, prompt_file: str = "_ndguard_prompt.txt",
                 run: Callable = subprocess.run, timeout_s: float = 180.0):
        self.serial, self.bundle, self.config, self.lib, self.pf, self._run, self.timeout_s = serial, bundle, config, lib_path, prompt_file, run, timeout_s

    def __call__(self, url, req: dict, **kw) -> dict:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(req["prompt"])
            local = f.name
        try:
            self._run(["adb", "-s", self.serial, "push", local, f"{self.bundle}/{self.pf}"], capture_output=True, timeout=60, check=True)
        except Exception as e:
            return {"status": "error", "error": f"push: {e}"[:300], "reply": None, "tokens": []}
        finally:
            os.unlink(local)
        cmd = (f"cd {self.bundle} && LD_LIBRARY_PATH={self.lib} ADSP_LIBRARY_PATH={self.lib} ./genie-t2t-run -c {self.config} "
               f"--prompt_file {self.pf}")
        t0 = time.perf_counter()
        try:
            p = self._run(["adb", "-s", self.serial, "shell", cmd], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                          timeout=self.timeout_s)
        except Exception as e:
            return {"status": "error", "error": str(e)[:300], "reply": None, "tokens": []}
        out = text_call(genie_reply(p.stdout or ""), ok=p.returncode == 0)
        out["latency_ms"] = (time.perf_counter() - t0) * 1000
        return out

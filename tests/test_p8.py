"""ndguard P8: cause-aware triggers and remedies for Genie / LiteRT, tested against fake devices (no board, no adb)."""
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ndguard import core, guard, runtimes, wrapper  # noqa: E402


# ---------------------------------------------------------------- a fake NPU device: processes holding the NPU, a runtime that varies when shared
class FakeDevice:
    """Calls return text; while more than one process holds the NPU, every call's text carries a counter (so a pair differs)."""

    def __init__(self, pids=(100,), temp=50.0):
        self.pids, self.temp, self.n, self.killed = list(pids), temp, 0, []
        self.inflight, self.max_inflight = 0, 0
        self._m = threading.Lock()

    def run(self, argv, **kw):                       # stands in for subprocess.run of `adb -s S shell <cmd>`
        cmd = argv[-1]
        if cmd.startswith("kill "):
            pid = int(cmd.split()[1])
            self.killed.append(pid)
            self.pids.remove(pid)
            return subprocess.CompletedProcess(argv, 0, "", "")
        lines = "".join(f"{p} /system/bin/app_process NdLiteRtNpu\n" for p in self.pids)
        return subprocess.CompletedProcess(argv, 0, "junk line\n" + lines, "")

    def call(self, url, req, **kw):
        with self._m:
            self.n += 1
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            shared = len(self.pids) > 1
            n = self.n
        time.sleep(0.02)
        with self._m:
            self.inflight -= 1
        return runtimes.text_call(f"answer {n}" if shared else "answer")


REQ = {"prompt": "p"}
NOSWITCH = type("NoSwitch", (), {"restart": lambda self, env: (_ for _ in ()).throw(AssertionError("no restart on these runtimes"))})()


def clients(dev):
    return lambda: runtimes.npu_clients("S", run=dev.run)


def test_npu_clients_parses_pids_and_skips_junk():
    dev = FakeDevice(pids=(100, 205))
    assert [c["pid"] for c in runtimes.npu_clients("S", run=dev.run)] == [100, 205]


def test_sharing_fires_with_two_clients_not_one():
    assert runtimes.NpuSharing(clients(FakeDevice(pids=(100,)))).fired() is None
    assert "2 processes" in runtimes.NpuSharing(clients(FakeDevice(pids=(100, 205)))).fired()


def test_heat_fires_at_the_cited_limit_and_not_below_or_unreadable():
    assert runtimes.Heat(lambda: 85.0).fired() is not None
    assert runtimes.Heat(lambda: 84.9).fired() is None
    assert runtimes.Heat(lambda: None).fired() is None


def test_litert_trigger_stops_the_other_process_before_any_canary_differs():
    dev = FakeDevice(pids=(100, 205))
    stop = runtimes.StopOtherNpuClients("S", clients(dev), keep=lambda c: c["pid"] == 100, run=dev.run)
    g = guard.Guard("u", REQ, NOSWITCH, call_fn=dev.call, triggers=[(runtimes.NpuSharing(clients(dev)), stop)])
    ev = g.before_block()
    assert dev.killed == [205] and dev.pids == [100]                      # the guarded process is kept, the other one ended
    assert ev["canary_equal"] and not ev["switched"]                      # the canary then sees a lone process: no switch needed
    assert ev["triggers"][0]["trigger"] == "npu_sharing" and ev["triggers"][0]["stopped"] == [205]
    assert g.trigger_actions == 1 and g.policy.switches == 0


def test_without_triggers_the_canary_is_late_on_the_same_device():
    """Same device, no trigger: the remedy comes only from the canary, i.e. after a differing pair (the S227r behaviour)."""
    dev = FakeDevice(pids=(100, 205))
    stop = runtimes.StopOtherNpuClients("S", clients(dev), keep=lambda c: c["pid"] == 100, run=dev.run)
    g = guard.Guard("u", REQ, NOSWITCH, call_fn=dev.call, remedy=stop)
    ev = g.before_block()
    assert not ev["canary_equal"] and ev["switched"] and ev["remedy"]["stopped"] == [205]
    assert ev["canary_after_equal"] and g.policy.capped and "triggers" not in ev


def test_canary_remedy_replaces_the_restart_and_needs_no_startup_log(tmp_path):
    dev = FakeDevice(pids=(100, 205))
    ser = runtimes.SerializeCalls(runtimes.HostLock(str(tmp_path / "t.lock")))
    called = []
    g = guard.Guard("u", REQ, NOSWITCH, call_fn=dev.call, remedy=ser, startup_log=lambda: called.append(1) or "")
    ev = g.before_block()
    assert ev["switched"] and ser.on and called == []                     # no restart (NOSWITCH would raise), no startup-log read


def test_serialize_calls_removes_overlap_between_two_guarded_clients(tmp_path):
    dev = FakeDevice(pids=(100,))
    ser = runtimes.SerializeCalls(runtimes.HostLock(str(tmp_path / "npu.lock")))
    cs = [wrapper.GuardedClient("u", guard.Guard("u", REQ, NOSWITCH, call_fn=dev.call), call_fn=dev.call, serializer=ser, block=10**9)
          for _ in range(2)]

    def burst():
        ts = [threading.Thread(target=lambda c=c: [c.chat(REQ) for _ in range(5)]) for c in cs]
        [t.start() for t in ts]
        [t.join() for t in ts]

    cs[0].calls = cs[1].calls = 1                                          # past the first block check: only agent calls below
    burst()
    assert dev.max_inflight == 2                                           # before the remedy the two clients overlap
    ser.apply()
    dev.max_inflight = 0
    burst()
    assert dev.max_inflight == 1                                           # after it, never two calls at once


def test_cool_down_waits_until_resume_and_reports_when_it_cannot():
    seq = iter([90.0, 80.0, 59.0])
    r = runtimes.CoolDown(lambda: next(seq), resume_c=60.0, poll_s=1, sleep=lambda s: None).apply()
    assert r["cooled"] and r["waited_s"] == 2 and r["validated"] is False
    r = runtimes.CoolDown(lambda: 90.0, resume_c=60.0, poll_s=1, max_wait_s=3, sleep=lambda s: None).apply()
    assert not r["cooled"] and r["waited_s"] == 3


def test_heat_trigger_with_cool_down_runs_the_canary_cool():
    temps = iter([95.0, 95.0, 70.0, 55.0] + [55.0] * 10)
    t = lambda: next(temps)  # noqa: E731
    dev = FakeDevice(pids=(100,))
    g = guard.Guard("u", REQ, NOSWITCH, call_fn=dev.call,
                    triggers=[(runtimes.Heat(t), runtimes.CoolDown(t, resume_c=60.0, poll_s=1, sleep=lambda s: None))])
    ev = g.before_block()
    assert ev["triggers"][0]["trigger"] == "heat" and ev["triggers"][0]["cooled"] and ev["triggers"][0]["cpu_c"] == 55.0


def test_genie_call_reads_the_reply_between_markers_and_flags_failures():
    out = {"rc": 0, "stdout": "load...\n[BEGIN]: pump trip [END]\nstats"}

    def run(argv, **kw):
        return subprocess.CompletedProcess(argv, out["rc"] if argv[3] != "push" else 0, out["stdout"], "")
    gc = runtimes.GenieCall("S", "/b", "cfg.json", "/b/lib", run=run)
    a = gc("u", {"prompt": "x"})
    assert a["status"] == "ok" and core.record(a) is not None and a["reply"] == "pump trip"
    out["rc"] = 1
    assert gc("u", {"prompt": "x"})["status"] == "error"
    out.update(rc=0, stdout="no markers")
    assert core.record(gc("u", {"prompt": "x"})) is None


def test_llama_cpp_events_keep_the_registered_keys_when_no_trigger_is_set():
    dev = FakeDevice(pids=(100,))
    ev = guard.Guard("u", REQ, NOSWITCH, call_fn=dev.call).before_block()
    assert set(ev) == {"block", "canary_equal", "switched", "canary_after_equal", "canaries", "canaries_differing"}


def test_watched_sharing_catches_a_second_process_that_is_gone_at_check_time():
    dev = FakeDevice(pids=(100,))
    w = runtimes.WatchedSharing(clients(dev))
    dev.pids.append(301); w.sample(); dev.pids.remove(301)        # a per-call process came and went between two checks
    assert runtimes.NpuSharing(clients(dev)).fired() is None         # a single look at check time misses it
    assert "up to 2" in w.fired()                                    # the watcher does not
    assert w.fired() is None                                         # and the window resets after each check


def test_watched_sharing_thread_polls_in_the_background():
    dev = FakeDevice(pids=(100, 205))
    w = runtimes.WatchedSharing(clients(dev), poll_s=0.01).start()
    time.sleep(0.05); dev.pids.remove(205); w.stop()
    assert "up to 2" in w.fired()

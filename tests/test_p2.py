"""ndguard P2: client body, startup verifier (stored lane logs), switch adapters, and the Guard against a fake llama-server."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ndguard import client, core, guard, switch, verify  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
REQ = {"prompt": "hello", "max_tokens": 5, "grammar": "root ::= x"}


# ---------------------------------------------------------------- a fake llama-server
class Fake:
    def __init__(self, varies=True, vary_if=None):
        self.varies, self.vary_if, self.capped, self.n, self.healthy = varies, vary_if, False, 0, True
        owner = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_GET(self):
                self.send_response(200 if owner.healthy else 503); self.end_headers(); self.wfile.write(b'{"status":"ok"}')

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                owner.n += 1
                hit = owner.vary_if is None or owner.vary_if.encode() in raw                       # vary_if: only prompts containing this text vary
                lp = -0.5 - (0.001 * owner.n if (owner.varies and hit and not owner.capped) else 0.0)     # varies on every call until capped
                out = {"choices": [{"message": {"content": "r"}, "logprobs": {"content": [
                    {"id": 7, "token": "a", "logprob": lp, "top_logprobs": [{"id": 7, "logprob": lp}]}]}}]}
                b = json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown(); self.srv.server_close()


class FakeSwitch(switch.Switch):
    def __init__(self, fake):
        self.fake, self.restarts = fake, []

    def restart(self, env):
        self.restarts.append(dict(env)); self.fake.capped = env.get("ND_HMX_NHVX") == "1"; self.fake.n = 0

    def stop(self): pass


LOG_FIX = "ggml-hex: HTP0 hwinfo: threads 4, hvx 4\nnd hmxcap: HMX matmuls use 1 HVX threads (session 4, ND_HMX_NHVX=1, ND_HMX_MATCH=(all))\nload_tensors: offloaded 29/29 layers to GPU\nload_tensors:         HTP0 model buffer size =  1911.90 MiB\n"
LOG_DEF = LOG_FIX.replace("use 1 HVX", "use 4 HVX").replace("NHVX=1", "NHVX=0")
LOG_NOFIX = "load_tensors: offloaded 29/29 layers to GPU\nload_tensors:         HTP0 model buffer size =  1911.90 MiB\n"


@pytest.fixture
def fake():
    f = Fake(); yield f; f.close()


def mk(fake, log=None, **kw):
    sw = FakeSwitch(fake)
    state = {"log": log or LOG_DEF}

    def log_fn():
        return LOG_FIX if fake.capped else state["log"]
    g = guard.Guard(fake.url, REQ, sw, startup_log=log_fn, health_fn=lambda u, t: fake.healthy, **kw)
    return g, sw


# ---------------------------------------------------------------- client
def test_body_matches_the_research_harness():
    b = client.body(REQ, "26 Jul 2024")
    assert b["temperature"] == 0.0 and b["seed"] == 0 and b["cache_prompt"] is False and b["stream"] is False
    assert b["logprobs"] is True and b["top_logprobs"] == 20 and b["grammar"] == "root ::= x"
    assert b["chat_template_kwargs"] == {"date_string": "26 Jul 2024"} and b["messages"][0]["content"] == "hello"
    assert "chat_template_kwargs" not in client.body(REQ)


def test_chat_call_reads_tokens_and_reports_errors(fake):
    c = client.chat_call(fake.url, REQ)
    assert c["status"] == "ok" and c["tokens"][0]["id"] == 7 and list(c["tokens"][0]["top"]) == ["7"]
    assert client.chat_call("http://127.0.0.1:9", REQ, timeout_s=1)["status"] == "error"


# ---------------------------------------------------------------- verifier
def test_verifier_on_synthetic_logs():
    assert verify.check_startup(LOG_FIX, want_fix=True)["ok"]
    assert verify.check_startup(LOG_DEF, want_fix=False)["ok"]
    r = verify.check_startup(LOG_DEF, want_fix=True); assert not r["ok"] and "fix is not on" in r["reasons"][0]
    r = verify.check_startup(LOG_NOFIX, want_fix=True); assert not r["ok"] and "no fix" in r["reasons"][0] and not r["build_has_fix"]
    assert not verify.check_startup(LOG_FIX.replace("29/29", "28/29"))["ok"]
    assert not verify.check_startup(LOG_FIX.replace("1911.90", "0.00"))["ok"]


def test_verifier_on_stored_lane_logs():
    d = ROOT / "results" / "nd" / "m9_s162_sm8650"
    if not (d / "AC_a.seg0.lane.log").exists():
        pytest.skip("run data not present")
    cap, dflt = (d / "AC_a.seg0.lane.log").read_text(errors="replace"), (d / "AD_a.seg0.lane.log").read_text(errors="replace")
    assert verify.check_startup(cap, want_fix=True)["ok"] and not verify.check_startup(cap, want_fix=False)["ok"]
    assert verify.check_startup(dflt, want_fix=False)["ok"] and not verify.check_startup(dflt, want_fix=True)["ok"]


# ---------------------------------------------------------------- switch adapters
def test_adb_switch_builds_the_command():
    calls = []
    s = switch.AdbSwitch("SER", "llama-server -m x", "pkill llama-server", run=lambda c, check: calls.append(c))
    s.restart({"ND_HMX_NHVX": "1"})
    assert calls == [["adb", "-s", "SER", "shell", "pkill llama-server"], ["adb", "-s", "SER", "shell", "ND_HMX_NHVX=1 llama-server -m x"]]


def test_process_switch_passes_env_and_stops_the_old_one():
    seen = []

    class P:
        def __init__(self, cmd, cwd, env): seen.append((cmd, env.get("ND_HMX_NHVX"))); self.dead = False
        def terminate(self): self.dead = True
        def wait(self, timeout): pass
    s = switch.ProcessSwitch(["srv"], popen=lambda cmd, cwd, env: P(cmd, cwd, env))
    s.restart({"ND_HMX_NHVX": "1"}); first = s.proc; s.restart({"ND_HMX_NHVX": "1"})
    assert first.dead and seen == [(["srv"], "1"), (["srv"], "1")]


# ---------------------------------------------------------------- guard
def test_varying_server_is_switched_at_the_first_check_and_then_repeats(fake):
    g, sw = mk(fake)
    ev = g.before_block()
    assert ev["switched"] and ev["canary_after_equal"] is True and sw.restarts == [{"ND_HMX_NHVX": "1"}]
    assert g.policy.capped and g.before_block()["switched"] is False and len(sw.restarts) == 1


def test_warmup_calls_are_sent_after_the_restart(fake):
    g, sw = mk(fake)
    g.before_block()
    assert fake.n == 4                         # counter restarts at the switch: the registered 2 warm-up calls + the canary pair
    assert guard.WARMUP == 2


def test_server_that_repeats_is_never_switched():
    f = Fake(varies=False)
    try:
        g, sw = mk(f)
        assert [g.before_block()["switched"] for _ in range(3)] == [False] * 3 and sw.restarts == []
    finally:
        f.close()


def test_build_without_the_fix_refuses_to_switch(fake):
    g, sw = mk(fake, log=LOG_NOFIX)
    with pytest.raises(guard.NoFixInBuild):
        g.before_block()
    assert sw.restarts == []


def test_unhealthy_restart_is_reported(fake):
    g, sw = mk(fake)
    g._health = lambda u, t: False
    with pytest.raises(guard.SwitchFailed):
        g.before_block()


def test_failed_canary_counts_as_differ_and_switches(fake):
    g, sw = mk(fake)
    g._call = lambda url, req, **k: {"status": "error", "tokens": []} if not fake.capped else client.chat_call(url, req)
    assert g.before_block()["switched"] is True


def test_restart_that_does_not_turn_the_fix_on_is_reported(fake):
    sw = FakeSwitch(fake)
    g = guard.Guard(fake.url, REQ, sw, startup_log=lambda: LOG_DEF,
                    health_fn=lambda u, t: True)
    # the first read (build has a fix line) passes; after the restart the log still shows the fix off
    with pytest.raises(guard.SwitchFailed):
        g.before_block()

"""ndguard P5: GuardedClient and the proxy against the fake llama-server of the P2 tests."""
import json
import py_compile
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from test_p2 import LOG_DEF, LOG_FIX, LOG_NOFIX, REQ, Fake, FakeSwitch  # noqa: E402
from ndguard import cli, core, guard as G, proxy, wrapper  # noqa: E402


@pytest.fixture
def fake():
    f = Fake(); yield f; f.close()


def mk(fake, log=None, **kw):
    sw = FakeSwitch(fake)
    g = G.Guard(fake.url, REQ, sw, startup_log=lambda: LOG_FIX if fake.capped else (log or LOG_DEF), health_fn=lambda u, t: True)
    return wrapper.GuardedClient(fake.url, g, **kw), sw


def test_first_call_is_guarded_and_the_next_block_is_checked_again(fake):
    c, sw = mk(fake)
    replies = [c.chat(REQ) for _ in range(25)]
    assert [e["call"] for e in c.events] == [0, 20] and c.events[0]["switched"] and not c.events[1]["switched"]
    assert len(sw.restarts) == 1 and replies[0]["ndguard"]["capped"] and replies[-1]["ndguard"] == {"capped": True, "switches": 1, "unguarded": False}
    tok = {json.dumps(r["tokens"], sort_keys=True) for r in replies[5:]}
    assert len(tok) == 1                                   # repeats after the switch


def test_server_that_repeats_is_never_restarted():
    f = Fake(varies=False)
    try:
        c, sw = mk(f)
        for _ in range(45):
            c.chat(REQ)
        assert sw.restarts == [] and len(c.events) == 3 and not any(e["switched"] for e in c.events)
    finally:
        f.close()


def test_block_size_is_a_parameter(fake):
    c, sw = mk(fake, block=5)
    for _ in range(11):
        c.chat(REQ)
    assert [e["call"] for e in c.events] == [0, 5, 10]


def test_build_without_fix_keeps_the_agent_running_but_says_unguarded(fake):
    c, sw = mk(fake, log=LOG_NOFIX)
    r = c.chat(REQ)
    assert r["status"] == "ok" and r["ndguard"]["unguarded"] is True and "NoFixInBuild" in c.errors[0]["error"] and sw.restarts == []
    assert c.status()["unguarded"] is True


def test_strict_mode_raises(fake):
    c, sw = mk(fake, log=LOG_NOFIX, strict=True)
    with pytest.raises(G.NoFixInBuild):
        c.chat(REQ)


def test_concurrent_agents_never_overlap_a_restart(fake):
    c, sw = mk(fake, block=5)
    errs = []

    def work():
        try:
            for _ in range(4):
                c.chat(REQ)
        except Exception as e:      # pragma: no cover
            errs.append(e)
    ts = [threading.Thread(target=work) for _ in range(6)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and c.calls == 24 and [e["call"] for e in c.events] == [0, 5, 10, 15, 20] and len(sw.restarts) == 1


# ---------------------------------------------------------------- proxy
def post(url, body):
    r = urllib.request.Request(url + proxy.CHAT, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(r, timeout=20) as f:
        return json.loads(f.read())


def test_proxy_forwards_counts_and_switches(fake):
    c, sw = mk(fake)
    srv = proxy.make_server(fake.url, c); proxy.serve_in_thread(srv)
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        out = [post(base, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5}) for _ in range(22)]
        assert out[0]["choices"][0]["message"]["content"] == "r" and len(sw.restarts) == 1
        assert len({json.dumps(o["choices"][0]["logprobs"], sort_keys=True) for o in out[3:]}) == 1     # repeats once capped
        st = json.loads(urllib.request.urlopen(base + "/ndguard/status", timeout=5).read())
        assert st["calls"] == 22 and st["capped"] and st["switches"] == 1 and [e["call"] for e in st["events"]] == [0, 20]
        with urllib.request.urlopen(base + "/health", timeout=5) as f:                                  # other paths pass through, uncounted
            assert b"ok" in f.read()
        assert json.loads(urllib.request.urlopen(base + "/ndguard/status", timeout=5).read())["calls"] == 22
    finally:
        srv.shutdown(); srv.server_close()


def test_proxy_reports_a_dead_upstream_as_502():
    f = Fake(); url = f.url; f.close()
    sw = FakeSwitch(f)
    g = G.Guard(url, REQ, sw, startup_log=None, health_fn=lambda u, t: True)
    c = wrapper.GuardedClient(url, g)
    srv = proxy.make_server(url, c); proxy.serve_in_thread(srv)
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            post(f"http://127.0.0.1:{srv.server_port}", {"messages": [], "max_tokens": 1})
        assert e.value.code == 502
    finally:
        srv.shutdown(); srv.server_close()


def test_proxy_strict_failure_is_a_503(fake):
    c, sw = mk(fake, log=LOG_NOFIX, strict=True)
    srv = proxy.make_server(fake.url, c); proxy.serve_in_thread(srv)
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            post(f"http://127.0.0.1:{srv.server_port}", {"messages": [], "max_tokens": 1})
        assert e.value.code == 503 and b"ndguard" in e.value.read()
    finally:
        srv.shutdown(); srv.server_close()


def test_cli_proxy_argument_checks(tmp_path):
    f = tmp_path / "c.json"; f.write_text(json.dumps(REQ))
    with pytest.raises(SystemExit):
        cli.main(["proxy", "--upstream", "http://x", "--canary", str(f), "--switch", "adb"])
    with pytest.raises(SystemExit):
        cli.main(["proxy", "--upstream", "http://x", "--canary", str(f), "--switch", "process"])


def test_examples_are_valid():
    py_compile.compile(str(HERE.parent / "examples" / "minimal.py"), doraise=True)
    c = json.load(open(HERE.parent / "examples" / "canary.json"))
    assert c["prompt"] and c["max_tokens"] > 0
    assert core.BLOCK == 20


def test_guard_recovers_when_the_next_block_check_succeeds(fake):
    sw = FakeSwitch(fake); state = {"log": LOG_NOFIX}
    g = G.Guard(fake.url, REQ, sw, startup_log=lambda: LOG_FIX if fake.capped else state["log"], health_fn=lambda u, t: True)
    c = wrapper.GuardedClient(fake.url, g, block=3)
    assert c.chat(REQ)["ndguard"]["unguarded"] is True                      # block 0: no fix in this build
    state["log"] = LOG_DEF                                                  # the operator installs a build with the fix
    for _ in range(2):
        c.chat(REQ)
    r = c.chat(REQ)                                                         # call 3: next block check switches
    assert r["ndguard"]["unguarded"] is False and r["ndguard"]["capped"] is True and len(sw.restarts) == 1


def test_only_chat_posts_are_counted(fake):
    c, sw = mk(fake)
    srv = proxy.make_server(fake.url, c); proxy.serve_in_thread(srv)
    try:
        base = f"http://127.0.0.1:{srv.server_port}"
        r = urllib.request.Request(base + "/tokenize", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(r, timeout=5).read()
        assert json.loads(urllib.request.urlopen(base + "/ndguard/status", timeout=5).read())["calls"] == 0 and sw.restarts == []
    finally:
        srv.shutdown(); srv.server_close()


# ---------------------------------------------------------------- several canaries (M9-S183)
def mk_multi(fake, reqs, log=None):
    sw = FakeSwitch(fake)
    g = G.Guard(fake.url, reqs, sw, startup_log=lambda: LOG_FIX if fake.capped else (log or LOG_DEF), health_fn=lambda u, t: True)
    return g, sw


def test_any_differing_canary_makes_the_block_differ():
    f = Fake(vary_if="TWO")
    try:
        reqs = [{"prompt": "ONE", "max_tokens": 5}, {"prompt": "TWO", "max_tokens": 5}, {"prompt": "THREE", "max_tokens": 5}]
        g, sw = mk_multi(f, reqs)
        ev = g.before_block()
        assert ev["canaries"] == 3 and ev["canaries_differing"] == 1 and ev["switched"] and ev["canaries_differing_after"] == 0
        assert len(sw.restarts) == 1
    finally:
        f.close()


def test_single_canary_that_does_not_vary_misses_what_three_would_catch():
    f = Fake(vary_if="TWO")
    try:
        g1, sw1 = mk_multi(f, {"prompt": "ONE", "max_tokens": 5})
        assert g1.before_block()["switched"] is False and sw1.restarts == []
        g3, sw3 = mk_multi(f, [{"prompt": "ONE", "max_tokens": 5}, {"prompt": "TWO", "max_tokens": 5}])
        assert g3.before_block()["switched"] is True
    finally:
        f.close()


def test_all_canaries_equal_means_go_and_a_dict_still_works():
    f = Fake(varies=False)
    try:
        g, sw = mk_multi(f, [REQ, REQ, REQ])
        ev = g.before_block()
        assert ev["canaries"] == 3 and ev["canaries_differing"] == 0 and not ev["switched"] and sw.restarts == []
        g2, _ = mk_multi(f, REQ)
        assert g2.before_block()["canaries"] == 1
    finally:
        f.close()


def test_canary_pairs_per_block_are_two_calls_per_prompt():
    f = Fake(varies=False)
    try:
        g, _ = mk_multi(f, [REQ, REQ, REQ])
        g.before_block()
        assert f.n == 6
    finally:
        f.close()

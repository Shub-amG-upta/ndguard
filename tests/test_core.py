"""ndguard core: outcomes of the canary check and the policy, and the replay of the two stored guard runs."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ndguard import core, replay  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]


def call(ids=(1, 2), lp=-0.5, status="ok"):
    return {"status": status, "tokens": [{"id": i, "logprob": lp, "top": {str(i): lp}} for i in ids]}


def test_equal_pair_goes_on():
    assert core.canary_verdict(call(), call()) == "equal"


def test_one_logprob_bit_differs():
    assert core.canary_verdict(call(lp=-0.5), call(lp=-0.5000000001)) == "differ"


def test_different_token_ids_differ():
    assert core.canary_verdict(call(ids=(1, 2)), call(ids=(1, 3))) == "differ"


def test_failed_call_counts_as_differ():
    assert core.canary_verdict(call(), call(status="error")) == "differ"
    assert core.canary_verdict({"status": "ok", "tokens": []}, {"status": "ok", "tokens": []}) == "differ"


def test_policy_switches_once_then_logs():
    p = core.Policy()
    assert p.check(call(), call()) == "go"
    assert p.check(call(ids=(1, 2)), call(ids=(1, 3))) == "switch"
    assert p.after_switch(call(), call()) is True and p.capped and p.switches == 1
    assert p.check(call(ids=(1, 2)), call(ids=(1, 3))) == "logged"       # differs while capped: logged, no second switch
    assert p.switches == 1 and p.false_alarms == 1


def test_capped_server_with_equal_pairs_never_switches():
    p = core.Policy(capped=True)
    assert [p.check(call(), call()) for _ in range(5)] == ["go"] * 5 and p.switches == 0 and p.false_alarms == 0


def test_block_constant_is_one_pass_of_20_prompts():
    assert core.BLOCK == 20 and core.FIX_ENV == {"ND_HMX_NHVX": "1"}


@pytest.mark.parametrize("run,first", [("m9_s162_sm8650", None), ("m9_s170_sm8750", None)])
def test_replay_reproduces_the_registered_switches(run, first):
    d = ROOT / "results" / "nd" / run
    if not (d / "AD_a.events.jsonl").exists():
        pytest.skip("run data not present")
    r = replay.replay(d)
    assert all(a["agree"] for a in r.values())                                   # policy = driver, block by block
    assert r["AC_a"]["switches"] == 0 and r["AC_b"]["switches"] == 0              # false alarms on a fixed server: none
    assert r["AD_a"]["switches"] == 1 and r["AD_b"]["switches"] == 1
    assert {r["AD_a"]["first_switch_check"], r["AD_b"]["first_switch_check"]} <= {2, 3}   # the paper: 2nd / 3rd

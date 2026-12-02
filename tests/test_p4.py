"""ndguard P4: stress analysis (parity with the research analyser on stored ST-1 runs), race-test, phone parsing, CLI."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ndguard import cli, phone, racetest, report, stress  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ST1 = ROOT / "results" / "nd" / "st1_sm8650"
S135 = ROOT / "results" / "nd" / "m9_s135_sm8650"


def rows(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def row(pid, lp, call, status="ok"):
    return {"id": pid, "call": call, "status": status, "reply": "r", "tokens": [{"id": 1, "logprob": lp, "top": {"1": lp}}], "session": "S"}


def arm(per_prompt):
    """per_prompt: {pid: [lp, ...]} -> rows; calls numbered so the first SKIP (2) calls belong to a throwaway prompt."""
    out = [row("warm", -9.0, 0), row("warm", -9.0, 1)]
    n = 2
    for pid, lps in per_prompt.items():
        for lp in lps:
            out.append(row(pid, lp, n)); n += 1
    return out


# ---------------------------------------------------------------- stress analysis
def test_parity_with_the_research_analyser_on_stored_st1_runs():
    if not (ST1 / "D.jsonl").exists():
        pytest.skip("run data not present")
    sys.path.insert(0, str(ROOT))
    from bench import nd_stress
    for name in ("C", "D"):
        mine = stress.analyse(rows(ST1 / f"{name}.jsonl"))
        theirs = nd_stress.analyse(rows(ST1 / f"{name}.jsonl"))
        assert mine == theirs, name
    assert stress.analyse(rows(ST1 / "D.jsonl"))["D"]["reading"] == "varies"
    assert stress.analyse(rows(ST1 / "C.jsonl"))["C"]["reading"] == "holds"


def test_readings_holds_varies_late():
    flat = arm({"a": [-1.0] * 10})
    assert stress.analyse_session(flat)["reading"] == "holds"
    v = arm({"a": [-1.0, -1.0, -1.1, -1.0]})
    assert stress.analyse_session(v)["reading"] == "varies" and stress.analyse_session(v)["odd"] == 1
    late = arm({"a": [-1.0] * 120 + [-1.2]})
    r = stress.analyse_session(late)
    assert r["reading"] == "late failures" and r["odd_after_100"] == 1 and r["first_odd_call"] >= stress.LATE


def test_first_calls_are_set_aside_and_failed_calls_are_counted():
    a = arm({"a": [-1.0] * 5}); a[0] = row("warm", -3.0, 0)          # the warm-up call differs but is skipped
    assert stress.analyse_session(a)["reading"] == "holds"
    b = arm({"a": [-1.0] * 5}); b.append(row("a", 0.0, 99, status="error"))
    r = stress.analyse_session(b)
    assert r["failed"] == 1 and r["reading"] == "varies"


def test_garbage_detection():
    assert stress.garbage({"reply": "ab@@@c", "tokens": []}) and stress.garbage({"reply": "x", "tokens": [{"logprob": float("nan")}]})
    assert not stress.garbage({"reply": "x", "tokens": [{"logprob": -1.0}]})


def test_run_writes_rows_and_temperatures(tmp_path):
    doc = {"requests": [{"id": "p", "length": 3, "ids": [1, 2, 3]}, {"id": "q", "length": 3, "ids": [4, 5, 6]}]}
    calls = []

    def caller(url, ids):
        calls.append(ids); return {"status": "ok", "reply": "r", "tokens": [], "latency_ms": 1.0}
    out = tmp_path / "S.jsonl"
    c = stress.run(doc, "http://x", "S", 3, str(out), temp_fn=lambda: 41.5, temp_every=2, caller=caller)
    assert c == {"ok": 6} and len(rows(out)) == 6 and [r["call"] for r in rows(out)] == list(range(6))
    assert len(rows(tmp_path / "S.temps.jsonl")) == 3 and rows(tmp_path / "S.temps.jsonl")[0]["temp_c"] == 41.5
    assert calls[0] == [1, 2, 3] and calls[1] == [4, 5, 6]


def test_bundled_prompts_are_the_twelve_st1_prompts():
    d = stress.load_prompts()
    assert len(d["requests"]) == 12 and sorted({r["length"] for r in d["requests"]}) == [1400, 2500]
    assert all(len(r["ids"]) == r["length"] for r in d["requests"])


# ---------------------------------------------------------------- race test
def fixed(pids):
    return arm({p: [-1.0] * 4 for p in pids})


def test_corruption_race_unique_changes_and_mode_equals_fix():
    d = arm({p: [-1.0, -1.0, -1.0, -1.1, -1.2] for p in "abc"})
    r = racetest.race_test(d, fixed("abc"))
    assert r["verdict"] == "corruption race" and r["prompts_read"] == 3


def test_recurring_changed_records_mean_a_choice_between_code_paths():
    d = arm({p: [-1.0, -1.0, -1.0, -1.1, -1.1, -1.1] for p in "abc"})
    assert racetest.race_test(d, fixed("abc"))["verdict"] == "choice between code paths"


def test_default_mode_different_from_the_fix_is_not_a_race():
    d = arm({p: [-2.0, -2.0, -2.0, -1.1, -1.2] for p in "abc"})
    assert racetest.race_test(d, fixed("abc"))["verdict"] == "mixed"


def test_no_reading_cases():
    assert racetest.race_test(arm({p: [-1.0] * 5 for p in "abc"}), fixed("abc"))["verdict"] == "no variation in the default"
    all_unique = arm({p: [-1.0, -1.1, -1.2, -1.3] for p in "abc"})
    assert racetest.race_test(all_unique, fixed("abc"))["verdict"].startswith("no reading: the default never repeats")
    two = arm({"a": [-1.0, -1.0, -1.1], "b": [-1.0, -1.0, -1.2], "c": [-1.0] * 3})
    assert racetest.race_test(two, fixed("abc"))["verdict"].startswith("no reading: only 2")
    badfix = arm({p: [-1.0, -1.0, -1.0, -1.1] for p in "abc"})
    assert racetest.race_test(arm({p: [-1.0] * 3 for p in "abc"}), badfix)["verdict"] == "fixed configuration not repeatable"


def test_race_test_on_stored_agent_prompt_arms_reads_a_corruption_race():
    if not (S135 / "D_a.jsonl").exists():
        pytest.skip("run data not present")
    d = rows(S135 / "D_a.jsonl") + rows(S135 / "D_b.jsonl")
    c = rows(S135 / "C_a.jsonl") + rows(S135 / "C_b.jsonl")
    r = racetest.race_test(d, c)
    assert r["verdict"] == "corruption race" and r["prompts_read"] >= racetest.MIN_READ


# ---------------------------------------------------------------- phone
def test_zone_parsing_and_temperature_summary():
    z = phone.parse_zones("cpu-0-0 61000\nnpu-0 55000\nnoise x\nbattery 31")
    assert z == [("cpu-0-0", 61.0), ("npu-0", 55.0), ("battery", 31.0)]
    t = phone.temps(z)
    assert t["cpu_max_c"] == 61.0 and t["npu_max_c"] == 55.0 and t["max_c"] == 61.0
    assert phone.temps([("x", 999.0)])["max_c"] is None


def test_hal_temperatures_skip_the_cached_block():
    txt = "Cached temperatures:\n\tTemperature{mValue=99.0, mType=0, mName=OLD, mStatus=0}\nCurrent temperatures from HAL:\n\tTemperature{mValue=40.5, mType=0, mName=cpu_big, mStatus=0}\nOther:\n"
    assert phone.hal_temps(txt) == [("cpu_big", 40.5)]


@pytest.mark.parametrize("soc,vendor,backend", [("MT6993", "mediatek", "npu"), ("SM8650", "qualcomm", "npu"), ("MT6897", "mediatek", None),
                                                ("", "unknown", None)])
def test_plan_by_chip(soc, vendor, backend):
    p = phone.plan({"ro.soc.model": soc})
    assert p["vendor"] == vendor and p["backend"] == backend


def test_plan_google_tensor_is_8bit():
    p = phone.plan({"ro.soc.manufacturer": "Google", "ro.soc.model": "Tensor G5"})
    assert p["backend"] == "google_tensor" and "q8" in p["model"]


def test_probe_uses_adb_read_only():
    seen = []

    def fake_run(cmd, capture_output, text, timeout):
        seen.append(cmd[3:])
        class R: stdout = "SM8650\n" if "getprop" in cmd else ("Filesystem 1K Used Avail\n/dev 100 1 2097152\n" if "df" in cmd else "")
        return R()
    pr = phone.probe("SER", run=fake_run)
    assert pr["props"]["ro.soc.model"] == "SM8650" and pr["free_mb"] == 2048
    assert all(c[0] == "shell" and not any(w in " ".join(c) for w in ("rm ", "push", "install")) for c in seen)


def test_phone_run_without_the_research_repo_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(phone, "Path", lambda *_: tmp_path / "pkg" / "x.py")
    with pytest.raises(phone.PhoneRunUnavailable):
        phone.run_screening("SER")


# ---------------------------------------------------------------- report and CLI
def test_cli_stress_analyse_and_report_file(tmp_path, capsys):
    f = tmp_path / "S.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in arm({"a": [-1.0] * 6})))
    rep = tmp_path / "r.json"
    assert cli.main(["stress", "analyse", str(f), "--report", str(rep)]) == 0
    out = capsys.readouterr().out
    assert "HOLDS" in out and json.loads(rep.read_text())["kind"] == "stress"


def test_cli_race_test_text(tmp_path, capsys):
    d, c = tmp_path / "D.jsonl", tmp_path / "C.jsonl"
    d.write_text("\n".join(json.dumps(r) for r in arm({p: [-1.0, -1.0, -1.0, -1.1, -1.2] for p in "abc"})))
    c.write_text("\n".join(json.dumps(r) for r in fixed("abc")))
    assert cli.main(["race-test", "--default", str(d), "--fixed", str(c)]) == 0
    assert "verdict: corruption race" in capsys.readouterr().out


def test_report_text_wording():
    t = report.to_text(report.build("stress", {"D": {"reading": "varies", "calls": 300, "prompts": 12, "varying": 12, "odd": 285, "first_odd_call": 14,
                                                        "odd_after_100": 200, "failed": 0, "garbage": 0, "median_s": 3.7}}))
    assert "VARIES" in t and "does NOT repeat" in t


def test_completion_call_sends_the_registered_request(monkeypatch):
    sent = {}

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return json.dumps({"content": "x", "completion_probabilities": [{"id": 5, "logprob": -0.1, "top_logprobs": [{"id": 5, "logprob": -0.1}]}]}).encode()

    def fake_open(req, timeout):
        sent["url"], sent["body"] = req.full_url, json.loads(req.data); return Resp()
    monkeypatch.setattr(stress.urllib.request, "urlopen", fake_open)
    c = stress.completion_call("http://h:1/", [1, 2, 3])
    b = sent["body"]
    assert sent["url"] == "http://h:1/completion" and b["prompt"] == [1, 2, 3]
    assert (b["n_predict"], b["temperature"], b["seed"], b["cache_prompt"], b["stream"], b["n_probs"]) == (16, 0.0, 0, False, False, 20)
    assert c["status"] == "ok" and c["tokens"][0]["top"] == {5: -0.1}


def test_late_odd_call_with_a_failed_call_is_varies_not_late():
    a = arm({"a": [-1.0] * 120 + [-1.2]}); a.append(row("a", 0.0, 999, status="error"))
    assert stress.analyse_session(a)["reading"] == "varies"


def test_a_changed_record_that_recurs_twice_is_already_a_code_path_choice():
    d = arm({p: [-1.0, -1.0, -1.0, -1.0, -1.1, -1.1] for p in "abc"})        # the changed record appears exactly twice
    assert racetest.race_test(d, fixed("abc"))["verdict"] == "choice between code paths"

# ndguard

Detect run-to-run nondeterminism of an LLM server on a phone NPU, and switch on the fix where one exists. Standard library only (Python 3.9+).

**What it covers.** llama.cpp's Hexagon (Qualcomm NPU) backend, built with the nd patch that adds `ND_HMX_NHVX` (the fix: the HMX matrix multiplies run on one thread). **Genie and LiteRT (phase P8, `ndguard.runtimes`):** closed binaries with no source fix, but their triggers are known, so the guard watches for the trigger itself before every block and applies a runtime's remedy at once: another process holding the NPU (`NpuSharing`, or `WatchedSharing` for Genie, which starts one process per call) → `StopOtherNpuClients` (LiteRT) or `SerializeCalls` (Genie); chip at or above 85 °C (`Heat`) → `CoolDown` (not validated as a remedy). The canary stays as the net for anything else, with `remedy=` replacing the llama.cpp restart. Why: in front of LiteRT the canary alone switched late (check 2 to 8, M9-S227r), because only about 8 % of calls change there. Limit: an adb shell sees only its own uid's processes, not other apps'. **Not covered:** other chips' backends, any model or chip we did not run.

## How the guard works
Before every block of 20 calls it sends one canary prompt twice. If the two token records (ids and log-probabilities) differ, it restarts the server with `ND_HMX_NHVX=1`, sends two warm-up calls, checks the server's own startup log (every layer on the NPU, the fix line shows the fix on) and checks the canary pair again. A pair that differs on an already-fixed server is logged, nothing more. A build whose startup log has no `nd hmxcap` line has no fix: the guard says so and does not restart.

## Use it from Python (about 20 lines, `examples/minimal.py`)
```python
from ndguard import AdbSwitch, Guard, GuardedClient, adb_log
guard = Guard(url, canary_request, AdbSwitch(serial, start_cmd, stop_cmd), startup_log=adb_log(serial, log_path))
client = GuardedClient(url, guard)
reply = client.chat({"prompt": "...", "max_tokens": 60})     # reply["ndguard"] = {"capped", "switches", "unguarded"}
```
`ProcessSwitch(start_argv, stop_argv)` and `file_log(path)` do the same for a local server. A guard error never crashes the agent unless `strict=True`; the reply then says `unguarded: True`.

## Use it with any agent, no code change (proxy)
```
python -m ndguard proxy --upstream http://127.0.0.1:8080 --port 8090 --canary examples/canary.json \
   --switch adb --adb-serial SERIAL --start-cmd "<server start command>" --stop-cmd "<server stop command>" --server-log <log path on the device>
```
Point the agent's base URL at `http://127.0.0.1:8090`. Requests are forwarded unchanged; only `POST /v1/chat/completions` is counted; `GET /ndguard/status` shows the state. Requests are served one at a time; a request that arrives during a restart waits, so give the agent's client timeout more than a restart (300 s allowed here).

## Test a device
```
python -m ndguard stress run --url http://127.0.0.1:8080 --session D --out out/D.jsonl     # 12 long prompts x 25, about 30 min
python -m ndguard stress analyse out/D.jsonl                                              # holds / varies / late failures
python -m ndguard race-test --default out/D_a.jsonl out/D_b.jsonl --fixed out/C_a.jsonl out/C_b.jsonl
python -m ndguard phone probe|plan|temps SERIAL                                           # Android, read-only adb
```
The bundled prompts are token ids for Llama 3 tokenizers; pass `--prompts` for another family. `phone run` (one- then two-process LiteRT screening) needs LiteRT runtime and model files that are not part of this repository.

## Tests
`python -m pytest tests` (78 tests; they use a fake server and fake device output, so no phone or board is needed; 5 compare with stored research runs and are skipped when those are absent).

## Status (registered runs on Snapdragon boards)
| runtime | chip | result |
|---|---|---|
| llama.cpp + fix kit | 8 Gen 3 (v75) | three canaries switch by the 2nd check; one canary by the 2nd or 3rd; no prompt varied after any switch; no false alarm in 10 checks on a fixed server |
| llama.cpp + fix kit | 8 Elite (v79) | one and three canaries switch by the 2nd check; no prompt varied after any switch; no false alarm |
| LiteRT (closed), remedy: stop the second NPU process | 8 Gen 3 | switched in every run, no prompt varied afterwards, no false alarm in 30 checks; late (2nd to 8th check), because only about 8 % of calls change there |
| Genie (closed), remedy: one call at a time | 8 Elite | canary: switched at the 1st check in both runs, 1 prompt varied after (the one-process rate), no false alarm in 30 checks |
| Genie, P8 trigger mode (no canary) | 8 Elite | switched at the 2nd check in both runs (it can act only after sharing happened); 1 and 2 prompts varied after: registered reading *partial*; no false alarm in 10 checks |

P8's NPU-process scan uses one `find` over `/proc/*/fd` (about 0.07 s); the first version ran `ls` per process (about 4 s) and missed every
4 s Genie call. A registered probe caught this before any counted call.

## Packaging and release status
`pyproject.toml` is in place (`pip install .` gives the `ndguard` command). **No license is set and nothing is published**: this repository is private until the authors choose a license and decide on release. The fix itself is a patch on llama.cpp b11371 (commit 99b95488c) (`fixkit/`: `0001-ndguard-fix-kit.patch`, `BUILD.md`, `MANIFEST.sha256`); the guard cannot switch anything on a build without it.

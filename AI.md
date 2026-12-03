# AI.md: read this first (for AI coding agents)

This file tells an AI coding agent what this repository is, how the code fits together, which rules must not be broken, how to
extend it safely, and how to check its own work. Humans should start with `README.md`; everything here is also true for them.

**One-sentence summary.** NDGuard keeps LLM answers repeatable on Qualcomm Hexagon phone NPUs: it sits in front of the model
server (as an OpenAI-compatible proxy or a Python wrapper), checks every 20 calls whether a fixed canary prompt still gets the
same answer twice, and when it does not, applies a remedy (llama.cpp: restart with the fix; Genie: one call at a time; LiteRT:
stop the second NPU process).

---

## 1. The problem in plain terms

With greedy decoding (temperature 0) the same prompt should always give the same answer. On Hexagon NPUs it often does not:
the reply changes with no error reported. In llama.cpp the cause is a data race at two hand-offs inside the HMX matrix multiply;
in the closed runtimes (Genie, LiteRT) we know the triggers (two processes on the NPU, heat), not the cause. The problem is
rare on a cool chip with short prompts and common on a warm chip with long prompts, which is how agents run. So **a short test
at start-up passes and the change appears later**; do not "verify" anything in this repo with a few short prompts.

## 2. Parts

| part | what it does | where |
|---|---|---|
| **Fix kit** | one patch on llama.cpp b11371. `ND_HMX_NHVX=1` runs the HMX matrix multiplies on one HVX thread, which removes the race and returns the default's own answer bit for bit | `fixkit/` |
| **Guard** | the canary check and the switch: before every block of 20 calls it sends a canary twice; if the two answers differ it applies a remedy and checks again | `ndguard/core.py`, `guard.py`, `switch.py`, `verify.py`, `logs.py` |
| **Agent attachment** | `proxy.py`: OpenAI-compatible HTTP proxy, so any agent attaches by changing its base URL. `wrapper.py`: `GuardedClient` for Python callers | `ndguard/proxy.py`, `wrapper.py`, `client.py` |
| **Trigger mode (P8)** | for closed runtimes: watch the known trigger (a second process holding the NPU; heat) and apply the runtime's remedy | `ndguard/runtimes.py` |
| **Device tests** | stress protocol (long prompts back to back until warm), race test (default vs fixed runs), read-only phone checker, replay of a stored guard run | `ndguard/stress.py`, `racetest.py`, `phone.py`, `replay.py`, `report.py` |
| **Figures** | the README charts as plain SVG, rebuilt from measured numbers | `docs/figures/make_figures.py` |

Python 3.9+, **standard library only**. No third-party imports anywhere in `ndguard/` or `docs/figures/`.

## 3. How the code fits together

```mermaid
flowchart TD
    CLI["cli.py<br/>python -m ndguard ..."] --> PX["proxy.py<br/>HTTP, one request at a time"]
    CLI --> ST["stress.py / racetest.py<br/>phone.py / replay.py"]
    PX --> WR["wrapper.py<br/>GuardedClient"]
    APP["your agent (Python)"] --> WR
    WR -->|"every BLOCK calls"| GD["guard.py<br/>Guard.before_block()"]
    GD --> CO["core.py<br/>record(), canary_verdict(), Policy"]
    GD --> SW["switch.py<br/>AdbSwitch / ProcessSwitch"]
    GD --> VF["verify.py + logs.py<br/>startup-log check"]
    GD --> RT["runtimes.py<br/>triggers + remedies (P8)"]
    WR --> CL["client.py chat_call()<br/>or runtimes.GenieCall"]
```

One block, step by step (`Guard.before_block()`):
1. Check every trigger in `triggers=[(trigger, remedy), ...]`; a trigger that fires has its remedy applied at once.
2. Send the canary request(s) twice; `core.record()` turns each reply into token ids + log-probabilities.
3. `core.canary_verdict()` compares the pair; `core.Policy` decides: serve, switch, or log (false alarm / failed remedy).
4. On a switch: llama.cpp restarts the server with `core.FIX_ENV`, waits until healthy, sends `guard.WARMUP` calls, then
   `verify.check_startup()` must find the `nd hmxcap` fix line and every layer on the NPU. Otherwise `NoFixInBuild`.
   With `remedy=` (Genie, LiteRT), the remedy replaces the restart and no startup log is read.
5. Check the canary pair again. Still different: log it, and never switch again for it.

## 4. Rules: do not break these

1. **Standard library only.** Do not add a dependency. It must run on a device shell or a bare laptop.
2. **Do not change registered constants** without new measurements: `core.BLOCK = 20`, `core.FIX_ENV = {"ND_HMX_NHVX": "1"}`,
   `guard.WARMUP = 2`, `runtimes.HEAT_C = 85.0`, `runtimes.RESUME_C = 60.0`. Each comment says where the value comes from. If
   you need a different value, add a parameter and keep the default.
3. **The decision logic stays runtime-independent.** `core.Policy` must not know which runtime it guards. Runtime-specific
   behaviour goes into a remedy (`remedy=`) or a trigger (`triggers=[...]`) passed to `Guard`.
4. **A guard error never crashes the caller** unless `strict=True`; the reply then says `unguarded: True`. In the proxy, strict
   mode answers HTTP 503 with the reason. Keep both.
5. **Never claim the fix is on without the log.** The guard switches only when the server's startup log shows the `nd hmxcap`
   line and every layer on the NPU. A build without that line has no fix: the guard says so and does not restart.
6. **Never hide a change you cannot remove.** A canary pair that differs on an already-fixed server is logged as a false alarm
   or a failed remedy; the guard does not keep switching.
7. **The proxy forwards requests byte for byte and serves them one at a time.** Do not add request rewriting, batching or
   parallel forwarding: one-at-a-time admission is itself a remedy (two clients batched on one server changed 7 of 392 replies;
   one at a time, 0).
8. **Device commands** (Android / adb):
   - set `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` on every `adb shell` that starts a model binary, or it silently falls back to the CPU;
   - push prompts as files, never as shell arguments (they cross two shell layers);
   - after every `adb push`, compare `sha256sum` on the device with the local value;
   - an adb shell sees only its own uid's processes, so `npu_clients()` cannot see other apps.
9. **Determinism settings of every request:** temperature 0, fixed seed, `cache_prompt: false`, no streaming. A server-side
   prompt cache or a chat template that writes the date into the prompt can change answers without any race; pin the date
   (`date_string=` / `--date-string`) or send token ids.
10. **No invented numbers.** Every number in `README.md`, this file and `docs/figures/` is a measured result from a registered
    run (the run id is in a comment). Do not add, round up or extrapolate a result. Do not write that NDGuard "improves
    accuracy" in general: it keeps the model's own answer; accuracy rises only where the default produced broken replies
    (8 Elite, `@` bursts: GSM8K 0.44 / 0.68 default vs 0.70 / 0.70 with Fix A).

## 5. How to extend it

**Attach it to another agent framework.** Usually nothing to write: any client that accepts an OpenAI base URL works with the
proxy (`base_url="http://127.0.0.1:8090/v1"`, timeout above 300 s, temperature 0, fixed seed). Only write code if the framework
cannot set a base URL; then wrap its model call with `GuardedClient.chat()`.

**Support another runtime.** Do not touch `core.py` or `guard.py`'s decision path. Add to `runtimes.py`:
- a `call_fn(url, req, **kw) -> {"status", "reply", "tokens", ...}` like `GenieCall` (tokens may be empty for text-only runtimes;
  `text_call()` builds the record from text);
- a remedy with `name` and `apply() -> dict` (like `SerializeCalls`, `StopOtherNpuClients`);
- if the trigger is observable, a trigger with `name` and `fired() -> reason or None` (like `NpuSharing`, `Heat`).
Then pass them: `Guard(url, canary, switch=None, call_fn=..., remedy=..., triggers=[(trigger, remedy)])`. Add tests with a fake
device in `tests/test_p8.py`'s style (inject `run=` / `clients_fn=`; no real adb in tests).

**Add a chart.** Edit `docs/figures/make_figures.py`: add the data at the top with its run id in a comment, keep the two-colour
palette (default `#eb6834`, fix `#2a78d6`; validated for colour-blind separation), run `python docs/figures/make_figures.py`,
and open the SVG to check labels do not overlap or run off the edge.

## 6. How to check your work

```sh
python -m pytest tests            # expect 73 passed, 5 skipped (the 5 compare with stored research runs not in this repo)
python -m ndguard --help
python docs/figures/make_figures.py   # if you touched figures; then look at the SVGs
```

- Assert against returned state or emitted events, not against the formula that produced them.
- After changing a test, break the code on purpose (one constant or one condition), confirm a test fails, then restore it.
  Clear `__pycache__` after restoring, or a stale mutated `.pyc` can survive.
- The unit tests feed fake device output. Anything that depends on real device timing (`npu_clients()` scan speed,
  `WatchedSharing` polling) is only verified on a board. Say so if you change it.

## 7. Status (registered runs on Snapdragon development boards)

| runtime | chip | result |
|---|---|---|
| llama.cpp + fix kit | 8 Gen 3 (Hexagon v75) | three canaries switch by the 2nd check; one canary by the 2nd or 3rd; no prompt varied after any switch; no false alarm on a fixed server |
| llama.cpp + fix kit | 8 Elite (v79) | one and three canaries switch by the 2nd check; no prompt varied after any switch; no false alarm |
| LiteRT (closed), remedy: stop the second NPU process | 8 Gen 3 | switched in every run, no prompt varied after, no false alarm in 30 checks; late (2nd to 8th check) because only ~8 % of calls change there |
| Genie (closed), remedy: one call at a time | 8 Elite | canary: switched at the 1st check in both runs, 1 prompt varied after (the one-process rate), no false alarm in 30 checks |
| Genie, P8 trigger mode (no canary) | 8 Elite | switched at the 2nd check in both runs (it can act only after sharing happened); 1 and 2 prompts varied after: registered reading *partial*; no false alarm in 10 checks |

Fix A itself (paper §6.1): 0 changed calls under background CPU load, all sampling settings tested, prompts up to 2,500 tokens,
8- and 16-bit weights, community Q4_0 / Q4_K_M files, and hot back-to-back runs (0 of 596 in every arm, against 427 to 571 at
the default); 0 of 3,560 monitoring-agent steps and 0 of 40 ALFWorld games changed (the 3B model was too weak to play ALFWorld: it solved no game either way). Cost 1.06–1.10× per call on short prompts,
about 2 % over 300-call sessions on the 8 Elite, up to about 20 % on cool 2,500-token prompts.

## 8. Known facts an agent should not "fix" away

- Fix A returns the default's own answer. Using fewer HVX threads overall (Fix B) also removes the variation, but gives a
  different, fixed answer, like choosing another weight format.
- The canary is late when a runtime changes few calls (it can only see changes that happen). Trigger mode exists for that.
- `npu_clients()` uses one `find /proc/[0-9]*/fd -lname /dev/fastrpc-cdsp` (~0.07 s). The earlier per-process `ls` took ~4 s
  and missed every 4 s Genie call; do not go back to it.
- `WatchedSharing` must be started (`.start()`) to poll between blocks; without it, it looks only at block boundaries and can
  miss one-process-per-call runtimes such as Genie.
- Genie on the 8 Elite can still change some calls when the chip is very hot, even one call at a time. Serialising does not
  remove that; `Heat` / `CoolDown` is the (not yet validated) remedy.
- The proxy's one-request-at-a-time behaviour is intentional (rule 7), not a performance bug.

## 9. Not covered

Other vendors' NPUs (Apple, Intel, AMD, MediaTek repeated in our tests and need no guard), llama.cpp builds other than b11371 for
the fix kit, and models or chips that were not tested.

## 10. Glossary

| term | meaning |
|---|---|
| canary | a fixed prompt sent twice before each block; if its two replies differ, answers are changing now |
| block | the 20 calls between two canary checks (`core.BLOCK`) |
| switch | applying the remedy (llama.cpp: restart with `ND_HMX_NHVX=1`) |
| false alarm | a canary pair that differs on a server that already has the fix |
| Fix A / Fix B | HMX multiplies on one thread (patch, keeps the default's answer) / fewest safe HVX threads (stock option, a different fixed answer) |
| trigger mode, P8 | watching a closed runtime's known trigger instead of waiting for a changed answer |
| v73 / v75 / v79 | Hexagon versions of the Snapdragon 8 Gen 2 / 8 Gen 3 / 8 Elite |
| registered run | an experiment whose design and reading rule were committed before its first call |

**License: MIT** (`LICENSE`); the fix-kit patch applies to llama.cpp, which is also MIT. The repository is private until the
paper is submitted; do not change the license or publish without the authors.

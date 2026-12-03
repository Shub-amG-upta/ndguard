# AI.md — read this first (for AI coding agents)

This file tells an AI agent what this repository is, how it is laid out, which rules must not be broken, and how to check its
own work. Humans should read `README.md`; everything here is also true for them.

## 1. What this repository is

**NDGuard** finds and removes *run-to-run nondeterminism* of LLM inference on Qualcomm Hexagon phone NPUs: the same prompt, with
greedy decoding (temperature 0), returning different answers on different calls, with no error reported.

It has three parts:

| part | what it does | where |
|---|---|---|
| **Fix kit** | a one-patch change to llama.cpp's Hexagon backend. `ND_HMX_NHVX=1` runs the HMX matrix multiplies on one HVX thread, which removes the race and returns the default's own answer bit for bit | `fixkit/` |
| **Guard** | a proxy / client wrapper. Before every block of 20 calls it sends a canary prompt twice; if the two answers differ it applies a remedy (llama.cpp: restart the server with the fix) | `ndguard/core.py`, `guard.py`, `proxy.py`, `wrapper.py`, `switch.py`, `verify.py` |
| **P8 trigger mode** | for closed runtimes (Qualcomm Genie, Google LiteRT) that cannot be patched: watch the known trigger itself (a second process holding the NPU; heat) and apply the runtime's remedy (Genie: run calls one at a time; LiteRT: stop the other NPU process) | `ndguard/runtimes.py` |
| **Device tests** | a stress protocol (long prompts, back to back until warm), a race test (default vs fixed runs), a read-only phone checker | `ndguard/stress.py`, `racetest.py`, `phone.py`, `replay.py`, `report.py` |

Python 3.9+, **standard library only**. No third-party imports anywhere in `ndguard/`.

## 2. Layout

```
ndguard/
  core.py       record(), canary_verdict(), Policy  — the decision logic; runtime-independent; small on purpose
  guard.py      Guard: runs the canary checks, applies the remedy, checks the fix is really on (startup log)
  wrapper.py    GuardedClient: wrap your calls; reply["ndguard"] reports capped / switches / unguarded
  proxy.py      OpenAI-style HTTP proxy, so an agent needs no code change (point its base URL at the proxy)
  client.py     chat_call(): the request body (temperature 0, seed 0, no prompt cache, no streaming, logprobs on)
  switch.py     ProcessSwitch (local server), AdbSwitch (server on an Android board/phone over adb)
  verify.py     check_startup(): parses the server log (all layers on the NPU; the "nd hmxcap" fix line)
  logs.py       adb_log(), file_log(): read the server's startup log
  runtimes.py   P8: npu_clients(), NpuSharing, WatchedSharing, Heat; StopOtherNpuClients, SerializeCalls, CoolDown; GenieCall
  stress.py     stress protocol (run / analyse); garbage detection
  racetest.py   compare default and fixed runs over the same prompts
  phone.py      probe / plan / temps (read-only adb); `run` needs LiteRT files not in this repo
  replay.py     replay a stored guard run through Policy and compare with what the driver did
  cli.py        `python -m ndguard {stress,race-test,phone,replay,proxy}`
  data/st1_prompts.json   stress prompts as Llama-3 token ids (1,400 and 2,500 tokens)
fixkit/
  0001-ndguard-fix-kit.patch   the fix (1 file, +7 / -1) on llama.cpp b11371, commit 99b95488cac0f00ce3f05af113a8c1e287753f87
  BUILD.md                     how to build it for Android / Hexagon
  MANIFEST.sha256              sha256 of the driver file set of the reference build
examples/   minimal.py (about 20 lines), canary.json
tests/      78 tests with a fake server and fake device output (no board needed)
```

## 3. Rules — do not break these

1. **Standard library only** in `ndguard/`. Do not add a dependency. (It must run on a device or a bare laptop.)
2. **Do not change registered constants** without new measurements: `core.BLOCK = 20`, `core.FIX_ENV = {"ND_HMX_NHVX": "1"}`,
   `guard.WARMUP = 2`, `runtimes.HEAT_C = 85.0`. Each comment says where the value comes from. If you need a different value,
   make it a parameter and keep the default.
3. **The decision logic stays runtime-independent.** `core.Policy` must not know which runtime it guards. Runtime-specific
   behaviour goes into a remedy (`remedy=`) or a trigger (`triggers=[(trigger, remedy), ...]`) passed to `Guard`.
4. **A guard error never crashes the caller** unless `strict=True`; the reply then says `unguarded: True`. Keep that.
5. **Never claim the fix is on without the log.** The guard switches only when the server's startup log shows the
   `nd hmxcap` line and every layer on the NPU. A build without that line has no fix: the guard says so and does not restart.
6. **Never hide a change you cannot remove.** A canary pair that differs on an already-fixed server is logged as a false alarm
   or a failed remedy; the guard does not keep switching.
7. **Device commands** (Android / adb):
   - set `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` on every `adb shell` that starts a model binary, or it silently falls back to the CPU;
   - push prompts as files, never as shell arguments (they cross two shell layers);
   - after every `adb push`, compare `sha256sum` on the device with the local value;
   - an adb shell sees only its own uid's processes, so `npu_clients()` cannot see other apps.
8. **Determinism settings of every request:** temperature 0, fixed seed, `cache_prompt: false`, no streaming. A server-side
   prompt cache or a chat template that writes the date into the prompt can change answers without any race; pin the date
   (`date_string=`) or send token ids.

## 4. How to check your work

```sh
python -m pytest tests            # expect 73 passed, 5 skipped (the 5 compare with stored research runs not in this repo)
python -m ndguard --help
```

- Assert against returned state or emitted events, not against the formula that produced them.
- After changing a test, break the code on purpose (one constant or one condition) and confirm a test fails; restore it.
- The unit tests feed fake device output. Anything that depends on real device timing (e.g. `npu_clients()` scan speed,
  `WatchedSharing` polling) is only verified on a board. Say so if you change it.

## 5. Status (registered runs on Snapdragon development boards)

| runtime | chip | result |
|---|---|---|
| llama.cpp + fix kit | 8 Gen 3 (Hexagon v75) | three canaries switch by the 2nd check; one canary by the 2nd or 3rd; no prompt varied after any switch; no false alarm on a fixed server |
| llama.cpp + fix kit | 8 Elite (v79) | one and three canaries switch by the 2nd check; no prompt varied after any switch; no false alarm |
| LiteRT (closed), remedy: stop the second NPU process | 8 Gen 3 | switched in every run, no prompt varied after, no false alarm in 30 checks; late (2nd to 8th check) because only ~8 % of calls change there |
| Genie (closed), remedy: one call at a time | 8 Elite | canary: switched at the 1st check in both runs, 1 prompt varied after (the one-process rate), no false alarm in 30 checks |
| Genie, P8 trigger mode (no canary) | 8 Elite | switched at the 2nd check in both runs (it can act only after sharing happened); 1 and 2 prompts varied after: registered reading *partial*; no false alarm in 10 checks |

Known facts an agent should not "fix" away:
- The fix (Fix A) returns the default's own answer. Using fewer HVX threads overall (Fix B) also removes the variation, but gives a
  different, fixed answer — like choosing another weight format.
- The canary is late when a runtime changes few calls (it can only see changes that happen). P8 trigger mode exists for that.
- `npu_clients()` uses one `find /proc/[0-9]*/fd -lname /dev/fastrpc-cdsp` (~0.07 s). The earlier per-process `ls` took ~4 s
  and missed every 4 s Genie call; do not go back to it.
- Genie on the 8 Elite can still change some calls when the chip is very hot, even one call at a time. Serialising does not
  remove that; `Heat` / `CoolDown` is the (not yet validated) remedy.

## 6. Not covered

Other vendors' NPUs (Apple, Intel, AMD, MediaTek repeated in our tests and need no guard), llama.cpp builds other than b11371 for
the fix kit, models or chips that were not tested. **License: MIT** (`LICENSE`); the fix-kit patch applies to llama.cpp, which is also MIT. The repository is private
until the paper is submitted; do not change the license or publish without the authors.

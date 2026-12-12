# NDGuard

[![GitHub stars](https://img.shields.io/github/stars/Shub-amG-upta/ndguard?style=social)](https://github.com/Shub-amG-upta/ndguard/stargazers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Same prompt, same model, temperature 0, different answer. NDGuard finds it, fixes it, and keeps your on-device agent repeatable.**

On Qualcomm Hexagon phone NPUs, LLM inference with greedy decoding does not always give the same answer twice. No error is
reported: the reply simply changes. NDGuard is a small, dependency-free toolkit that sits in front of the model server, notices
when answers start to change, and switches on a remedy before your agent sees the damage.

- **Attach it to any agent with no code change.** Run the proxy and point your agent's OpenAI-compatible base URL at it.
- **The fix returns the model's own answer**, bit for bit, at 6–10 % extra time on typical prompts.
- **Works in front of closed runtimes too** (Qualcomm Genie, Google LiteRT) by watching for their known triggers.
- **Python 3.9+, standard library only.** It runs on a laptop, a board or a phone shell.

<p align="center"><img src="docs/figures/gsm8k.svg" alt="GSM8K accuracy of ten identical passes ranges from 0.13 to 0.63 at the default and is 0.72 on every pass with a fix" width="900"></p>

> Ten identical GSM8K passes on a Snapdragon 8 Elite (Llama 3.2 3B, 4-bit, greedy) scored anywhere from 13 % to 63 %. With a fix,
> every pass scored the same. Every number on this page is a measured result from a registered run (see [Where the numbers come from](#where-the-numbers-come-from)).

⭐ **If NDGuard helps you, please star this repo.** It helps other on-device developers find it. Using it in research? See [Citation](#citation-and-license).

---

## Contents
- [Why this matters for agents](#why-this-matters-for-agents)
- [Attach it to any agent](#attach-it-to-any-agent)
- [How it works](#how-it-works)
- [The fixes](#the-fixes)
- [Closed runtimes: Genie and LiteRT](#closed-runtimes-genie-and-litert)
- [Does it make my agent more accurate?](#does-it-make-my-agent-more-accurate)
- [Results](#results)
- [Install and use](#install-and-use)
- [Test your own device](#test-your-own-device)
- [Repository layout](#repository-layout)
- [Limits](#limits)
- [Where the numbers come from](#where-the-numbers-come-from)
- [Citation and license](#citation-and-license)

---

## Why this matters for agents

An agent makes many calls in a row, and each answer feeds the next decision. When one answer changes, the agent can take a
different path, and the failure can no longer be reproduced, replayed or debugged. We ran the same tasks twice on the NPU:

<p align="center"><img src="docs/figures/agent.svg" alt="Monitoring agent: 86 of 3,560 steps differ at the default and 0 with Fix A; ALFWorld: 15 and 19 of 20 games take a different path at the default and 0 with Fix A" width="900"></p>

The problem hides in short tests. A fresh server on a cool chip repeats; answers start to change after a few dozen calls, once
the chip is warm and prompts are long, which is exactly how an agent runs. A quick check at start-up passes, and the change
appears later in production.

---

## Attach it to any agent

The proxy speaks the OpenAI chat API. Start it in front of your `llama-server`, then change one line in your agent: the base URL.

```sh
python -m ndguard proxy --upstream http://127.0.0.1:8080 --port 8090 --canary examples/canary.json \
    --switch adb --adb-serial SERIAL \
    --start-cmd "<command that starts llama-server on the device>" \
    --stop-cmd  "<command that stops it>" \
    --server-log <path of the server log on the device>
```

Then point any OpenAI-compatible client at `http://127.0.0.1:8090/v1`:

<table>
<tr><th>OpenAI Python SDK</th><th>LangChain</th></tr>
<tr><td>

```python
from openai import OpenAI
llm = OpenAI(base_url="http://127.0.0.1:8090/v1",
             api_key="unused", timeout=330)
r = llm.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "..."}],
    temperature=0, seed=0,
    extra_body={"cache_prompt": False})
```

</td><td>

```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(base_url="http://127.0.0.1:8090/v1",
                 api_key="unused", model="local",
                 temperature=0, timeout=330)
llm.invoke("...")
```

</td></tr>
<tr><th colspan="2">curl, or any framework that takes an OpenAI base URL (LlamaIndex, AutoGen, CrewAI, smolagents, ...)</th></tr>
<tr><td colspan="2">

```sh
curl http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"..."}],"temperature":0,"seed":0,"cache_prompt":false}'
curl http://127.0.0.1:8090/ndguard/status          # checks, switches, false alarms so far
```

</td></tr>
</table>

What the proxy does and does not do:
- Requests are forwarded byte for byte. Only `POST /v1/chat/completions` is counted; every other path passes through.
- Requests are served **one at a time**. This also removes the second trigger we found in llama.cpp: two clients whose requests
  are batched together on one server (7 of 392 replies changed when admitted together, 0 when admitted one at a time).
- A request that arrives during a restart waits. Give your client a timeout above 300 s.
- `--switch process` does the same for a server on the same machine; `--switch none` detects and reports but never restarts.
- `--strict` refuses requests (HTTP 503, with the reason) when the guard cannot protect them; the default keeps serving and marks
  the state as unguarded.
- Your agent's requests should themselves be deterministic: temperature 0, a fixed seed, no server prompt cache. If the chat
  template writes today's date into the prompt, pin it (`--date-string`).

Prefer a library over a proxy? Wrap your calls instead (about 20 lines, [`examples/minimal.py`](examples/minimal.py)):

```python
from ndguard import AdbSwitch, Guard, GuardedClient, adb_log

guard  = Guard(url, canary_request, AdbSwitch(serial, start_cmd, stop_cmd), startup_log=adb_log(serial, log_path))
client = GuardedClient(url, guard)
reply  = client.chat({"prompt": "...", "max_tokens": 60})
reply["ndguard"]          # {"capped": ..., "switches": ..., "unguarded": ...}
```

A guard error never crashes your agent unless you ask for `strict=True`; the reply then says `unguarded: True`.

---

## How it works

```mermaid
flowchart LR
    A["Your agent<br/>(any OpenAI client)"] -->|"POST /v1/chat/completions"| P["NDGuard proxy<br/>one request at a time"]
    P -->|forwarded unchanged| S["llama-server<br/>on the phone NPU"]
    P -. "every 20 calls:<br/>canary pair" .-> S
    P -. "answers differ:<br/>restart with the fix" .-> W["Switch<br/>(adb / local process)"]
    W --> S
    S -. "startup log:<br/>fix line + all layers on NPU" .-> P
```

Before every block of 20 calls the guard sends one fixed **canary** prompt twice and compares the two replies token by token
(ids and log-probabilities). Then:

```mermaid
flowchart TD
    B["Start of a block of 20 calls"] --> C{"Canary pair<br/>identical?"}
    C -->|yes| SERVE["Serve the block"]
    C -->|no| F{"Fix already on?"}
    F -->|no| R["Apply the remedy<br/>(llama.cpp: restart with ND_HMX_NHVX=1,<br/>2 warm-up calls)"]
    R --> V{"Startup log shows<br/>the fix line and every<br/>layer on the NPU?"}
    V -->|yes| C2{"Canary pair<br/>identical now?"}
    V -->|no| NF["Build has no fix:<br/>report, do not restart"]
    C2 -->|yes| SERVE
    C2 -->|no| FA["Log a failed remedy,<br/>no further switching"]
    F -->|yes| FA2["Log a false alarm,<br/>no further switching"]
    NF --> SERVE
    FA --> SERVE
    FA2 --> SERVE
```

Three design rules keep it safe to leave running:
- **It never claims a fix it cannot see.** A switch counts only when the server's own startup log shows the fix line and every
  layer on the NPU.
- **It never loops.** A pair that still differs after a switch is logged and left alone.
- **The decision logic does not know the runtime.** Only the remedy changes (restart, stop a process, serialize calls), so the
  same code guards llama.cpp, Genie and LiteRT.

Cost of the checks: one canary pair is 2 extra calls per 20 (10 %); three canaries detect sooner and cost 30 %.

---

## The fixes

We traced the llama.cpp case to a data race at two hand-offs inside the Hexagon backend's HMX matrix multiply. Two fixes remove it:

| | what it does | answers | cost (time per call) |
|---|---|---|---|
| **Fix A** (this repo's fix kit) | runs only the HMX matrix multiplies on one HVX thread (`ND_HMX_NHVX=1`) | **the default's own race-free answer, bit for bit** | 1.06–1.10× on short prompts, about 2 % over 300-call sessions on the 8 Elite, up to about 20 % on cool 2,500-token prompts |
| **Fix B** (no rebuild) | sets the stock thread option to the fewest safe HVX threads (1 on the 8 Gen 3, 3 on the 8 Elite) | repeatable, but a different fixed answer, like choosing another weight format | 1.07–1.12× on the 8 Elite, 1.6–2.1× on the 8 Gen 3 |

Fix A held under every condition that made the default worse: background CPU load, all sampling settings tested, prompts up to
2,500 tokens, 8-bit and 16-bit weights, community Q4_0 and Q4_K_M files, and the worst case we found, a hot chip with calls back to back:

<p align="center"><img src="docs/figures/hot.svg" alt="Hot chip, calls back to back: 427 to 571 of 596 calls change at the default; 0 of 596 with Fix A in all four arms" width="900"></p>

The fix kit is one patch (1 file, +7 / −1) on llama.cpp b11371. Build instructions: [`fixkit/BUILD.md`](fixkit/BUILD.md).

---

## Closed runtimes: Genie and LiteRT

Genie and LiteRT cannot be patched, but we found what makes them change answers, and in every case running the NPU work
one at a time removed it:

<p align="center"><img src="docs/figures/overlap.svg" alt="Overlap changed 1.8 % of llama.cpp replies, 98.6 % of Genie calls and 9.5 % of LiteRT calls; one at a time, none" width="900"></p>

So in front of these runtimes NDGuard runs in **trigger mode** (`ndguard.runtimes`): before every block it checks for the known
trigger and applies that runtime's remedy at once, with the canary kept as a safety net for anything else.

| trigger | seen on | remedy |
|---|---|---|
| a second process holds the NPU (`NpuSharing`, `WatchedSharing`) | LiteRT with two processes; Genie with overlapping calls | LiteRT: `StopOtherNpuClients`; Genie: `SerializeCalls` |
| chip at or above 85 °C (`Heat`) | Genie on the 8 Elite (88 of 89 hot changes started above 85 °C) | `CoolDown` (**not yet validated** as a remedy) |

```python
from ndguard import Guard, GuardedClient, GenieCall, SerializeCalls, WatchedSharing, npu_clients

call   = GenieCall(serial, bundle_dir, "genie_config.json", lib_dir)          # one genie-t2t-run per call, prompt pushed as a file
serial_lock = SerializeCalls()
guard  = Guard(None, canary_request, switch=None, call_fn=call, remedy=serial_lock,
               triggers=[(WatchedSharing(lambda: npu_clients(serial)).start(), serial_lock)])   # polls every 2 s
client = GuardedClient(None, guard, call_fn=call, serializer=serial_lock)
```

Why trigger mode: LiteRT changes only about 8 % of calls, so a canary pair often sees nothing and the canary alone switched
late (2nd to 8th check). Watching the trigger itself does not have to wait for a change to show.

---

## Does it make my agent more accurate?

**It stops accuracy from silently dropping; it does not make the model smarter.** Fix A returns the model's own race-free answer,
so wherever the default works, accuracy stays about the same and becomes repeatable. Where the default breaks, the gain is real:

- **Snapdragon 8 Elite:** the default sometimes collapses into bursts of `@` tokens. In one registered run the two default passes
  scored 0.44 and 0.68 on GSM8K, and the two Fix A passes 0.70 and 0.70, with no broken reply. The default spent 1.43× the
  time per correct answer, because broken replies waste whole calls. The default's replies that did not break scored
  0.72 (352 of 486), the same as Fix A: the gain comes from removing broken replies, not from better answers.
- **Snapdragon 8 Gen 3:** no broken replies, but identical passes scored between 0.64 and 0.67, and the same question received
  a right and a wrong answer that both read well. With the fix you get one answer per question, so a benchmark score or an
  A/B comparison means something.
- **Agents:** the replayed runs take the same path (0 of 3,560 steps and 0 of 40 ALFWorld games changed with Fix A), so a
  failure you see once can be reproduced and fixed. With the fix each ALFWorld game takes one repeatable path; whether that path succeeds
  depends on the model. (Our 3B model was too weak to play ALFWorld and solved no game in either setting.)

In short: attach NDGuard and the accuracy you measure is the accuracy you get, every time.

---

## Results

Registered end-to-end runs of NDGuard on Snapdragon development boards (five blocks of 20 agent prompts per run):

| runtime | chip | result |
|---|---|---|
| llama.cpp + fix kit | 8 Gen 3 (Hexagon v75) | three canaries switch by the 2nd check; one canary by the 2nd or 3rd; no prompt varied after any switch; no false alarm in 10 checks on a fixed server |
| llama.cpp + fix kit | 8 Elite (v79) | one and three canaries switch by the 2nd check; no prompt varied after any switch; no false alarm |
| LiteRT (closed), remedy: stop the second NPU process | 8 Gen 3 | switched in every run, no prompt varied afterwards, no false alarm in 30 checks; late (2nd to 8th check), because only about 8 % of calls change there |
| Genie (closed), remedy: one call at a time | 8 Elite | canary: switched at the 1st check in both runs, 1 prompt varied after (the one-process rate), no false alarm in 30 checks |
| Genie, trigger mode (no canary) | 8 Elite | switched at the 2nd check in both runs (it can act only after sharing happened); 1 and 2 prompts varied after: registered reading *partial*; no false alarm in 10 checks |

Unguarded, the default changed 17 to 20 of 20 calls per block on the 8 Gen 3 and 10 to 17 on the 8 Elite once warm.

---

## Install and use

```sh
git clone https://github.com/Shub-amG-upta/ndguard && cd ndguard
pip install .                 # gives the `ndguard` command; no dependencies
python -m ndguard --help
```

You also need a llama.cpp build with the fix kit on the device ([`fixkit/BUILD.md`](fixkit/BUILD.md)). Without it the guard can
still detect changes (`--switch none`), but it has nothing to switch to and says so.

Android device commands must set `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` on every `adb shell` that starts a model, or the
model silently falls back to the CPU. Push prompts as files, not shell arguments.

---

## Test your own device

```sh
python -m ndguard stress run --url http://127.0.0.1:8080 --session D --out out/D.jsonl     # 12 long prompts x 25, about 30 min
python -m ndguard stress analyse out/D.jsonl                                              # holds / varies / late failures
python -m ndguard race-test --default out/D_a.jsonl out/D_b.jsonl --fixed out/C_a.jsonl out/C_b.jsonl
python -m ndguard phone probe|plan|temps SERIAL                                           # Android, read-only adb
python -m ndguard replay <guard run dir>                                                  # re-check a stored guard run
```

The stress protocol uses long prompts (1,400 and 2,500 tokens) back to back until the chip is warm, because short prompts on a
cool chip almost always repeat and hide the problem. The bundled prompts are Llama 3 token ids; pass `--prompts` for another
model family. `phone run` (one- then two-process LiteRT screening) needs LiteRT files that are not in this repository.

---

## Repository layout

```
ndguard/       core.py (decision logic) · guard.py · wrapper.py · proxy.py · client.py · switch.py · verify.py · logs.py
               runtimes.py (Genie / LiteRT triggers and remedies) · stress.py · racetest.py · phone.py · replay.py · report.py · cli.py
fixkit/        0001-ndguard-fix-kit.patch (llama.cpp b11371) · BUILD.md · MANIFEST.sha256
examples/      minimal.py · canary.json
docs/figures/  the charts on this page and make_figures.py, which rebuilds them (standard library only)
tests/         78 tests with a fake server and fake device output (no phone needed)
AI.md          a guide for AI coding agents working on this repository
```

Run the tests with `pip install pytest && python -m pytest tests` (pytest is needed only for the tests; 73 pass; 5 compare with stored research runs and are skipped without them).

---

## Limits

- Tested on Qualcomm Hexagon v73, v75 and v79 (Snapdragon 8 Gen 2, 8 Gen 3, 8 Elite). Apple, Intel, AMD and MediaTek NPUs,
  and the boards' CPUs and GPUs, repeated in our tests and need no guard.
- The fix kit is for llama.cpp b11371; other builds need the patch re-applied and re-tested.
- The guard cannot protect calls made before its first differing check; it reduces the damage, it does not undo it.
- On a phone, an adb shell sees only its own processes, so trigger mode cannot see NPU use by other apps.
- Genie on the 8 Elite still changes some calls when very hot, even one call at a time; `CoolDown` is not yet validated.
- Models and chips we did not test are not covered.

## Where the numbers come from

Every number above is a measured result from a run registered before its first call, reported in the paper below. The run ids
are in the comments of [`docs/figures/make_figures.py`](docs/figures/make_figures.py). Nothing is estimated or simulated.

## Citation and license

If you use NDGuard, the fix kit or the stress protocol in your research, please cite our paper
(GitHub's **"Cite this repository"** button on the right gives the same entry):

> Shubham Gupta, Gagan Adithya Reddy, Aarav Muni, Pranav Gangwal, Aryama V Murthy, Priyesh Shukla.
> *NDGuard: Detecting and Fixing LLM Inference Nondeterminism on Edge NPUs.* 2026.

```bibtex
@misc{gupta2026ndguard,
  title         = {{NDGuard}: Detecting and Fixing {LLM} Inference Nondeterminism on Edge {NPUs}},
  author        = {Gupta, Shubham and Reddy, Gagan Adithya and Muni, Aarav and Gangwal, Pranav and Murthy, Aryama V and Shukla, Priyesh},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AR},
  url           = {https://arxiv.org/abs/XXXX.XXXXX}
}
```

Using NDGuard in a project, product or paper? We would love to hear about it: please
[open an issue](https://github.com/Shub-amG-upta/ndguard/issues/new?title=Using%20NDGuard%20in%3A%20&labels=users)
with a line about what you use it for, and ⭐ [star the repo](https://github.com/Shub-amG-upta/ndguard) so others can find it.

MIT License (see [`LICENSE`](LICENSE)); the fix-kit patch applies to llama.cpp, which is also MIT.

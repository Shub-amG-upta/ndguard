"""ndguard startup-log verifier (phase P2). A server counts as 'on the NPU, with or without the fix' only if its own startup log says so.

Lines read (llama.cpp pinned b11371 + the nd hmx patch; levels -lv 4, the default level prints none of them):
  load_tensors: offloaded N/N layers to GPU        -> every layer offloaded
  HTP0 model buffer size = X MiB                   -> a nonzero NPU buffer
  nd hmxcap: HMX matmuls use K HVX threads (session S, ND_HMX_NHVX=V, ...)   -> the fix's own line; absent = a build WITHOUT the fix
"""
from __future__ import annotations

import re

_OFF = re.compile(r"offloaded (\d+)/(\d+) layers")
_BUF = re.compile(r"HTP0 model buffer size = *([\d.]+) MiB")
_CAP = re.compile(r"nd hmxcap: HMX matmuls use (\d+) HVX threads \(session (\d+), ND_HMX_NHVX=(\d+)")


def check_startup(log: str, want_fix: bool | None = None) -> dict:
    """want_fix True: the fix must be on; False: it must be off; None: only the NPU checks."""
    o, b, c = _OFF.search(log), _BUF.search(log), _CAP.search(log)
    r = {"all_layers": bool(o and o.group(1) == o.group(2)), "npu_buffer_mib": float(b.group(1)) if b else None,
         "build_has_fix": c is not None, "fix_on": bool(c and int(c.group(3)) == 1 and int(c.group(1)) == 1),
         "hmx_threads": int(c.group(1)) if c else None, "session_threads": int(c.group(2)) if c else None}
    why = []
    if not r["all_layers"]:
        why.append("not every layer is offloaded")
    if not (r["npu_buffer_mib"] and r["npu_buffer_mib"] > 0):
        why.append("no nonzero HTP0 model buffer")
    if want_fix is True and not r["fix_on"]:
        why.append("the fix is not on" if r["build_has_fix"] else "this build has no fix (no 'nd hmxcap' line)")
    if want_fix is False and r["fix_on"]:
        why.append("the fix is on but was not requested")
    r["ok"], r["reasons"] = not why, why
    return r

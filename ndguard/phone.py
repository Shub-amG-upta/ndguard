"""ndguard phone screening (phase P4): read-only probe of an Android phone and the plan for its NPU path. Standard library only.

probe / temps / plan run `adb` read-only. `run` (the screening with one and then two LiteRT processes) needs the research repo's LiteRT
runtime and model files; it is delegated to bench.nd_phone_check when this package sits inside that repo, otherwise it says so.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

PROPS = ["ro.soc.manufacturer", "ro.soc.model", "ro.board.platform", "ro.hardware", "ro.product.manufacturer",
         "ro.product.model", "ro.build.version.release", "ro.build.version.sdk"]
NPU_LIB = re.compile(r"neuron|apusys|apu|edgetpu|darwinn|tpu|QnnHtp|hexagon|cdsp", re.I)
MTK = {"MT6989": "Gemma3-1B-IT_q4_ekv1280_mt6989.litertlm", "MT6991": "Gemma3-1B-IT_q4_ekv1280_mt6991.litertlm",
       "MT6993": "Gemma3-1B-IT_q4_ekv1280_mt6993.litertlm"}
TENSOR = {"G5": "Gemma3-1B-IT_q8_ekv1280_Google_Tensor_G5.litertlm", "G6": "Gemma3-1B-IT_q8_ekv1280_Google_Tensor_G6.litertlm"}
MTK_COMPILER_ONLY = {"MT6897", "MT6895", "MT6983", "MT6985"}
QCOM = {"SM8550", "SM8650", "SM8750", "SM8850"}


class PhoneRunUnavailable(RuntimeError):
    pass


def adb(serial: str, *args: str, timeout: float = 120, run: Callable = subprocess.run) -> str:
    return run(["adb", "-s", serial, *args], capture_output=True, text=True, timeout=timeout).stdout


def parse_zones(text: str) -> list[tuple[str, float]]:
    out = []
    for ln in text.splitlines():
        p = ln.split()
        if len(p) == 2 and p[1].lstrip("-").isdigit():
            v = int(p[1])
            out.append((p[0], v / 1000.0 if abs(v) >= 1000 else float(v)))
    return out


def hal_temps(text: str) -> list[tuple[str, float]]:
    """Retail phones often hide /sys/class/thermal from adb; the thermal service still lists the HAL's live readings."""
    out, live = [], False
    for ln in text.splitlines():
        if ln.strip().startswith("Current temperatures from HAL"):
            live = True
            continue
        if live and not ln.startswith(("\t", " ")):
            break
        m = re.search(r"mValue=([-0-9.]+), mType=\d+, mName=([^,]+),", ln) if live else None
        if m:
            out.append((m.group(2), float(m.group(1))))
    return out


def phone_zones(serial: str, run: Callable = subprocess.run) -> list[tuple[str, float]]:
    z = parse_zones(adb(serial, "shell", "for z in /sys/class/thermal/thermal_zone*; do echo $(cat $z/type) $(cat $z/temp); done", run=run))
    return z or hal_temps(adb(serial, "shell", "dumpsys thermalservice", run=run))


def temps(zones: list[tuple[str, float]]) -> dict:
    ok = [(n, t) for n, t in zones if -20.0 < t < 150.0]
    cpu = [t for n, t in ok if re.search(r"cpu|big|mid|little|soc|cluster", n, re.I)]
    npu = [t for n, t in ok if re.search(r"npu|tpu|apu|mdla|vpu", n, re.I)]
    return {"max_c": max((t for _, t in ok), default=None), "cpu_max_c": max(cpu, default=None), "npu_max_c": max(npu, default=None)}


def probe(serial: str, run: Callable = subprocess.run) -> dict:
    props = {k: adb(serial, "shell", "getprop", k, run=run).strip() for k in PROPS}
    df = adb(serial, "shell", "df", "-k", "/data/local/tmp", run=run).strip().splitlines()
    free_mb = int(df[-1].split()[3]) // 1024 if len(df) > 1 and len(df[-1].split()) > 3 and df[-1].split()[3].isdigit() else None
    libs = adb(serial, "shell", "ls /vendor/lib64 /vendor/lib64/hw /system/lib64 2>/dev/null", run=run)
    return {"props": props, "free_mb": free_mb, "zones": phone_zones(serial, run=run),
            "npu_libs": sorted({x for x in libs.split() if NPU_LIB.search(x)})[:60]}


def plan(props: dict) -> dict:
    soc = (props.get("ro.soc.model") or "").upper().replace(" ", "")
    man = (props.get("ro.soc.manufacturer") or props.get("ro.product.manufacturer") or "").lower()
    for k, f in MTK.items():
        if soc.startswith(k):
            return {"vendor": "mediatek", "chip": k, "backend": "npu", "model": f, "note": "Google's published 4-bit build for this chip"}
    if "google" in man or soc.startswith("TENSOR") or soc.startswith("GS"):
        g = next((k for k in TENSOR if k in soc), None)
        if g:
            return {"vendor": "google", "chip": "Tensor " + g, "backend": "google_tensor", "model": TENSOR[g],
                    "note": "Google's published build is 8-bit (q8), the Qualcomm / MediaTek ones 4-bit"}
        return {"vendor": "google", "chip": soc, "backend": None, "model": None, "note": "no published LiteRT NPU model for this Tensor generation (only G5 and G6)"}
    if any(soc.startswith(k) for k in MTK_COMPILER_ONLY):
        return {"vendor": "mediatek", "chip": soc, "backend": None, "model": None,
                "note": "LiteRT's MediaTek compiler lists this chip but Google publishes no Gemma build"}
    if any(soc.startswith(k) for k in QCOM):
        return {"vendor": "qualcomm", "chip": soc, "backend": "npu", "model": None, "note": "Qualcomm: QNN libraries per Hexagon version"}
    return {"vendor": man or "unknown", "chip": soc or "unknown", "backend": None, "model": None, "note": "no LiteRT NPU path known for this chip"}


def run_screening(serial: str, calls: int = 60) -> int:
    """The one-process / two-process screening, delegated to the research repo's checker."""
    for up in Path(__file__).resolve().parents:
        if (up / "bench" / "nd_phone_check.py").exists():
            sys.path.insert(0, str(up))
            from bench import nd_phone_check
            return nd_phone_check.run(serial, calls)
    raise PhoneRunUnavailable("the screening run needs the research repo's LiteRT runtime and model files (bench/nd_phone_check.py); "
                              "probe, temps and plan work without them")

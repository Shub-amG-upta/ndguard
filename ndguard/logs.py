"""ndguard startup-log sources (phase P5): where the guard reads the server's own startup log from."""
from __future__ import annotations

import subprocess
from typing import Callable


def file_log(path: str) -> Callable[[], str]:
    return lambda: open(path, errors="replace").read()


def adb_log(serial: str, path: str, run: Callable = subprocess.run) -> Callable[[], str]:
    return lambda: run(["adb", "-s", serial, "shell", "cat", path], capture_output=True, text=True, timeout=60).stdout

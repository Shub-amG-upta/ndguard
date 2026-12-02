"""ndguard switch adapters (phase P2): restart a llama.cpp server with the fix's environment. Standard library only.

A Switch has restart(env) (stop the server, start it again with env added) and stop(). Adapters take shell-free argument lists or, for adb,
the command strings the Android shell runs; the runner is injectable so tests never start a process.
"""
from __future__ import annotations

import os
import shlex
import subprocess
from typing import Callable, Optional


class Switch:
    def restart(self, env: dict) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError


class ProcessSwitch(Switch):
    """A local llama-server: stop_cmd (optional argv) then Popen(start_cmd) with os.environ + env."""

    def __init__(self, start_cmd: list[str], stop_cmd: Optional[list[str]] = None, cwd: Optional[str] = None,
                 run: Callable = subprocess.run, popen: Callable = subprocess.Popen):
        self.start_cmd, self.stop_cmd, self.cwd, self._run, self._popen = start_cmd, stop_cmd, cwd, run, popen
        self.proc = None

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
            self.proc = None
        elif self.stop_cmd:
            self._run(self.stop_cmd, cwd=self.cwd, check=False)

    def restart(self, env: dict) -> None:
        self.stop()
        self.proc = self._popen(self.start_cmd, cwd=self.cwd, env={**os.environ, **env})


class AdbSwitch(Switch):
    """An Android phone or board over adb: stop_cmd and start_cmd are the strings run in `adb -s <serial> shell`; env is put in front of start_cmd."""

    def __init__(self, serial: str, start_cmd: str, stop_cmd: str, run: Callable = subprocess.run):
        self.serial, self.start_cmd, self.stop_cmd, self._run = serial, start_cmd, stop_cmd, run

    def _adb(self, cmd: str):
        return self._run(["adb", "-s", self.serial, "shell", cmd], check=True)

    def stop(self) -> None:
        self._adb(self.stop_cmd)

    def restart(self, env: dict) -> None:
        self.stop()
        prefix = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
        self._adb(f"{prefix} {self.start_cmd}".strip())

"""ndguard: detect run-to-run nondeterminism of an LLM server on a phone NPU and switch on the fix (stdlib only)."""
__version__ = "0.1.0.dev0"

from .core import Policy, canary_verdict, record  # noqa: E402,F401
from .guard import Guard, NoFixInBuild, SwitchFailed  # noqa: E402,F401
from .logs import adb_log, file_log  # noqa: E402,F401
from .switch import AdbSwitch, ProcessSwitch  # noqa: E402,F401
from .wrapper import GuardedClient  # noqa: E402,F401
from .runtimes import CoolDown, GenieCall, Heat, HostLock, NpuSharing, SerializeCalls, StopOtherNpuClients, WatchedSharing, npu_clients, text_call  # noqa: E402,F401

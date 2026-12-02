"""Minimal use (about 20 lines): an agent whose model server runs on a phone NPU, guarded by ndguard.
Run from tools/ndguard:  python examples/minimal.py http://127.0.0.1:8080 <adb serial> "<server start command>" "<server stop command>" <server log path>"""
import json
import sys

sys.path.insert(0, "..")  # the package sits next to examples/
from ndguard import AdbSwitch, Guard, GuardedClient, adb_log

url, serial, start_cmd, stop_cmd, log_path = sys.argv[1:6]
canary = json.load(open("examples/canary.json"))
guard = Guard(url, canary, AdbSwitch(serial, start_cmd, stop_cmd), startup_log=adb_log(serial, log_path))
client = GuardedClient(url, guard)
for question in ["What does a falling drum level mean?", "What does a rising bed temperature mean?"]:
    reply = client.chat({"prompt": question, "max_tokens": 60})
    print(reply["status"], reply["ndguard"], (reply["reply"] or "")[:80])
print(client.status())

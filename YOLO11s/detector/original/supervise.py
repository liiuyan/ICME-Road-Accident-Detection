"""One named foreground child, detached by launcher; all results are explicit files."""
import argparse
import os
import subprocess
import sys
from common import ROOT, now, write

p = argparse.ArgumentParser()
p.add_argument("--job", required=True)
p.add_argument("command", nargs=argparse.REMAINDER)
a = p.parse_args()
command = a.command[1:] if a.command and a.command[0] == "--" else a.command
assert command
directory = ROOT / "jobs" / a.job
directory.mkdir(parents=True, exist_ok=False)
env = dict(os.environ, PYTHONUNBUFFERED="1", YOLO_CONFIG_DIR=str(ROOT / "environment/ultralytics_settings"),
           YOLO_AUTOINSTALL="false", MPLCONFIGDIR=str(ROOT / "cache/matplotlib"), TMPDIR=str(ROOT / "tmp"),
           OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1")
status = {"job": a.job, "supervisor_pid": os.getpid(), "command": command, "started": now(), "status": "STARTING"}
write(directory / "status.json", status)
with (directory / "stdout.log").open("wb") as log:
    child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT / "implementation", env=env)
    status.update(pid=child.pid, status="RUNNING")
    write(directory / "status.json", status)
    code = child.wait()
status.update(exit_code=code, finished=now(), status="PROCESS_EXITED_SUCCESS" if code == 0 else "FAILED")
write(directory / "status.json", status)
sys.exit(code)

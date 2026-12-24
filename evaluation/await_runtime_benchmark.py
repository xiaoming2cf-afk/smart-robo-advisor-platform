"""Wait for explicit training release and an idle GPU, then benchmark once."""

import json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(r"E:\曜金智投资料\运行记录\terra_runtime_speed")
MARKER = Path(r"E:\曜金智投资料\运行记录\terra_speed_gpu_released.json")
STATUS = RUN / "status.json"
LOG = RUN / "benchmark.log"
RUN.mkdir(parents=True, exist_ok=True)


def put(data):
    temp = STATUS.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(STATUS)


if MARKER.exists():
    put(
        {
            "status": "failed",
            "reason": "pre-existing release marker; inspect before restarting",
        }
    )
    sys.exit(2)
put({"status": "waiting_for_explicit_release"})
while not MARKER.exists():
    time.sleep(30)
try:
    info = json.loads(MARKER.read_text(encoding="utf-8-sig"))
    if info.get("released") is not True:
        raise ValueError("release not confirmed")
    put({"status": "waiting_for_idle_gpu"})
    stable = 0
    while stable < 2:
        try:
            state = (
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=15,
                )
                .strip()
                .splitlines()[0]
                .split(",")
            )
            procs = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
                timeout=15,
            ).strip()
            stable = (
                stable + 1
                if int(state[0].strip()) <= 256
                and int(state[1].strip()) == 0
                and not procs
                else 0
            )
        except Exception:
            stable = 0
        if stable < 2:
            time.sleep(30)
    put({"status": "running", "log": str(LOG)})
    with LOG.open("w", encoding="utf-8") as log:
        p = subprocess.run(
            [
                sys.executable,
                "-u",
                str(ROOT / "evaluation" / "benchmark_runtime_speed.py"),
            ],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    put(
        {
            "status": "completed_pending_review" if p.returncode == 0 else "failed",
            "returncode": p.returncode,
            "log": str(LOG),
        }
    )
except Exception as exc:
    put({"status": "failed", "error": repr(exc)})

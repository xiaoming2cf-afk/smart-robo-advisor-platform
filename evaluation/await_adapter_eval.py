#!/usr/bin/env python3
"""Wait for the trainer's explicit GPU release marker, then run comparison once."""
import json
import subprocess
import sys
import time
from pathlib import Path

MARKER = Path(r'E:\曜金智投资料\运行记录\terra_gpu_released.json')
OUT = Path(r'E:\曜金智投资料\运行记录\terra_seven_comparison.json')
STATUS = Path(r'E:\曜金智投资料\运行记录\terra_seven_status.json')
LOG = Path(r'E:\曜金智投资料\运行记录\terra_seven_comparison.log')
OLD = Path(r'E:\曜金智投资料\模型\微调适配器\qwen35_4b_v2_sft')
SCRIPT = Path(__file__).with_name('compare_v2_adapters.py')

def status(**kwargs):
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(kwargs, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(STATUS)

def main():
    if MARKER.exists():
        status(status='refused_existing_marker', marker=str(MARKER))
        return 2
    status(status='waiting_for_explicit_release', marker=str(MARKER))
    while not MARKER.exists():
        time.sleep(30)
    try:
        marker = json.loads(MARKER.read_text(encoding='utf-8-sig'))
        if marker.get('released') is not True:
            raise ValueError('marker does not confirm GPU release')
        adapter = Path(marker['new_adapter'])
        if not (adapter / 'adapter_model.safetensors').is_file():
            raise FileNotFoundError(str(adapter))
        status(status='running', new_adapter=str(adapter))
        with LOG.open('w', encoding='utf-8') as log:
            completed = subprocess.run([sys.executable, '-u', str(SCRIPT), '--old', str(OLD),
                                        '--new', str(adapter), '--out', str(OUT)],
                                       stdout=log, stderr=subprocess.STDOUT)
        status(status='generated_pending_review' if completed.returncode == 0 else 'evaluation_failed',
               returncode=completed.returncode, evidence=str(OUT), log=str(LOG))
        return completed.returncode
    except Exception as exc:
        status(status='failed', error=repr(exc))
        return 1

if __name__ == '__main__':
    sys.exit(main())

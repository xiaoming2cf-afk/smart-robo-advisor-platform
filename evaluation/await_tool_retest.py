"""Wait for explicit training GPU release, then compare step 120 to new adapter."""
import json, subprocess, sys, time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
run=Path(r'E:\曜金智投资料\运行记录')
marker=run/'terra_retest_gpu_released.json'
status=run/'terra_retest_status.json'
out=run/'terra_retest_comparison.json'
log=run/'terra_retest_comparison.log'
gpu=r'E:\曜金智投资料\环境\gpu_train\Scripts\python.exe'
old=r'E:\曜金智投资料\模型\微调适配器\qwen35_4b_v2_sft_continue_s120\step-000120'
def write(data):
    p=status.with_suffix('.tmp');p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');p.replace(status)
if marker.exists():
    write({'status':'failed','error':'pre-existing release marker requires review'});sys.exit(2)
write({'status':'waiting_for_explicit_release'})
while not marker.exists(): time.sleep(30)
try:
    info=json.loads(marker.read_text(encoding='utf-8-sig'))
    if info.get('released') is not True: raise ValueError('GPU release not confirmed')
    new=Path(info['new_adapter'])
    if not (new/'adapter_model.safetensors').is_file(): raise FileNotFoundError(str(new))
    cmd=[gpu,'-u',str(root/'evaluation'/'tool_compare.py'),'--old',old,'--new',str(new),
         '--old-label','step120','--new-label','specialist','--out',str(out),'--bridge-python',sys.executable]
    write({'status':'running','output':str(out),'log':str(log)})
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.run(cmd,cwd=str(root),stdout=f,stderr=subprocess.STDOUT)
    write({'status':'generated_pending_review' if p.returncode==0 else 'failed','returncode':p.returncode,
           'output':str(out),'log':str(log),'gpu_process_exited':True})
except Exception as exc:
    write({'status':'failed','error':repr(exc)})

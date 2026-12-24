"""Wait for an idle GPU and run the first-call prompt diagnostic once."""
import json,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]; run=Path(r'E:\曜金智投资料\运行记录')
status=run/'terra_unit_prompt_status.json';out=run/'terra_unit_prompt_comparison.json';log=run/'terra_unit_prompt_comparison.log'
base=run/'terra_retest_comparison.json';gpu=r'E:\曜金智投资料\环境\gpu_train\Scripts\python.exe'
def put(value):
    tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(status)
put({'status':'waiting_for_idle_gpu'})
idle=0
while idle<2:
    try:
        v=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15).strip().splitlines()[0].split(',')
        procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=15).strip()
        idle=idle+1 if int(v[0].strip())<=256 and int(v[1].strip())==0 and not procs else 0
    except Exception: idle=0
    if idle<2:time.sleep(30)
try:
    put({'status':'running','output':str(out),'log':str(log)})
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.run([gpu,'-u',str(root/'evaluation'/'unit_prompt_first_call.py'),'--baseline',str(base),'--out',str(out)],cwd=str(root),stdout=f,stderr=subprocess.STDOUT)
    put({'status':'generated_pending_review' if p.returncode==0 else 'failed','returncode':p.returncode,'output':str(out),'log':str(log),'gpu_process_exited':True})
except Exception as exc:put({'status':'failed','error':repr(exc)})

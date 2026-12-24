"""Launch the GPU experiment once, report status after the GPU process exits."""
import json, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
run=Path(r'E:\曜金智投资料\运行记录')
status=run/'terra_tool_compare_status.json'
out=run/'terra_tool_comparison.json'
log=run/'terra_tool_comparison.log'
gpu=r'E:\曜金智投资料\环境\gpu_train\Scripts\python.exe'
old=r'E:\曜金智投资料\模型\微调适配器\qwen35_4b_v2_sft'
new=r'E:\曜金智投资料\模型\微调适配器\qwen35_4b_v2_sft_continue_s120\step-000120'
def write(data):
    p=status.with_suffix('.tmp');p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');p.replace(status)
cmd=[gpu,'-u',str(root/'evaluation'/'tool_compare.py'),'--old',old,'--new',new,'--out',str(out),'--bridge-python',sys.executable]
write({'status':'running','output':str(out),'log':str(log)})
try:
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.run(cmd,cwd=str(root),stdout=f,stderr=subprocess.STDOUT)
    write({'status':'generated_pending_review' if p.returncode==0 else 'failed','returncode':p.returncode,'output':str(out),'log':str(log),'gpu_process_exited':True})
except Exception as exc:
    write({'status':'failed','error':repr(exc),'gpu_process_exited':True})

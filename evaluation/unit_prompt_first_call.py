"""Seven first-stage-only generations with one generic unit instruction added."""
import argparse, hashlib, json, time
from pathlib import Path
import torch
from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration
from peft import PeftModel
from compare_v2_adapters import BASE,digest,write
from tool_compare import TOOLS,parse
import importlib.util

ROOT=Path(__file__).resolve().parents[1]
RULE='提交工具金额参数前统一换算：1元等于100分，1万元等于10000元；金额参数填写整数分。'

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    raw=args.baseline.read_bytes(); baseline=json.loads(raw)
    assert baseline['status']=='generated_pending_review'
    assert baseline['protocol']['tools']==TOOLS
    assert baseline['base_manifest_sha256']==digest(BASE/'manifest.sha256')
    assert baseline['registry_sha256']==digest(ROOT/'backend'/'tools'/'registry.py')
    adapter=Path(baseline['adapters']['specialist']['path'])
    assert digest(adapter/'adapter_model.safetensors')==baseline['adapters']['specialist']['sha256']
    cases=baseline['cases']
    assert [c['case_id'] for c in cases]==['H1','H2','H3','H4','H5','H6','DEV-cash-f47034']
    r={'status':'running','baseline_sha256':hashlib.sha256(raw).hexdigest(),
       'adapter_sha256':digest(adapter/'adapter_model.safetensors'),'base_manifest_sha256':digest(BASE/'manifest.sha256'),
       'script_sha256':digest(Path(__file__)),'registry_sha256':digest(ROOT/'backend'/'tools'/'registry.py'),
       'single_change':RULE,'protocol':'Original seven prompts, same tool schema, NF4/BF16, greedy, 192 first-stage tokens; no execution or additional turns',
       'results':{}}
    write(args.out,r)
    spec=importlib.util.spec_from_file_location('sft',ROOT/'training'/'real_gpu_sft.py');sft=importlib.util.module_from_spec(spec);spec.loader.exec_module(sft)
    r['fla']=sft.maybe_enable_fla_triton_kernel()
    tok=AutoTokenizer.from_pretrained(str(BASE),trust_remote_code=False)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    m=Qwen3_5ForConditionalGeneration.from_pretrained(str(BASE),quantization_config=q,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False,trust_remote_code=False)
    m=PeftModel.from_pretrained(m,str(adapter),adapter_name='specialist',is_trainable=False)
    m.eval();m.config.use_cache=True
    if hasattr(m.config,'text_config'):m.config.text_config.use_cache=True
    for c in cases:
        msgs=[{'role':'system','content':c['system_prompt']+'\n'+RULE},{'role':'user','content':c['user_prompt']}]
        prompt=tok.apply_chat_template(msgs,tools=TOOLS,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=tok(prompt,return_tensors='pt',add_special_tokens=False).to('cuda');start=time.perf_counter()
        with torch.no_grad(): out=m.generate(**inputs,max_new_tokens=192,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
        ids=out[0][inputs['input_ids'].shape[1]:];text=tok.decode(ids,skip_special_tokens=True).strip()
        row={'raw':text,'new_tokens':len(ids),'ended_with_eos':bool(len(ids) and ids[-1].item()==tok.eos_token_id),
             'elapsed_ms':round((time.perf_counter()-start)*1000,1),'prompt_sha256':hashlib.sha256(prompt.encode('utf-8')).hexdigest()}
        if '<tool_call>' in text:
            try: row['tool_name'],row['arguments']=parse(text)
            except Exception as exc: row['protocol_error']=str(exc)
        else: row['no_tool_call']=True
        r['results'][c['case_id']]=row;write(args.out,r);print(c['case_id'],row.get('tool_name'),row.get('protocol_error'),flush=True)
    r['status']='generated_pending_review';write(args.out,r)

if __name__=='__main__':main()

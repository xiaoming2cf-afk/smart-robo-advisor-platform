"""Paired Qwen tool-use experiment. Evidence contains case text; keep local."""
import argparse, hashlib, importlib.util, json, os, re, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'evaluation'))
from compare_v2_adapters import BASE, digest, write

FIELDS = {
    'calculate_cash_gap': {'cash_fen':'integer','deposit_fen':'integer','deposit_maturity_months':'integer',
        'deposit_early_withdrawable':'boolean','emergency_reserve_fen':'integer','reserve_included_in_cash':'boolean',
        'payment_fen':'integer','payment_months':'integer'},
    'estimate_redemption': {'target_net_fen':'integer','fee_bps':'integer'},
    'preview_trade_cost': {'notional_fen':'integer','fee_bps':'integer','slippage_bps':'integer'},
}
DESCS = {
    'calculate_cash_gap':'按分计算指定付款月的缺口和结余；cash_fen 包括到账现金，reserve_included_in_cash 表示备用金包含在现金中；仅当定存到期或允许提前支取时计入。',
    'estimate_redemption':'按目标净到账金额和费率估算基金赎回毛额及费用；不检查基金市值上限。',
    'preview_trade_cost':'根据赎回毛额和费率计算费用；不计算未来市场变化。无滑点时 slippage_bps 为 0。',
}
TOOLS = [{'type':'function','function':{'name':name,'description':DESCS[name],
          'parameters':{'type':'object','properties':{key:{'type':typ,'description':('金额单位分' if key.endswith('_fen') else '费率单位bp' if key.endswith('_bps') else '月数' if key.endswith('_months') else key)} for key,typ in fields.items()},
                        'required':list(fields)}}} for name,fields in FIELDS.items()]
CALL = re.compile(r'<tool_call>\s*<function=([A-Za-z_][A-Za-z0-9_]*)>\s*(.*?)\s*</function>\s*</tool_call>',re.S)
PARAM = re.compile(r'<parameter=([A-Za-z_][A-Za-z0-9_]*)>\s*(.*?)\s*</parameter>',re.S)

def parse(text):
    calls=CALL.findall(text)
    if len(calls)!=1 or text.count('<tool_call>')!=1 or text.count('</tool_call>')!=1:
        raise ValueError('expected exactly one complete XML tool call')
    name, body=calls[0]
    if name not in FIELDS: raise ValueError('unknown tool '+name)
    pairs=PARAM.findall(body)
    if PARAM.sub('',body).strip(): raise ValueError('invalid parameter XML')
    if len(set(k for k,_ in pairs))!=len(pairs): raise ValueError('duplicate parameter')
    raw=dict(pairs)
    if set(raw)!=set(FIELDS[name]): raise ValueError('required or unexpected parameters: '+str(sorted(raw)))
    args={}
    for k,typ in FIELDS[name].items():
        v=raw[k].strip()
        if typ=='integer':
            if not re.fullmatch(r'\d+',v): raise ValueError('invalid non-negative integer '+k)
            args[k]=int(v)
        else:
            if v.lower() not in ('true','false'): raise ValueError('invalid boolean '+k)
            args[k]=v.lower()=='true'
    if 'fee_bps' in args and args['fee_bps']>=10000: raise ValueError('fee must be below 10000 bp')
    return name,args

def bridge(name,args,python):
    env=dict(os.environ,PYTHONIOENCODING='utf-8')
    p=subprocess.run([python,str(ROOT/'evaluation'/'tool_compare_bridge.py')],input=json.dumps({'name':name,'arguments':args},ensure_ascii=False),
                     capture_output=True,text=True,encoding='utf-8',env=env,cwd=str(ROOT),timeout=60)
    if p.returncode: return {'status':'bridge_error','stderr':p.stderr,'exit_code':p.returncode}
    try: return json.loads(p.stdout)
    except ValueError: return {'status':'bridge_error','stdout':p.stdout,'stderr':p.stderr}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--old',type=Path,required=True); ap.add_argument('--new',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True); ap.add_argument('--bridge-python',required=True)
    ap.add_argument('--old-label',default='step60'); ap.add_argument('--new-label',default='step120')
    ap.add_argument('--prepare',action='store_true'); a=ap.parse_args()
    if a.old_label == a.new_label or not all(re.fullmatch(r'[A-Za-z0-9_]+', v) for v in (a.old_label,a.new_label)):
        ap.error('labels must be distinct and use only letters, digits and underscores')
    spec=importlib.util.spec_from_file_location('sft',ROOT/'training'/'real_gpu_sft.py')
    src=importlib.util.module_from_spec(spec); spec.loader.exec_module(src)
    ids=['H1','H2','H3','H4','H5','H6','DEV-cash-f47034']
    cases={c['case_id']:c for c in src._build_p4_paired_cases(ROOT) if c['case_id'] in ids}
    assert list(cases)==ids
    report={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'prepared',
            'protocol':{'case_source':str(ROOT/'training'/'real_gpu_sft.py'),'case_ids':ids,'tools':TOOLS,
                        'engine':'hf_peft_nf4','compute':'bf16','decoding':'greedy',
                        'tool_phase_max_new_tokens':192,'max_tool_calls':3,'final_phase_max_new_tokens':128,
                        'thinking':False,'blind_test_read':False,
                        'note':'Tool schema changes system context; per-stage budgets differ from no-tool 128-token total.'},
            'base_manifest_sha256':digest(BASE/'manifest.sha256'),
            'registry_sha256':digest(ROOT/'backend'/'tools'/'registry.py'),
            'runner_sha256':digest(Path(__file__)),
            'adapters':{name:{'path':str(p),'sha256':digest(p/'adapter_model.safetensors')} for name,p in [(a.old_label,a.old),(a.new_label,a.new)]},
            'cases':list(cases.values()),'results':{}}
    write(a.out,report)
    if a.prepare:
        print('prepared',flush=True);return
    import torch
    from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration
    from peft import PeftModel
    report['fla']=src.maybe_enable_fla_triton_kernel()
    tok=AutoTokenizer.from_pretrained(str(BASE),trust_remote_code=False)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    m=Qwen3_5ForConditionalGeneration.from_pretrained(str(BASE),quantization_config=quant,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False,trust_remote_code=False)
    m=PeftModel.from_pretrained(m,str(a.old),adapter_name=a.old_label,is_trainable=False)
    m.load_adapter(str(a.new),adapter_name=a.new_label,is_trainable=False)
    m.eval();m.config.use_cache=True
    if hasattr(m.config,'text_config'):m.config.text_config.use_cache=True
    report['status']='running';write(a.out,report)
    for cid in ids:
      report['results'][cid]={}
      for arm in (a.old_label,a.new_label):
        m.set_adapter(arm); c=cases[cid]
        messages=[{'role':'system','content':c['system_prompt']},{'role':'user','content':c['user_prompt']}]
        trace=[]; final=None
        for round_no in range(4):
          allowed=round_no<3
          prompt=tok.apply_chat_template(messages,tools=TOOLS if allowed else None,tokenize=False,add_generation_prompt=True,enable_thinking=False)
          inp=tok(prompt,return_tensors='pt',add_special_tokens=False).to('cuda'); start=time.perf_counter()
          with torch.no_grad(): out=m.generate(**inp,max_new_tokens=192 if allowed else 128,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
          toks=out[0][inp['input_ids'].shape[1]:]; raw=tok.decode(toks,skip_special_tokens=True).strip()
          stage={'raw':raw,'new_tokens':len(toks),'ended_with_eos':bool(len(toks) and toks[-1].item()==tok.eos_token_id),
                 'elapsed_ms':round((time.perf_counter()-start)*1000,1),'tool_allowed':allowed}
          trace.append(stage)
          if '<tool_call>' not in raw:
              final=raw;break
          if not allowed: stage['protocol_error']='tool call after limit';break
          try:
              name,args=parse(raw);stage['tool_name']=name;stage['arguments']=args
              receipt=bridge(name,args,a.bridge_python);stage['receipt']=receipt
          except Exception as exc:
              stage['protocol_error']=str(exc);break
          messages.append({'role':'assistant','content':raw})
          messages.append({'role':'tool','content':json.dumps(receipt,ensure_ascii=False)})
        report['results'][cid][arm]={'trace':trace,'final':final}
        write(a.out,report)
        print(cid,arm,'stages',len(trace),'calls',sum('receipt' in s for s in trace),'final',bool(final),flush=True)
    report['status']='generated_pending_review';write(a.out,report)

if __name__=='__main__':main()

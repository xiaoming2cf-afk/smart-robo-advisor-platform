"""One fixed-weight HF loss and generation comparison on independent frozen cases."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT/"evaluation"))
import real_gpu_sft as sft
from continue_t058 import atomic_json,read_json,verify_manifest
from train_tool_specialization import encode
from compare_agent_capabilities import grade as base_grade
from compare_tool_specialization import generate


def strict_grade(ref,result):
    original=base_grade(ref,result)
    text=result["raw"]
    missing=[check["fact"] for check in ref["facts"] if not re.search(check["pattern"],text,re.I)]
    violations=[]
    for pattern in ref["forbidden_patterns"]:
        for match in re.finditer(pattern,text,re.I):
            prior=text[max(0,match.start()-5):match.start()]
            if not re.search(r"不|未|禁止|无法|不能|不可",prior):violations.append(pattern)
    return {**original,"fact_pass":not missing,"missing_facts":missing,"forbidden_matches":violations,
            "pass":bool(original["pass"] and not missing and not violations)}


def execute(model,tok,cases,budget):
    histories=[[r["messages"][0]] for r in cases];outputs=[[] for _ in cases]
    for i in range(max(len(r["evaluation_turns"]) for r in cases)):
        active=[j for j,r in enumerate(cases) if i<len(r["evaluation_turns"])]
        prompts=[]
        for j in active:
            t=cases[j]["evaluation_turns"][i];histories[j].append({"role":"user","content":t["prompt"]})
            prompts.append(tok.apply_chat_template(histories[j],tokenize=False,add_generation_prompt=True,enable_thinking=False))
        start=time.perf_counter();answers=generate(model,tok,prompts,budget);elapsed=round(time.perf_counter()-start,3)
        for j,answer in zip(active,answers,strict=True):
            histories[j].append({"role":"assistant","content":answer["raw"]})
            outputs[j].append({**answer,"batch_elapsed_seconds":elapsed,"checks":strict_grade(cases[j]["evaluation_turns"][i],answer)})
    return [{"turns":turns,"family_pass":all(t["checks"]["pass"] for t in turns)} for turns in outputs]


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--baseline",type=Path,required=True);p.add_argument("--candidate",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--budget",type=int,default=128);p.add_argument("--batch-size",type=int,default=4);a=p.parse_args()
    from peft import PeftModel
    import torch
    from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration
    path=a.data/"strict_holdout.jsonl";manifest=read_json(a.data/"manifest.json")
    assert manifest["sha256"]==sft.sha256_file(path) and manifest["status"]=="frozen_never_trained"
    verify_manifest(a.baseline);verify_manifest(a.candidate);cases=sft.load_dataset_jsonl(path)
    report={"status":"running","protocol":{"engine":"same local Qwen3.5-4B NF4 double quant BF16 HF/Peft","decoding":"greedy","max_new_tokens":a.budget,"batch_size":a.batch_size,"tools_available":False,"previous_answers_live":True,
            "loss":"assistant-only token-weighted CE on gold dialogues using inference-quantized engine for both fixed adapters",
            "grade":"concept groups, affirmative forbidden claims, predeclared factual regex and EOS; manual semantic review separately"},"manifest_sha256":sft.sha256_file(a.data/"manifest.json"),"baseline_sha256":sft.sha256_file(a.baseline/"adapter_model.safetensors"),"candidate_sha256":sft.sha256_file(a.candidate/"adapter_model.safetensors"),
            "cases":[{k:r[k] for k in ("sampleId","task","role")} for r in cases],"losses":{},"results":{}}
    atomic_json(a.out,report);print(f"[LOAD] {sft.maybe_enable_fla_triton_kernel()}",flush=True)
    tok=AutoTokenizer.from_pretrained(str(sft.DEFAULT_BASE_MODEL_DIR),local_files_only=True,trust_remote_code=False)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    encoded=[encode(r,tok) for r in cases];tok.padding_side="left"
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(str(sft.DEFAULT_BASE_MODEL_DIR),quantization_config=quant,device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa",use_kernels=False,local_files_only=True)
    model=PeftModel.from_pretrained(model,str(a.baseline),adapter_name="step120",is_trainable=False);model.load_adapter(str(a.candidate),adapter_name="step220",is_trainable=False)
    for arm in ("step120","step220"):
        model.set_adapter(arm);report["losses"][arm]=sft.evaluate_dev_loss(model,encoded);atomic_json(a.out,report);print(f"[LOSS] {arm} {report['losses'][arm]}",flush=True)
    model.eval();model.config.use_cache=True;model.config.text_config.use_cache=True
    for offset in range(0,len(cases),a.batch_size):
        batch=cases[offset:offset+a.batch_size]
        for arm in ("step120","step220"):
            model.set_adapter(arm)
            for row,result in zip(batch,execute(model,tok,batch,a.budget),strict=True):
                report["results"].setdefault(row["sampleId"],{})[arm]=result;print(f"[CASE] {row['sampleId']} {arm} pass={result['family_pass']}",flush=True)
            atomic_json(a.out,report)
    report["status"]="complete";report["summary"]={}
    for arm in ("step120","step220"):
        per={}
        for task in sorted({r["task"] for r in cases}):
            selected=[r for r in cases if r["task"]==task];per[task]={"families":len(selected),"passed":sum(report["results"][r["sampleId"]][arm]["family_pass"] for r in selected)}
        report["summary"][arm]={"families":len(cases),"passed":sum(x["passed"] for x in per.values()),"by_direction":per,"eos_turns":sum(t["eos"] for outcome in report["results"].values() for t in outcome[arm]["turns"])}
    atomic_json(a.out,report);print(json.dumps(report["summary"],ensure_ascii=False),flush=True)


if __name__=="__main__":main()

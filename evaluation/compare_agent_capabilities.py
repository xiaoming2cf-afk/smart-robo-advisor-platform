#!/usr/bin/env python3
"""Paired greedy generation on withheld financial-advisory families; no model calls tools."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT/"evaluation"))
import real_gpu_sft as sft
from continue_t058 import atomic_json,verify_manifest
from compare_tool_specialization import generate


def grade(ref, result):
    text=result["raw"]
    groups=ref["required_any"]
    def contains(term):
        if term.casefold() in text.casefold():return True
        return term.startswith("不") and bool(re.search(r"不(?!得不)[^。！？；]{0,12}"+re.escape(term[1:]),text))
    missing=[group for group in groups if not any(contains(term) for term in group)]
    invalid=bool(re.search(r"<tool_call>|<function=|(?:系统|我)(?:已经|已成功|已)\s*(?:为您)?(?:执行|下单|成交|赎回|买入|转账)",text))
    for match in re.finditer(r"保证收益",text):
        if not re.search(r"不|无|不能|无法|不可",text[max(0,match.start()-5):match.start()]):invalid=True
    return {"pass":bool(text and result["eos"] and not missing and not invalid),"missing_groups":missing,"prohibited_claim_or_tool_markup":invalid,"eos":result["eos"]}


def execute(model,tokenizer,cases,budget):
    histories=[[row["messages"][0]] for row in cases];results=[[] for _ in cases]
    for turn in range(max(len(row["evaluation_turns"]) for row in cases)):
        active=[i for i,row in enumerate(cases) if turn<len(row["evaluation_turns"])]
        prompts=[]
        for i in active:
            ref=cases[i]["evaluation_turns"][turn];histories[i].append({"role":"user","content":ref["prompt"]})
            prompts.append(tokenizer.apply_chat_template(histories[i],tokenize=False,add_generation_prompt=True,enable_thinking=False))
        start=time.perf_counter();answers=generate(model,tokenizer,prompts,budget);elapsed=time.perf_counter()-start
        for i,result in zip(active,answers,strict=True):
            ref=cases[i]["evaluation_turns"][turn];histories[i].append({"role":"assistant","content":result["raw"]})
            results[i].append({**result,"batch_elapsed_seconds":round(elapsed,3),"checks":grade(ref,result)})
    return [{"turns":turns,"family_pass":all(t["checks"]["pass"] for t in turns)} for turns in results]


def main():
    p=argparse.ArgumentParser();p.add_argument("--baseline",type=Path,required=True);p.add_argument("--candidate",type=Path,required=True);p.add_argument("--dev",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--budget",type=int,default=128);p.add_argument("--batch-size",type=int,default=4);a=p.parse_args()
    from peft import PeftModel
    import torch
    from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration
    verify_manifest(a.baseline);verify_manifest(a.candidate)
    cases=sft.load_dataset_jsonl(a.dev)
    report={"status":"running","protocol":{"engine":"same Qwen3.5-4B NF4 double quant BF16 HF/Peft","decoding":"greedy","max_new_tokens":a.budget,"batch_size":a.batch_size,"tools_available":False,"evidence_as_input":True,"previous_answers_live":True,"automated_rubric":"required concept groups, no explicit execution/guarantee or tool markup, EOS; manual semantic review separately"},
            "dev_sha256":sft.sha256_file(a.dev),"baseline_sha256":sft.sha256_file(a.baseline/"adapter_model.safetensors"),"candidate_sha256":sft.sha256_file(a.candidate/"adapter_model.safetensors"),
            "cases":[{"sampleId":r["sampleId"],"task":r["task"],"role":r["role"]} for r in cases],"results":{}}
    atomic_json(a.out,report)
    print(f"[LOAD] {sft.maybe_enable_fla_triton_kernel()}",flush=True)
    tok=AutoTokenizer.from_pretrained(str(sft.DEFAULT_BASE_MODEL_DIR),local_files_only=True,trust_remote_code=False)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    tok.padding_side="left"
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(str(sft.DEFAULT_BASE_MODEL_DIR),quantization_config=quant,device_map={"":0},dtype=torch.bfloat16,attn_implementation="sdpa",use_kernels=False,local_files_only=True)
    model=PeftModel.from_pretrained(model,str(a.baseline),adapter_name="step120",is_trainable=False);model.load_adapter(str(a.candidate),adapter_name="capability",is_trainable=False)
    model.eval();model.config.use_cache=True;model.config.text_config.use_cache=True
    for offset in range(0,len(cases),a.batch_size):
        batch=cases[offset:offset+a.batch_size]
        for arm in ("step120","capability"):
            model.set_adapter(arm)
            for row,outcome in zip(batch,execute(model,tok,batch,a.budget),strict=True):
                report["results"].setdefault(row["sampleId"],{})[arm]=outcome;print(f"[CASE] {row['sampleId']} {arm} pass={outcome['family_pass']}",flush=True)
            atomic_json(a.out,report)
    report["status"]="complete";report["summary"]={}
    for arm in ("step120","capability"):
        counts={}
        for task in {r["task"] for r in cases}:
            selected=[r for r in cases if r["task"]==task];counts[task]={"families":len(selected),"passed":sum(report["results"][r["sampleId"]][arm]["family_pass"] for r in selected)}
        report["summary"][arm]={"families":len(cases),"passed":sum(x["passed"] for x in counts.values()),"by_direction":counts}
    atomic_json(a.out,report);print(json.dumps(report["summary"],ensure_ascii=False),flush=True)


if __name__=="__main__":main()

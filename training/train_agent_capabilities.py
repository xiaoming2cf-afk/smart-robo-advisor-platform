#!/usr/bin/env python3
"""Independent step-120 continuation on the five advisory capabilities."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import real_gpu_sft as sft
from continue_t058 import ORIGINAL_TRAIN, REPAIRED_TRAIN, atomic_json, ordered_v2, read_json, save, verify_manifest
from train_tool_specialization import SOURCE, SOURCE_SHA, SOURCE_MANIFEST_SHA, SOURCE_STEP, STARTER_RUN, encode, evaluate

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261228
MILESTONES = (145, 170, 195, 220)
EVAL_STEPS = (120, 170, 195, 220)


def plan_curriculum(data):
    original, legacy_eval = ordered_v2(sft.load_dataset_jsonl(ORIGINAL_TRAIN))
    repaired = {row["original_sample_id"]:row for row in sft.load_dataset_jsonl(REPAIRED_TRAIN)}
    history = read_json(STARTER_RUN/"sample_plan.json")
    assert sft.sha256_file(ORIGINAL_TRAIN)==history["original_sha256"] and sft.sha256_file(REPAIRED_TRAIN)==history["repaired_sha256"]
    excluded = {row["sampleId"] for row in original[:60]} | {row["original_sample_id"] for row in history["training_rows"]}
    heldout_families = {row["familyId"] for row in legacy_eval}
    def view(row):return dict(row,sampleId=row["sample_id"],familyId=row["family_id"])
    previous=[view(repaired[row["sampleId"]]) for row in legacy_eval]
    replay=[view(row) for row in repaired.values() if row["original_sample_id"] not in excluded and row["family_id"] not in heldout_families]
    rng=random.Random(SEED);rng.shuffle(replay)
    new=sft.load_dataset_jsonl(data/"train.jsonl")
    assert len(new)==80 and all(n==16 for n in Counter(r["task"] for r in new).values())
    assert len(Counter(r["task"] for r in new))==5 and set(Counter(r["role"] for r in new).values())=={16}
    tasks=sorted({row["task"] for row in replay}); used_families=set(); selected=[]
    for block in range(4):
        batch=[("specialization",row) for row in new[block*20:(block+1)*20]]
        for i in range(5):
            task=tasks[(block*5+i)%len(tasks)]
            row=next(row for row in replay if row["task"]==task and row["familyId"] not in used_families)
            used_families.add(row["familyId"]);batch.append(("retention",row))
        rng.shuffle(batch);selected+=batch
    assert len({r["familyId"] for _,r in selected})==100
    heldout=sft.load_dataset_jsonl(data/"loss_dev.jsonl")
    behavior=sft.load_dataset_jsonl(data/"behavior.jsonl")
    assert not {r["familyId"] for _,r in selected}&{r["familyId"] for r in previous+heldout+behavior}
    entries=[{"step":SOURCE_STEP+i,"track":track,"sampleId":r["sampleId"],"familyId":r["familyId"],"task":r["task"],"role":r.get("role")} for i,(track,r) in enumerate(selected,1)]
    plan={"source_step":SOURCE_STEP,"source_adapter_sha256":SOURCE_SHA,"source_manifest_sha256":SOURCE_MANIFEST_SHA,"seed":SEED,
          "manifest_sha256":sft.sha256_file(data/"manifest.json"),"entries":entries,"legacy_holdout":[r["sampleId"] for r in previous],
          "new_loss_families":[r["familyId"] for r in heldout],"behavior_families":[r["familyId"] for r in behavior]}
    return plan,[r for _,r in selected],{"specialization":heldout,"previous_repaired":previous},behavior


def prepare(args):
    manifest=read_json(args.data/"manifest.json")
    for name,info in manifest["files"].items():
        assert sft.sha256_file(args.data/f"{name}.jsonl")==info["sha256"]
    plan,selected,sets,behavior=plan_curriculum(args.data)
    if args.prepare:
        sys.path.insert(0,str(ROOT/"evaluation"))
        from check_tool_specialization_v2_context import LocalTokenizer
        tokenizer=LocalTokenizer()
    else:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(str(sft.DEFAULT_BASE_MODEL_DIR),local_files_only=True,trust_remote_code=False)
    encoded=[encode(row,tokenizer) for row in selected]
    sets={name:[encode(row,tokenizer) for row in data] for name,data in sets.items()}
    plan_path=args.run_dir/"plan.json"
    if plan_path.exists() and read_json(plan_path)!=plan:raise RuntimeError("Run already contains another plan")
    atomic_json(plan_path,plan);digest=sft.sha256_file(plan_path)
    result={"plan_sha256":digest,"max_selected_tokens":max(r["seq_len"] for r in encoded),"max_behavior_tokens":max(encode(r,tokenizer)["seq_len"] for r in behavior),
            "training_tracks":dict(Counter(x["track"] for x in plan["entries"])),"new_tasks":dict(Counter(x["task"] for x in plan["entries"] if x["track"]=="specialization"))}
    atomic_json(args.run_dir/"preflight.json",result);print(f"[PLAN] {json.dumps(result,ensure_ascii=False)}",flush=True)
    return plan,digest,encoded,sets


def train(args,plan,digest,rows,sets):
    import torch
    names=verify_manifest(args.resume_from);state=read_json(args.resume_from/"trainer_state.json");start=int(state["global_step"])
    if start==SOURCE_STEP:
        assert sft.sha256_file(args.resume_from/"adapter_model.safetensors")==SOURCE_SHA and sft.sha256_file(args.resume_from/"adapter_manifest.sha256")==SOURCE_MANIFEST_SHA
    elif state.get("plan_sha256")!=digest:raise RuntimeError("Checkpoint plan mismatch")
    assert SOURCE_STEP<=start<args.target_step and "rng.pt" in names
    print(f"[LOAD] pid={os.getpid()} source_step={start}",flush=True)
    model,_,info=sft.load_qwen35_qlora(sft.DEFAULT_BASE_MODEL_DIR,load_adapter_path=args.resume_from)
    assert info["fla_triton_patch"]["enabled"]
    snapshot=sft.snapshot_trainable_params(model); optimizer=sft.build_optimizer(model,lr=1e-5)
    optimizer.load_state_dict(torch.load(args.resume_from/"optimizer.pt",map_location="cpu",weights_only=True))
    trainable=[x for x in model.parameters() if x.requires_grad]
    assert len(optimizer.state)==len(trainable) and {int(v["step"]) for v in optimizer.state.values()}=={start}
    rng=torch.load(args.resume_from/"rng.pt",map_location="cpu",weights_only=True)
    baseline=evaluate(model,sets,SOURCE_STEP,args.run_dir) if start==SOURCE_STEP else read_json(args.run_dir/"loss-step-000120.json")
    torch.set_rng_state(rng["cpu"]);torch.cuda.set_rng_state(rng["cuda"])
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();model.train()
    print(f"[RESTORED] optimizer={len(optimizer.state)} states step={start} RNG CPU/CUDA",flush=True)
    stopped=None;checkpoint=None
    for step in range(start+1,args.target_step+1):
        index=step-SOURCE_STEP-1;row=rows[index];tick=time.perf_counter()
        lr=(1e-5+5e-6*(index+1)/8) if index<8 else (8e-6+7e-6*(100-index)/(100-8))
        for group in optimizer.param_groups:group["lr"]=lr
        optimizer.zero_grad(set_to_none=True)
        inputs=[torch.tensor([row[k]],device="cuda",dtype=torch.long) for k in ("input_ids","attention_mask","labels")]
        loss,count=sft.compute_supervised_only_loss(model,*inputs);value=float(loss.item());assert math.isfinite(value)
        loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True).item());optimizer.step();optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();del loss,inputs
        record={**plan["entries"][index],"loss":round(value,6),"grad_norm":round(norm,6),"lr":lr,"sequence_tokens":row["seq_len"],"supervised_tokens":count,"seconds":round(time.perf_counter()-tick,3)}
        with (args.run_dir/"steps.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(record,ensure_ascii=False)+"\n")
        print(f"[STEP] {step}/{args.target_step} {record['track']} {record['task']} loss={value:.5f} sec={record['seconds']}",flush=True)
        if step in MILESTONES:
            checkpoint=save(model,optimizer,step,args,{"plan_sha256":digest,"source_step":start,"base_revision":sft.LOCKED_REVISION,"learning_rate":lr,"capability_curriculum":True})
            atomic_json(args.run_dir/"latest_checkpoint.json",checkpoint);print(f"[SAVED] {json.dumps(checkpoint,ensure_ascii=False)}",flush=True)
        if step in EVAL_STEPS:
            metrics=evaluate(model,sets,step,args.run_dir)["metrics"]
            old=baseline["metrics"]["previous_repaired"]["mean_loss"];current=metrics["previous_repaired"]["mean_loss"]
            threshold=.055 if step==170 else .035
            if step<args.target_step and current-old>threshold:
                stopped={"step":step,"baseline":old,"observed":current,"reason":"legacy retention loss exceeds prespecified absolute threshold"};break
    atomic_json(args.run_dir/"training_result.json",{"status":"completed" if stopped is None else "early_stopped","final_checkpoint":checkpoint,"start_step":start,"last_step":step,"optimizer_steps_this_process":step-start,"early_stop":stopped,"plan_sha256":digest,
        "peak_gpu_allocated_mib":round(torch.cuda.max_memory_allocated()/2**20,1),"parameter_delta_from_process_start":sft.compute_param_delta(snapshot,model),"evaluation_files":sorted(p.name for p in args.run_dir.glob("loss-step-*.json"))})


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--run-dir",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--prepare",action="store_true");p.add_argument("--resume-from",type=Path,default=SOURCE);p.add_argument("--target-step",type=int,choices=MILESTONES,default=220);a=p.parse_args()
    a.run_dir.mkdir(parents=True,exist_ok=True)
    payload=prepare(a)
    if not a.prepare:a.output_dir.mkdir(parents=True,exist_ok=True);train(a,*payload)


if __name__=="__main__":main()

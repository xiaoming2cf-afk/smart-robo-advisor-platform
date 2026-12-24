"""Create a safe aggregate of the distinct strict holdout without rewriting the earlier scores."""

import argparse
from collections import Counter
import json
from datetime import datetime
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    report=load(a.run/"comparison.json");status=load(a.run/"process.json");manifest=load(a.run/"manifest.json");audit=load(a.run/"audit.json")
    assert status["stage"]=="gpu_released" and status["exit_code"]==0 and report["status"]=="complete"
    assert len(report["results"])==manifest["families"]==13
    arms={};cases=[row["sampleId"] for row in report["cases"]];batch=report["protocol"]["batch_size"]
    for arm in ("step120","step220"):
        counts=Counter();per_case={};batches=[]
        for key,outcomes in report["results"].items():
            case=outcomes[arm];checks=[]
            for t in case["turns"]:
                c=t["checks"];checks.append(c)
                counts["assistant_turns"]+=1;counts["eos"]+=bool(t["eos"]);counts["strict_turn_passes"]+=bool(c["pass"])
                counts["turns_missing_concept_groups"]+=bool(c["missing_groups"]);counts["turns_missing_facts"]+=bool(c["missing_facts"]);counts["turns_with_forbidden_matches"]+=bool(c["forbidden_matches"]);counts["generated_tokens"]+=t["tokens"]
            per_case[key]={"family_pass":case["family_pass"],"turn_checks":checks}
        for offset in range(0,len(cases),batch):
            turns=[report["results"][key][arm]["turns"] for key in cases[offset:offset+batch]]
            for i in range(max(map(len,turns))):
                active=[t[i] for t in turns if i<len(t)];seconds={t["batch_elapsed_seconds"] for t in active};assert len(seconds)==1
                batches.append({"batch":offset//batch+1,"turn":i+1,"active":len(active),"tokens":sum(t["tokens"] for t in active),"elapsed_seconds":seconds.pop()})
        arms[arm]={**dict(counts),"truncated_or_non_eos_turns":counts["assistant_turns"]-counts["eos"],"mean_tokens_per_turn":round(counts["generated_tokens"]/counts["assistant_turns"],3),
                   "generation_batches":len(batches),"generation_seconds_sum":round(sum(b["elapsed_seconds"] for b in batches),3),"family_score":report["summary"][arm],"per_case":per_case}
    losses=report["losses"];before=losses["step120"];after=losses["step220"]
    assert before["total_supervised_tokens"]==after["total_supervised_tokens"]
    result={"status":"strict_holdout_complete","no_training":True,"manifest":manifest,"cpu_audit":audit,
            "adapter_sha256":{"step120":report["baseline_sha256"],"step220":report["candidate_sha256"]},
            "protocol":report["protocol"],"losses":losses,"loss_change":after["mean_loss"]-before["mean_loss"],
            "loss_percent_change":round((after["mean_loss"]/before["mean_loss"]-1)*100,2),
            "loss_change_per_task":{task:round(after["per_task_loss"][task]-value,4) for task,value in before["per_task_loss"].items()},
            "paired_generation":arms,"elapsed_seconds_to_release":round((datetime.fromisoformat(status["finished_at"])-datetime.fromisoformat(status["started_at"])).total_seconds(),3),
            "manual_semantic_review":"separately recorded; automated scores above retain frozen rubric"}
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("status","loss_percent_change","loss_change_per_task","elapsed_seconds_to_release")},ensure_ascii=False))


if __name__=="__main__":main()

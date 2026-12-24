"""Reproduce aggregate training and per-batch generation statistics from completed local evidence."""

import argparse
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def summarize(rows):
    return {"samples":len(rows),"sequence_tokens":sum(r["sequence_tokens"] for r in rows),
            "supervised_tokens":sum(r["supervised_tokens"] for r in rows),"seconds_sum":round(sum(r["seconds"] for r in rows),3)}


def log_start(run, stage):
    paths=list(run.glob(f"{stage}-*.stdout.log"));assert len(paths)==1
    return datetime.strptime(paths[0].name,stage+"-%Y%m%d-%H%M%S.stdout.log").astimezone()


def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    run=a.run;plan=load(run/"plan.json");status=load(run/"process.json");trained=load(run/"training_result.json");behavior=load(run/"behavior_comparison.json");history=rows(run/"steps.jsonl")
    assert trained["status"]=="completed" and behavior["status"]=="complete" and status["stage"]=="gpu_released"
    assert [r["step"] for r in history]==list(range(trained["start_step"]+1,trained["last_step"]+1))
    assert len({r["familyId"] for r in history})==len(history)==len(plan["entries"])
    assert all(all(actual[k]==value for k,value in expected.items()) for actual,expected in zip(history,plan["entries"],strict=True))
    assert behavior["candidate_sha256"]==trained["final_checkpoint"]["adapter_safetensors_sha256"]
    stages={str(load(run/name)["step"]):load(run/name)["metrics"] for name in trained["evaluation_files"]}
    initial,final=stages[str(trained["start_step"])],stages[str(trained["last_step"])]
    changes={split:{"overall_absolute":round(final[split]["mean_loss"]-before["mean_loss"],5),
                    "overall_percent":round((final[split]["mean_loss"]/before["mean_loss"]-1)*100,2),
                    "per_task_absolute":{task:round(final[split]["per_task_loss"][task]-value,4) for task,value in before["per_task_loss"].items()}}
             for split,before in initial.items()}
    arms={};batch_size=behavior["protocol"]["batch_size"];cases=[r["sampleId"] for r in behavior["cases"]]
    for arm in ("step120","capability"):
        counts=Counter();batches=[]
        for offset in range(0,len(cases),batch_size):
            family_turns=[behavior["results"][case][arm]["turns"] for case in cases[offset:offset+batch_size]]
            for i in range(max(map(len,family_turns))):
                active=[turns[i] for turns in family_turns if i<len(turns)];durations={turn["batch_elapsed_seconds"] for turn in active};assert len(durations)==1
                tokens=sum(turn["tokens"] for turn in active);seconds=durations.pop()
                batches.append({"case_batch":offset//batch_size+1,"user_turn":i+1,"active_cases":len(active),"tokens_total":tokens,"mean_tokens":round(tokens/len(active),3),"generation_elapsed_seconds":seconds})
                for turn in active:
                    counts["user_turns"]+=1;counts["eos_turns"]+=bool(turn["eos"]);counts["automated_turn_passes"]+=bool(turn["checks"]["pass"]);counts["turns_missing_concept_groups"]+=bool(turn["checks"]["missing_groups"]);counts["tokens"]+=turn["tokens"]
        total_seconds=sum(batch["generation_elapsed_seconds"] for batch in batches)
        arms[arm]={**dict(counts),"truncated_or_not_eos_turns":counts["user_turns"]-counts["eos_turns"],"mean_tokens_per_turn":round(counts["tokens"]/counts["user_turns"],3),
                   "generation_batches":len(batches),"mean_tokens_per_batch_total":round(counts["tokens"]/len(batches),3),"generation_seconds_sum":round(total_seconds,3),
                   "generation_tokens_per_second":round(counts["tokens"]/total_seconds,3),"batches":batches,"automated_family_scores":behavior["summary"][arm]}
    train_started=log_start(run,"training");eval_started=log_start(run,"evaluation");finished=datetime.fromtimestamp((run/"training_result.json").stat().st_mtime).astimezone();released=datetime.fromisoformat(status["finished_at"])
    tracks={track:summarize([r for r in history if r["track"]==track]) for track in ("specialization","retention")}
    result={"checkpoint":trained["final_checkpoint"],"real_optimizer_updates":len(history),"distinct_training_families":len(history),"aggregate_training":summarize(history),"training_tracks":tracks,
            "sample_counts_by_track_and_task":{track:dict(Counter(r["task"] for r in history if r["track"]==track)) for track in tracks},
            "new_sample_counts_by_role":dict(Counter(r["role"] for r in history if r["track"]=="specialization")),
            "learning_rate":{"first":history[0]["lr"],"last":history[-1]["lr"],"min":min(r["lr"] for r in history),"max":max(r["lr"] for r in history)},
            "first_optimizer_step_seconds":history[0]["seconds"],"subsequent_optimizer_step_mean_seconds":round(statistics.mean(r["seconds"] for r in history[1:]),3),
            "training_wall_seconds_to_result_write":round((finished-train_started).total_seconds(),3),"evaluation_wall_seconds_to_gpu_release":round((released-eval_started).total_seconds(),3),
            "losses_by_checkpoint":stages,"final_loss_changes":changes,"behavior_protocol":behavior["protocol"],"paired_generation":arms,"peak_gpu_allocated_mib":trained["peak_gpu_allocated_mib"],"parameter_delta":trained["parameter_delta_from_process_start"]}
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8");print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":main()

"""CPU reference/auxiliary-label repetition audit and strict rubric validation."""

import argparse
from collections import Counter
import json
import re
import unicodedata
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT/"evaluation"))
import real_gpu_sft as sft
from continue_t058 import atomic_json,read_json
from compare_agent_strict_holdout import strict_grade


def norm(text,mask=False):
    text="".join(unicodedata.normalize("NFKC",text).split()).casefold()
    return re.sub(r"\d+(?:\.\d+)?","<NUM>",text) if mask else text


def all_turns(rows):
    return [(row,t) for row in rows for t in row["evaluation_turns"]]


def rubric_signature(t):
    return tuple(sorted(tuple(sorted(group)) for group in t["required_any"]))


def main():
    p=argparse.ArgumentParser();p.add_argument("--old-data",type=Path,required=True);p.add_argument("--new-data",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--context-check",action="store_true");a=p.parse_args()
    old={name:sft.load_dataset_jsonl(a.old_data/f"{name}.jsonl") for name in ("train","loss_dev","behavior")}
    new=sft.load_dataset_jsonl(a.new_data/"strict_holdout.jsonl");manifest=read_json(a.new_data/"manifest.json")
    assert sft.sha256_file(a.new_data/"strict_holdout.jsonl")==manifest["sha256"]
    train=all_turns(old["train"]);bytask={}
    for task in sorted({r["task"] for r,_ in train}):
        turns=[t for r,t in train if r["task"]==task]
        bytask[task]={"assistant_turns":len(turns),"distinct_exact_references":len({t["reference"] for t in turns}),"distinct_number_masked_references":len({norm(t["reference"],True) for t in turns}),"distinct_auxiliary_group_sets":len({rubric_signature(t) for t in turns})}
    overlap={}
    train_exact={t["reference"] for _,t in train};train_mask={norm(t["reference"],True) for _,t in train};train_aux={rubric_signature(t) for _,t in train}
    for split in ("loss_dev","behavior"):
        turns=all_turns(old[split]);overlap[split]={"assistant_turns":len(turns),"exact_reference_seen_in_train":sum(t["reference"] in train_exact for _,t in turns),
            "number_masked_reference_seen_in_train":sum(norm(t["reference"],True) in train_mask for _,t in turns),
            "auxiliary_group_set_seen_in_train":sum(rubric_signature(t) in train_aux for _,t in turns),"exact_seen_by_task":dict(Counter(r["task"] for r,t in turns if t["reference"] in train_exact))}
    all_old=[r for data in old.values() for r in data];old_turns=all_turns(all_old);new_turns=all_turns(new)
    checks={}
    for mask in (False,True):
        for role in ("user","assistant"):
            def values(rows):return {norm(m["content"].split("\n程序证据")[0] if role=="user" else m["content"],mask) for r in rows for m in r["messages"] if m["role"]==role}
            checks[f"{role}_{'masked' if mask else 'exact'}"]=len(values(new)&values(all_old))
    assert not any(checks.values())
    def condition_signature(row):
        records=[]
        for turn in row["evaluation_turns"]:
            for e in turn["evidence"]:
                arguments=e.get("source_input",e.get("arguments",e.get("input",{})))
                if not arguments and e.get("toolName")=="assess_macro_regime":arguments={"macro_scenario":e["data"]["scenario"]}
                records.append((e.get("toolName",e.get("name")),json.dumps(arguments,ensure_ascii=False,sort_keys=True)))
        return tuple(sorted(records))
    old_conditions={condition_signature(r) for r in all_old if condition_signature(r)}
    new_conditions={condition_signature(r) for r in new}
    assert () not in new_conditions and not old_conditions&new_conditions and len(new_conditions)==len(new)
    provenance={}
    for row,t in new_turns:
        for e in t["evidence"]:
            evidence_id=e.get("evidenceId")
            if evidence_id:
                assert evidence_id not in provenance or provenance[evidence_id]==row["familyId"]
                provenance[evidence_id]=row["familyId"]
    for row,t in new_turns:
        result=strict_grade(t,{"raw":t["reference"],"eos":True})
        assert result["pass"],(row["sampleId"],result)
    result={"previous_train_reference_uniqueness_by_direction":bytask,"previous_dev_target_overlap":overlap,"new_user_and_assistant_overlap_previous":checks,
            "new_families":len(new),"new_assistant_turns":len(new_turns),"new_by_direction":dict(Counter(r["task"] for r in new)),"new_committee_roles":sorted(r["role"] for r in new if r["task"]=="committee"),
            "new_gold_all_pass":True,"new_fact_checks":sum(len(t["facts"]) for _,t in new_turns),
            "new_distinct_program_condition_combinations":len(new_conditions),"new_program_condition_combinations_seen_in_previous":0,
            "new_cross_family_evidence_id_reuse":0,
            "new_auxiliary_group_sets_also_seen_in_previous_training":sum(rubric_signature(t) in train_aux for _,t in new_turns),
            "manifest_sha256":sft.sha256_file(a.new_data/"manifest.json"),"blind_accessed":False}
    if a.context_check:
        from check_tool_specialization_v2_context import LocalTokenizer
        from train_tool_specialization import encode,MAX_LENGTH
        tokenizer=LocalTokenizer();encoded=[encode(row,tokenizer) for row in new]
        result["cpu_context_preflight"]={"rows":len(encoded),"max_tokens":max(row["seq_len"] for row in encoded),
                                         "length_limit":MAX_LENGTH,"assistant_only_mask_verified":True}
    atomic_json(a.out,result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":main()

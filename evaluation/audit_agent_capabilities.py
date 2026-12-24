"""CPU audit of the five-direction data and frozen comparison rubric."""

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"training"));sys.path.insert(0,str(ROOT/"evaluation"))
import real_gpu_sft as sft
from continue_t058 import atomic_json, read_json
from compare_agent_capabilities import grade


def check_evidence(r):
    name=r["name"]; data=r["result"]; args=r.get("arguments",{})
    if name=="simulate_scenario":
        shock=sum(Decimal(str(args[f"{k}_weight"]))*Decimal(str(args[f"{k}_shock_pct"])) for k in ("equity","bond"))
        pnl=int((args["portfolio_value_fen"]*shock).quantize(Decimal("1"),rounding=ROUND_HALF_UP));post=max(0,args["portfolio_value_fen"]+pnl);reserve=args["monthly_expense_fen"]*args["reserve_months"]
        assert (data["pnl_fen"],data["post_shock_value_fen"],data["reserve_required_fen"],data["net_after_reserve_fen"])==(pnl,post,reserve,post-reserve)
    elif name=="get_payment_calendar":
        running=args["available_cash_fen"];first=None
        for bill,entry in zip(sorted(args["bills"],key=lambda b:b["due_at"]),data["schedule"],strict=True):
            running-=bill["amount_fen"];assert entry["balance_after_fen"]==running and entry["due"]==bill["due_at"]
            if running<0 and first is None:first=bill["due_at"]
        assert data["ending_balance_fen"]==running and data["first_shortfall_date"]==first
    elif name=="get_funding_capacity":
        liquid=args["available_cash_fen"]+args["matured_deposits_fen"];assert data["liquid_fen"]==liquid and data["max_funding_capacity_fen"]==max(0,liquid+args["redeemable_assets_net_fen"]-args["reserve_required_fen"])
    elif name=="project_goals":
        projected=args["current_fen"]+args["monthly_contribution_fen"]*args["months"];gap=max(0,args["target_fen"]-projected)
        assert (data["projected_fen"],data["gap_fen"],data["funded"])==(projected,gap,gap==0)
    elif name=="compare_household_options":
        ranked=sorted(args["options"],key=lambda a:(a["residual_gap_fen"],a["fee_fen"]));assert data["ranked_options"]==ranked and data["recommended_option_id"]==ranked[0]["option_id"]
    elif name=="review_portfolio_constraints":
        assert abs(data["weight_sum"]-sum(args["weights"].values()))<1e-6 and abs(data["max_single_weight"]-max(args["weights"].values()))<1e-6
        assert data["constraints_passed"]==(not data["failed_constraints"]) and not data["advisory_approved_by_service"]
        if max(args["weights"].values())>args["single_asset_cap"]:assert not data["constraints_passed"]
    elif name=="assess_macro_regime":
        probs=data["probabilities"];assert abs(sum(probs.values())-1)<1e-8 and data["dominantRegime"]==max(probs,key=probs.get)
    elif name=="preview_trade_cost":
        cost=int((Decimal(args["notional_fen"]*(args["fee_bps"]+args["slippage_bps"]))/10000).quantize(Decimal("1"),rounding=ROUND_HALF_UP));assert data["estimated_cost_fen"]==cost and not data["mutated"]
    else:raise ValueError(name)


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    manifest=read_json(a.data/"manifest.json");previous=set();sets={};tools=Counter();turns=0;cross={}
    for name in ("train","loss_dev","behavior"):
        path=a.data/f"{name}.jsonl";assert sft.sha256_file(path)==manifest["files"][name]["sha256"]
        rows=sft.load_dataset_jsonl(path);ids={row["familyId"] for row in rows};assert len(ids)==len(rows) and not ids&previous;previous.update(ids)
        cross[name]=dict(Counter(row["task"]+":"+row["role"] for row in rows))
        sequences=set()
        for row in rows:
            prompts=[]
            for ref in row["evaluation_turns"]:
                prompts.append(re.sub(r"\d+(?:\.\d+)?","<NUM>","".join(unicodedata.normalize("NFKC",ref["prompt"].split("\n程序证据")[0]).split()).casefold()))
                assert grade(ref,{"raw":ref["reference"],"eos":True})["pass"],(row["sampleId"],ref)
                turns+=1
                for evidence in ref["evidence"]:check_evidence(evidence);tools[evidence["name"]]+=1
            sequences.add(tuple(prompts))
        sets[name]=sequences
    overlaps={a+"-"+b:len(sets[a]&sets[b]) for a,b in (("train","loss_dev"),("train","behavior"),("loss_dev","behavior"))};assert not any(overlaps.values())
    result={"independent_families":len(previous),"gold_user_turns_checked":turns,"program_evidence_checked":dict(tools),"cross_partition_masked_prompt_matches":overlaps,"task_role_cross":cross,"manifest_sha256":sft.sha256_file(a.data/"manifest.json"),"blind_accessed":False}
    atomic_json(a.out,result);print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":main()

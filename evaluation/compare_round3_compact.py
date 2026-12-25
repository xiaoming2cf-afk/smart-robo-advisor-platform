"""Predeclared supplementary formatting test after the old-question diagnosis.

Keep the original fresh results immutable. Add the identical, task-independent
instruction on two weights. Only the six-way union goes to the fresh reviewer.
"""

import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path

from compare_agent_capabilities_round3 import (
    BATCH,
    BUDGET,
    atomic_json,
    checked_cases,
    digest_text,
    execute,
    load_models,
    plan,
    read_json,
    sft,
    summarize,
)

INSTRUCTION = (
    "只写一段普通中文，不用标题、编号、列表或加粗，不复述问题，尽量在90个汉字内讲清。"
    "先说关键事实、数量差异或约束，再给当前决定及理由，最后交代下一步由谁核实什么或何时调整。"
    "分清要求做、待确认和确已完成。没有回执就不能断言已执行。"
)
EXTRA = ("base", "corrected")


def build_protocol(cases, protocol):
    extra = {}
    for key in EXTRA:
        systems = [c["messages"][0]["content"] + "\n" + INSTRUCTION for c in cases]
        extra[key + "_compact"] = {
            **protocol["arms"][key + "_original"],
            "system_sha256": digest_text(json.dumps(systems, ensure_ascii=False)),
            "clause": "compact",
            "reused_round2_generations": False,
        }
    return {
        "instruction": INSTRUCTION,
        "control_protocol": protocol,
        "additional_arms": extra,
        "cases": [row["sampleId"] for row in cases],
        "primary": "paired whole-family pass counts in the original four arms",
        "secondary": "exploratory change in EOS, turns and whole-family results against matching controls",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--stream-weights", action="store_true")
    args = p.parse_args()
    args.study = "fresh"
    cases, paths, arms, spec = plan(args)
    proposal = build_protocol(cases, spec["protocol"])
    frozen = args.run / "compact-plan.json"
    if args.freeze:
        if (args.run / "review-fresh").exists():
            raise ValueError("fresh adjudication already started")
        with frozen.open("x", encoding="utf8", newline="\n") as f:
            json.dump(proposal, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print("frozen", sft.sha256_file(frozen))
        return
    if proposal != read_json(frozen):
        raise ValueError("plan changed")
    baseline = args.run / "fresh.json"
    report = read_json(baseline)
    if (
        report["status"] != "complete"
        or report["protocol"] != spec["protocol"]
        or report["cases_sha256"] != spec["cases_sha256"]
        or report["summary"] != summarize(report, cases, arms)
    ):
        raise ValueError("fresh control mismatch")
    original = copy.deepcopy(report["results"])
    report["protocol"]["supplement_plan_sha256"] = sft.sha256_file(frozen)
    report["protocol"]["control_answers_sha256"] = sft.sha256_file(baseline)
    report["protocol"]["arms"].update(proposal["additional_arms"])
    report["status"] = "running"
    output = args.run / "fresh-compact.json"
    if output.exists():
        saved = read_json(output)
        if saved["protocol"] != report["protocol"] or saved["cases_sha256"] != report["cases_sha256"]:
            raise ValueError("different supplemental trial")
        for sid, items in original.items():
            for key, value in items.items():
                if saved["results"][sid].get(key) != value:
                    raise ValueError("original output modified")
        if saved["status"] == "complete":
            return
        report = saved
    atomic_json(output, report)
    model, tok = load_models(paths, ["corrected"], stream_weights=args.stream_weights)
    if args.stream_weights:
        # A loader change must reproduce the original predictions on the same first batch.
        controls = checked_cases(cases, "original")[:BATCH]
        model.eval()
        checks = {}
        for key in ("corrected", "base"):
            with model.disable_adapter() if key == "base" else nullcontext():
                replay = execute(model, tok, controls, BUDGET)
            for case, got in zip(controls, replay, strict=True):
                ref = original[case["sampleId"]][key + "_original"]
                for actual, expected in zip(got["turns"], ref["turns"], strict=True):
                    if any(actual[k] != expected[k] for k in ("raw", "tokens", "eos")):
                        raise RuntimeError("streamed loader failed original answer reproduction")
            checks[key] = sum(len(result["turns"]) for result in replay)
            print("[VERIFIED]", key, checks[key], flush=True)
        report["streaming_replay_matched_turns"] = checks
        atomic_json(output, report)
    inputs = checked_cases(cases, "original")
    for row in inputs:
        row["messages"][0]["content"] += "\n" + INSTRUCTION
    for key in EXTRA:
        name = key + "_compact"
        model.eval()
        with model.disable_adapter() if key == "base" else nullcontext():
            for index in range(0, len(cases), BATCH):
                batch = inputs[index : index + BATCH]
                if all(name in report["results"][r["sampleId"]] for r in batch):
                    continue
                outputs = execute(model, tok, batch, BUDGET)
                for r, entry in zip(batch, outputs, strict=True):
                    report["results"][r["sampleId"]][name] = entry
                atomic_json(output, report)
                print("[BATCH]", name, index + len(batch), "/", len(cases), flush=True)
    report["summary"] = summarize(report, cases, report["protocol"]["arms"])
    report["status"] = "complete"
    atomic_json(output, report)
    print("[DONE]", output)


if __name__ == "__main__":
    main()

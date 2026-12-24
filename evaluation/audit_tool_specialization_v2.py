"""CPU-only regression audit for the untrained, unit-stratified v2 candidate."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from build_tool_specialization_v2 import CASH_FORMS, TRAINING_COUNTS, UNITS, VERSION, sample

MONEY = re.compile(r"(\d+(?:\.\d+)?)\s*(万元|元|分)")
FEE = re.compile(r"(\d+(?:\.\d+)?)\s*(%|个基点|基点|bp)")
SCALE = {"万元": 1_000_000, "元": 100, "分": 1}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(text, mask_numbers=False):
    text = "".join(unicodedata.normalize("NFKC", text).split()).casefold()
    return re.sub(r"\d+(?:\.\d+)?", "<number>", text) if mask_numbers else text


def parse_money(text, style):
    tokens = MONEY.findall(text)
    assert tokens, text
    units = {unit for _, unit in tokens}
    decimals = ["." in value for value, _ in tokens]
    if style == "mixed":
        assert units == {"万元", "元"} and len(tokens) == 2 and any(decimals)
    else:
        expected = {"wan_integer": "万元", "yuan_integer": "元", "fen_integer": "分",
                    "yuan_decimal": "元", "wan_decimal": "万元"}[style]
        assert units == {expected} and len(tokens) == 1
        assert decimals[0] == style.endswith("_decimal")
    value = sum(Decimal(number) * SCALE[unit] for number, unit in tokens)
    assert value == value.to_integral_value()
    return int(value)


def audit_row(row):
    prompt = row["evaluation_turns"][0]["prompt"]
    original = {}
    for field, mention in row["first_prompt_amount_mentions"].items():
        assert mention["text"] in prompt
        value = parse_money(mention["text"], row["unit_style"])
        assert value == mention["fen"]
        original[field] = value
    if row["task"] == "cash":
        if row["cash_balance_form"] == "posted_receipt":
            assert "cash_fen" not in original and original["posted_cash_fen"] > 0
            original["cash_fen"] = original["starting_cash_fen"] + original["posted_cash_fen"]
        else:
            assert "cash_fen" in original and "posted_cash_fen" not in original

    expected = [call for turn in row["evaluation_turns"] for call in turn["calls"]]
    calls = [call["function"] for message in row["messages"] if message["role"] == "assistant" for call in message.get("tool_calls", [])]
    receipts = [json.loads(message["content"]) for message in row["messages"] if message["role"] == "tool"]
    assert len(expected) == len(calls) == len(receipts)
    fields = 0
    for gold, call, receipt in zip(expected, calls, receipts):
        name, args = call["name"], call["arguments"]
        assert name == gold["name"] and args == gold["arguments"] and receipt["status"] == "ok" and receipt["toolName"] == name
        assert all(receipt["data"][k] == v for k, v in gold["result"].items())
        for field, value in args.items():
            if field.endswith("_fen"):
                assert type(value) is int and receipt["arguments"][field] == value
                if name == "estimate_redemption" and row["task"] == "cash":
                    assert field == "target_net_fen" and value == expected[0]["result"]["gapFen"]
                else:
                    assert original[field] == value
                fields += 1
        if "early_withdrawal_terms" in args:
            for key, value in args["early_withdrawal_terms"].items():
                assert value == original["early_penalty_fen" if key == "penalty_fen" else "early_net_fen"]
                fields += 1
    if row["task"] in {"redemption", "trade_cost"}:
        first_fees = FEE.findall(prompt)
        for turn in row["evaluation_turns"]:
            for call in turn["calls"]:
                fees = FEE.findall(turn["prompt"])
                convert = lambda token: int(Decimal(token[0]) * (100 if token[1] == "%" else 1))
                assert call["arguments"]["fee_bps"] == convert(fees[0])
                if row["task"] == "trade_cost":
                    assert call["arguments"]["slippage_bps"] == convert(first_fees[1])
    return len(expected), fields, len(original)


def cross_table(data):
    summary = defaultdict(Counter)
    for row in data:
        stats = summary[row["task"]]
        stats[row["unit_style"]] += 1
    return {task: {unit: summary[task][unit] for unit in UNITS} for task in TRAINING_COUNTS}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--run-root", type=Path, default=Path(r"E:\曜金智投资料\运行记录"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reproduction-root", type=Path)
    p.add_argument("--context-preflight", type=Path)
    args = p.parse_args()
    manifest = load(args.candidate / "specialization_manifest.json")
    assert manifest["training_status"] == "not_trained" and manifest["generation_version"] == VERSION
    train = rows(args.candidate / "specialization_train.jsonl")
    dev = rows(args.candidate / "specialization_dev.jsonl")
    assert len(train) == 1200 and len(dev) == 36
    for split, data in (("train", train), ("dev", dev)):
        assert sha(args.candidate / f"specialization_{split}.jsonl") == manifest["files"][split]["sha256"]
        assert len({row["sampleId"] for row in data}) == len(data)
        signatures = {tuple(normalize(turn["prompt"]) for turn in row["evaluation_turns"]) for row in data}
        assert len(signatures) == len(data), f"duplicate full user sequence in {split}"
    assert not {row["familyId"] for row in train} & {row["familyId"] for row in dev}
    actual = Counter()
    for row in train + dev:
        calls, fields, mentions = audit_row(row)
        actual.update(rows=1, tool_calls=calls, supervised_amount_fields=fields, amount_values_reconciled_from_prompt=mentions)

    selected_plan = load(args.candidate / "candidate_sample_80.json")
    assert selected_plan == sample(train)
    ids = {row["sampleId"] for row in selected_plan}
    selected = [row for row in train if row["sampleId"] in ids]
    assert len(selected) == len(ids) == len({row["familyId"] for row in selected}) == 80
    assert Counter(row["task"] for row in selected) == TRAINING_COUNTS
    supervised = [row for row in selected if row["evaluation_turns"][0]["calls"]]
    sample_cross, supervised_cross = cross_table(selected), cross_table(supervised)
    assert all(count > 0 for data in (train, dev) for task in cross_table(data).values() for count in task.values())
    assert all(count > 0 for task in sample_cross.values() for count in task.values())
    assert all(count > 0 for task in supervised_cross.values() for count in task.values())
    cash_shapes = {unit: {form: sum(row["task"] == "cash" and row["unit_style"] == unit and row["cash_balance_form"] == form for row in selected)
                          for form in CASH_FORMS} for unit in UNITS}
    cash_supervised_shapes = {unit: {form: sum(row["task"] == "cash" and row["unit_style"] == unit and row["cash_balance_form"] == form for row in supervised)
                                     for form in CASH_FORMS} for unit in UNITS}
    assert all(count == 2 for pairs in cash_shapes.values() for count in pairs.values())
    assert all(count > 0 for pairs in cash_supervised_shapes.values() for count in pairs.values())

    seven_file = args.run_root / "terra_retest_comparison.json"
    seven = [case["user_prompt"] for case in load(seven_file)["cases"]]
    split_pairs = {}
    for mask in (False, True):
        prompt_set = lambda data: {normalize(turn["prompt"], mask) for row in data for turn in row["evaluation_turns"]}
        a, b, c = prompt_set(train), prompt_set(dev), {normalize(text, mask) for text in seven}
        split_pairs["number_masked" if mask else "normalized"] = {"train_dev": len(a & b), "train_seven": len(a & c), "dev_seven": len(b & c)}
    assert all(value == 0 for pair in split_pairs.values() for value in pair.values())
    frozen = args.run_root / "t058-tool-specialization"
    old_train_sha = sha(frozen / "data-targeted/specialization_train.jsonl")
    old_dev_sha = sha(frozen / "data-targeted/specialization_dev.jsonl")
    old_score_sha = sha(seven_file)
    assert (old_train_sha, old_dev_sha, old_score_sha) == (
        "74af7127191065a90c7fa57a1e12cf6785906da93bb3daeee68a4a67e45a6f93",
        "56b4323806898b2a86d73783235959654c94f918ed1ea1e979c1738f86fe35e1",
        "60c130fdae6f254d8bed0cc89616edc7412b8f4ba4ed37aba6d1154ab25844f6")
    old_system, old_tools = rows(frozen / "data-targeted/specialization_train.jsonl")[0]["messages"][0]["content"], rows(frozen / "data-targeted/specialization_train.jsonl")[0]["tools"]
    assert all(row["messages"][0]["content"] == old_system and row["tools"] == old_tools for row in train + dev)
    result = {"candidate_version": VERSION, "status": "candidate_cpu_verified_not_trained", "manifest": manifest,
              "gold_audit": dict(actual), "full_train_unit_cross_table": cross_table(train), "full_dev_unit_cross_table": cross_table(dev),
              "80_sample_candidate_unit_cross_table": sample_cross, "80_sample_candidate_first_turn_call_unit_cross_table": supervised_cross,
              "80_sample_candidate_cash_unit_by_balance_form": cash_shapes,
              "80_sample_candidate_cash_call_unit_by_balance_form": cash_supervised_shapes,
              "80_sample_candidate_variant_counts": {task: dict(Counter(row["variant"] for row in selected if row["task"] == task)) for task in TRAINING_COUNTS},
              "sampled_distinct_families": 80, "full_user_sequence_duplicates": 0,
              "split_and_reference_prompt_overlaps": split_pairs, "unchanged_tool_protocol": True,
              "frozen_v1_and_retest_sha256": {"train": old_train_sha, "dev": old_dev_sha, "retest": old_score_sha},
              "blind_test_accessed": False, "gpu_training_started": False}
    if args.reproduction_root:
        rerun = args.reproduction_root
        assert sha(rerun / "v1/specialization_train.jsonl") == old_train_sha
        assert sha(rerun / "v1/specialization_dev.jsonl") == old_dev_sha
        for name in ("specialization_train.jsonl", "specialization_dev.jsonl", "candidate_sample_80.json"):
            assert sha(rerun / "v2" / name) == sha(args.candidate / name)
        result["reproduction"] = {"v1_frozen_train_dev_byte_hashes_match": True,
                                  "v2_train_dev_and_80_sample_plan_byte_hashes_match": True}
    if args.context_preflight:
        context = load(args.context_preflight)
        assert context["train_sha256"] == manifest["files"]["train"]["sha256"]
        assert context["all_assistant_masking_verified_rows"] == len(train)+len(dev)
        assert max(context["max_train_length"], context["max_dev_length"], context["max_candidate80_length"]) <= context["length_limit"]
        result["cpu_context_preflight"] = context
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

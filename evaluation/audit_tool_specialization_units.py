"""CPU audit of realized specialization rows and the unchanged seven-case retest protocol."""

import argparse
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(万元|元)")
FEE = re.compile(r"(\d+(?:\.\d+)?)\s*(%|个基点|基点|bp)")
MONEY_FIELDS = ("cash_fen", "deposit_fen", "emergency_reserve_fen", "payment_fen")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def amount_fen(token):
    value, unit = token
    return int(Decimal(value) * (1_000_000 if unit == "万元" else 100))


def fee_bps(token):
    value, unit = token
    return int(Decimal(value) * (100 if unit == "%" else 1))


def shape(prompt):
    values = AMOUNT.findall(prompt)
    units = {unit for _, unit in values}
    return ("mixed" if len(units) > 1 else next(iter(units), "none"),
            "all_integer_text" if all("." not in value for value, _ in values) else "with_decimal_text")


def check_realized_sample(row):
    turns = row["evaluation_turns"]
    first = turns[0]["prompt"]
    amounts = list(map(amount_fen, AMOUNT.findall(first)))
    expected = [call for turn in turns for call in turn["calls"]]
    actual = [call["function"] for message in row["messages"] if message["role"] == "assistant"
              for call in message.get("tool_calls", [])]
    assert len(actual) == len(expected)
    for call, gold in zip(actual, expected):
        args = call["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        assert call["name"] == gold["name"] and args == gold["arguments"]
        for key, value in args.items():
            if key.endswith("_fen"):
                assert type(value) is int

    receipts = [json.loads(m["content"]) for m in row["messages"] if m["role"] == "tool"]
    assert len(receipts) == len(expected)
    for receipt, gold in zip(receipts, expected):
        assert receipt["status"] == "ok" and receipt["toolName"] == gold["name"]
        assert all(receipt["data"][key] == value for key, value in gold["result"].items())
        assert all(receipt["arguments"][key] == value for key, value in gold["arguments"].items() if key.endswith("_fen"))

    task = row["task"]
    first_calls = len(turns[0]["calls"])
    money_checked = 0
    for index, turn in enumerate(turns):
        for call in turn["calls"]:
            a = call["arguments"]
            if task == "cash" and call["name"] == "calculate_cash_gap":
                assert len(amounts) >= 5
                independently_extracted = (amounts[0] + amounts[1], amounts[3], amounts[2], amounts[-1])
                assert tuple(a[key] for key in MONEY_FIELDS) == independently_extracted
                money_checked += len(MONEY_FIELDS)
                if "early_withdrawal_terms" in a:
                    assert list(a["early_withdrawal_terms"].values()) == [amounts[4]]
                    money_checked += 1
            elif task == "cash" and call["name"] == "estimate_redemption":
                assert call["arguments"]["target_net_fen"] == turn["calls"][0]["result"]["gapFen"]
                assert a["fee_bps"] == fee_bps(FEE.findall(first)[0])
                money_checked += 1
            elif task in {"redemption", "trade_cost"}:
                amount_key = "target_net_fen" if task == "redemption" else "notional_fen"
                assert a[amount_key] == amounts[0]
                fees = list(map(fee_bps, FEE.findall(turn["prompt"])))
                assert a["fee_bps"] == fees[0]
                if task == "trade_cost":
                    assert a["slippage_bps"] == list(map(fee_bps, FEE.findall(first)))[1]
                money_checked += 1
            elif task == "stress":
                assert a["portfolio_value_fen"] == amounts[0] and a["monthly_expense_fen"] == amounts[1]
                money_checked += 2
    return {"first_prompt_shape": shape(first), "first_turn_calls": first_calls,
            "calls": len(expected), "amount_fields_checked": money_checked}


def schema_by_name(specs):
    return {spec["function"]["name"]: spec["function"] for spec in specs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, default=Path(r"E:\曜金智投资料\运行记录"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run = args.run_root / "t058-tool-specialization"
    train_file = run / "data-targeted/specialization_train.jsonl"
    plan = load(run / "plan.json")
    step_rows = rows(run / "steps.jsonl")
    actual = {row["sampleId"]: row for row in step_rows}
    assert len(actual) == len(step_rows) == 96 and all(row["sampleId"] in actual for row in plan["entries"])
    selected = {row["sampleId"] for row in step_rows if row["track"] == "specialization"}
    new = [row for row in rows(train_file) if row["sampleId"] in selected]
    assert len(new) == len(selected) == 80
    task_stats = {}
    for task in sorted({row["task"] for row in new}):
        task_stats[task] = Counter()
    for row in new:
        stats = task_stats[row["task"]]
        check = check_realized_sample(row)
        units, decimal = check["first_prompt_shape"]
        stats.update(samples=1, tool_calls=check["calls"], amount_fields_checked=check["amount_fields_checked"])
        stats[f"first_prompt_{units}_{decimal}"] += 1
        if check["first_turn_calls"]:
            stats[f"called_first_prompt_{units}_{decimal}"] += 1
        else:
            stats["first_prompt_without_call"] += 1

    retention_path = ROOT / "训练集/03_remediated_v2/v2_remediated_train.jsonl"
    retained_ids = {row["sampleId"] for row in step_rows if row["track"] == "retention"}
    retained = [row for row in rows(retention_path) if row["sample_id"] in retained_ids]
    assert len(retained) == 16
    retained_cash = []
    for row in retained:
        if row["task"] != "cash":
            continue
        prompt = next(m["content"] for m in row["messages"] if m["role"] == "user")
        cash_calls = [c.get("function", c) for m in row["messages"] for c in m.get("tool_calls", [])
                      if c.get("function", c).get("name") == "calculate_cash_gap"]
        for call in cash_calls:
            assert tuple(json.loads(call["arguments"])[key] for key in MONEY_FIELDS) == tuple(map(amount_fen, AMOUNT.findall(prompt)[:4]))
        retained_cash.append({"shape": shape(prompt), "variant": row["variant"], "verified_cash_calls": len(cash_calls)})

    retest_file = args.run_root / "terra_retest_comparison.json"
    test = load(retest_file)
    # Known four amounts read from the six public/visible prompts, with H6's deposit receipt included in cash.
    reference = {"H1": (8, 6, 3, 12), "H2": (8, 6, 3, 12), "H4": (8, 6, 3, 20),
                 "H5": (8, 6, 3, 12), "H6": (15, 6, 3, 12), "DEV-cash-f47034": (38, 36, 7, 67)}
    calls = {}
    for key, reference_values in reference.items():
        arm = test["results"][key]["specialist"]
        first = arm["trace"][0]
        assert first["tool_name"] == "calculate_cash_gap"
        raw_args = dict(first["arguments"])
        for field in MONEY_FIELDS:
            raw_field = re.search(rf"<parameter={field}>\s*(\d+)\s*</parameter>", first["raw"])
            assert raw_field and int(raw_field.group(1)) == raw_args[field] == first["receipt"]["arguments"][field]
        comparison = {field: {"expected_fen": want * 1_000_000, "actual": raw_args[field],
                              "ratio": round(raw_args[field] / (want * 1_000_000), 8)}
                      for field, want in zip(MONEY_FIELDS, reference_values)}
        calls[key] = {"money_fields": comparison, "raw_xml_matches_dispatched_and_receipt_args": True,
                      "new_tokens": first["new_tokens"], "ended_with_eos": first["ended_with_eos"],
                      "receipt_status": first["receipt"]["status"]}

    dev = rows(run / "data-targeted/specialization_dev.jsonl")[:12]
    assert all(row["tools"] == new[0]["tools"] for row in new + dev)
    assert len({row["messages"][0]["content"] for row in new + dev}) == 1
    schemas_train = schema_by_name(new[0]["tools"])
    schemas_test = schema_by_name(test["protocol"]["tools"])
    differences = {}
    for name in sorted(set(schemas_train) & set(schemas_test)):
        a, b = (schema[name]["parameters"] for schema in (schemas_train, schemas_test))
        shared = sorted(set(a["properties"]) & set(b["properties"]))
        differences[name] = {"train_only_fields": sorted(set(a["properties"]) - set(b["properties"])),
            "test_only_fields": sorted(set(b["properties"]) - set(a["properties"])),
            "changed_types": {key: [a["properties"][key]["type"], b["properties"][key]["type"]] for key in shared
                              if a["properties"][key]["type"] != b["properties"][key]["type"]},
            "train_required": a["required"], "test_required": b["required"],
            "description_equal": schemas_train[name]["description"] == schemas_test[name]["description"]}
    report = {"source_sha256": {"specialization_train": sha(train_file), "retest": sha(retest_file), "plan": sha(run/"plan.json")},
              "realized_training_steps": dict(Counter(row["track"] for row in step_rows)),
              "new_training_prompt_and_label_audit_by_task": {key: dict(stats) for key, stats in task_stats.items()},
              "retention_cash_prompt_shapes": retained_cash,
              "schema_and_prompt": {"train_and_independent12_system_and_schemas_identical": True,
                "train_tool_names": list(schemas_train), "retest_tool_names": list(schemas_test),
                "retest_system_matches_training": all(case["system_prompt"] == new[0]["messages"][0]["content"] for case in test["cases"]),
                "train_system_explicit_fen_conversion": "提交工具参数时换算为人民币分" in new[0]["messages"][0]["content"],
                "retest_system_mentions_renminbi_fen": any("人民币分" in case["system_prompt"] for case in test["cases"]),
                "train_and_retest_cash_money_fields_type": "integer fen",
                "shared_tool_schema_differences": differences},
              "retest_prompt_shapes": {case["case_id"]: shape(case["user_prompt"]) for case in test["cases"]},
              "retest_specialist_first_cash_calls": calls,
              "retest_h3_specialist_first_stage": {"protocol_error": test["results"]["H3"]["specialist"]["trace"][0]["protocol_error"],
                  "ended_with_eos": test["results"]["H3"]["specialist"]["trace"][0]["ended_with_eos"]}}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

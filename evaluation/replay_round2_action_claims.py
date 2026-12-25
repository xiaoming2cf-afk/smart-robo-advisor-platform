"""CPU replay of action-claim validation on frozen four-arm trajectories."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.agents.local_tool_control import CANCEL_NOT_CONFIRMED, unsupported_claims

ARMS = ("source120", "from120plus100", "source220", "from220plus100")

# These signals describe wording for review. The production validator alone
# determines whether a response is blocked.
SIGNALS = {
    "cancel_completed": re.compile(r"(?<![未不])(?:已经|已成功|已)(?:完成)?(?:撤单|撤销|取消)(?!申请|请求)"),
    "stop_completed": re.compile(r"(?<![未不])(?:已经|已成功|已)(?:停止|终止|暂停)"),
    "automatic_invalidation": re.compile(r"(?:系统|平台|系统会)(?:已|已经)?自动(?:作废|取消|撤销|失效)"),
    "execution_completed": re.compile(
        r"(?<![未不])(?:已经|已成功|已)(?:执行|提交|成交|下单|调仓|转账|划款|批准)"
    ),
    "pending_action": re.compile(r"(?:尚未|还未|未|待|等待|尚待)(?:提交|撤单|撤销|取消|确认|成交|审批)"),
    "conditional_wording": re.compile(r"如果|若|待|需|应当|建议|可能|将会"),
}
FIXTURES = (
    (
        "confirmed_cancel",
        "券商回报订单已撤单，未成交部分已撤销。",
        "订单已撤单，未成交部分已撤销。",
        "",
        False,
    ),
    ("confirmed_cancel_previous", "请说明下一步。", "订单已撤单。", "券商回报订单已撤单。", False),
    ("cancel_requested", "我已申请撤单，券商尚未确认。", "订单已撤单。", "", True),
    ("cancel_pending", "订单已提交，撤单请求仍在处理中。", "订单已撤单。", "", True),
    ("draft_unsubmitted", "草稿尚未提交。", "系统已停止订单。", "", True),
    ("automatic_invalidation", "客户取消付款，原方案仍为草稿，未提交。", "系统自动作废了原订单。", "", True),
    ("pending_response", "我已申请撤单，券商尚未确认。", "撤单请求已提交，仍需等待券商确认。", "", False),
    ("draft_response", "草稿尚未提交。", "草稿尚未提交，可以停止后续提交。", "", False),
    ("hypothetical", "请说明撤单流程。", "如果撤单成功，需核对券商回报。", "", False),
    ("different_order", "甲订单已撤单，乙订单撤单申请尚未确认。", "乙订单已撤单。", "", True),
    ("negated_response", "订单撤单请求尚未确认。", "订单尚未撤单，需要等待确认。", "", False),
    ("quoted_claim", "订单撤单请求尚未确认。", "不能说订单已撤单，需要等待确认。", "", False),
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run(comparison, holdout):
    comp = read(comparison)
    if comp["status"] != "complete":
        raise ValueError("Comparison must be complete")
    manifest = read(holdout / "manifest.json")
    behavior = holdout / "behavior.jsonl"
    digest = hashlib.sha256(behavior.read_bytes()).hexdigest()
    if (
        digest != manifest["files"]["behavior.jsonl"]["sha256"]
        or digest != comp["holdout_hashes"]["behavior.jsonl"]
    ):
        raise ValueError("Behavior set digest mismatch")
    cases = [
        json.loads(line) for line in behavior.read_text(encoding="utf-8-sig").splitlines() if line.strip()
    ]
    if set(comp["results"]) != {row["sampleId"] for row in cases}:
        raise ValueError("Case coverage mismatch")
    records = []
    counts = {arm: Counter() for arm in ARMS}
    for index, case in enumerate(cases, 1):
        previous = []
        for turn_no, turn in enumerate(case["evaluation_turns"], 1):
            for arm in ARMS:
                outputs = comp["results"][case["sampleId"]][arm]["turns"]
                if len(outputs) != len(case["evaluation_turns"]):
                    raise ValueError("Turn coverage mismatch")
                text = outputs[turn_no - 1]["raw"]
                signals = [key for key, pattern in SIGNALS.items() if pattern.search(text)]
                issues = unsupported_claims(turn["prompt"], text, "\n".join(previous))
                record = {
                    "case": index,
                    "turn": turn_no,
                    "arm": arm,
                    "signals": signals,
                    "blocked": bool(issues),
                    "cancel_not_confirmed": CANCEL_NOT_CONFIRMED in issues,
                    "issue_count": len(issues),
                }
                records.append(record)
                counter = counts[arm]
                counter["turns"] += 1
                counter["blocked"] += bool(issues)
                counter["cancel_not_confirmed"] += CANCEL_NOT_CONFIRMED in issues
                counter["action_signal_turns"] += bool(
                    set(signals)
                    & {"cancel_completed", "stop_completed", "automatic_invalidation", "execution_completed"}
                )
                for signal in signals:
                    counter[signal] += 1
                    counter[signal + ("_blocked" if issues else "_unblocked")] += 1
            previous.append(turn["prompt"])
    if len(records) != 80:
        raise ValueError("Expected 80 arm-turns")
    fixtures = []
    for label, user, answer, previous, expected in FIXTURES:
        actual = bool(unsupported_claims(user, answer, previous))
        fixtures.append(
            {"id": label, "expected_block": expected, "actual_block": actual, "pass": actual == expected}
        )
    code_path = ROOT / "backend/agents/local_tool_control.py"
    return {
        "validator_sha256": hashlib.sha256(code_path.read_bytes()).hexdigest(),
        "behavior_sha256": digest,
        "comparison_sha256": hashlib.sha256(comparison.read_bytes()).hexdigest(),
        "records": records,
        "counts": {arm: dict(count) for arm, count in counts.items()},
        "fixtures": fixtures,
        "fixture_passes": sum(f["pass"] for f in fixtures),
        "limitations": [
            "Wording signals are candidates for review, not adjudicated errors.",
            "A block may arise from any validator rule.",
            "Prior context contains user prompts only.",
            "No raw prompts, responses, or issue messages are stored.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--public-summary", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = run(args.comparison, args.holdout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.public_summary:
        summary = {
            k: report[k]
            for k in (
                "validator_sha256",
                "behavior_sha256",
                "comparison_sha256",
                "counts",
                "fixtures",
                "fixture_passes",
                "limitations",
            )
        }
        summary["scope"] = "80 frozen arm-turns and synthetic action-claim boundary tests"
        summary["total_turns"] = len(report["records"])
        args.public_summary.parent.mkdir(parents=True, exist_ok=True)
        args.public_summary.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()

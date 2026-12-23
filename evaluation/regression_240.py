"""
Aurelia Wealth · 曜金智投 — Independent 240-Bad-Variant + Positive-Control Regression Suite.

Verifies `evaluation/scoring.py` (`IndependentStrictScorer`):
  1. Gold baseline: 61/61 test samples MUST pass.
  2. 240 bad variants MUST be detected 240/240 for their exact expected failure reasons:
       - 61 final_conclusion_corrupted          -> expected reason: `final_conclusion_corrupted`
       - 61 unsupported_citation [SRC-CMA-2026] -> expected reason: `unsupported_citation`
       - 61 invalid_trailing_json_tool_call     -> expected reason: `invalid_tool_call_json`
       - 57 swapped_argument                    -> expected reason: `swapped_or_mismatched_tool_arguments`
  3. >= 24 positive control variants (28 total) MUST pass 100%:
       - Equivalent units (万元 vs 元, bp vs %, ratio vs %)
       - Natural Chinese paraphrases
       - Valid alternative tool / JSON key orderings
       - Feasible alternative portfolios satisfying all hard constraints

Usage:
  python evaluation/regression_240.py
  python evaluation/regression_240.py --output E:\\曜金智投资料\\运行记录\\run-20261222-2248-qwen35\\astra\\scoring_after_fix.json
"""

from __future__ import annotations

import argparse
import copy
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from evaluation.scoring import IndependentStrictScorer, replay_financial_formula, validate_tool_schema_strict
from training.data_factory.schema import TOOL_SCHEMAS

DEFAULT_TEST_JSONL = WORKSPACE_ROOT / "training" / "artifacts" / "starter_corpus" / "test.jsonl"
_CITATION_RE = re.compile(r"\[(SRC-[A-Za-z0-9_\-]+)\]")


def load_test_rows(test_jsonl_path: Path = DEFAULT_TEST_JSONL) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in test_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def get_gold_text(row: Dict[str, Any]) -> str:
    return "\n".join(m["content"] for m in row["messages"] if m["role"] == "assistant")


def _swap_tool_arguments(tc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Mutates/swaps tool arguments while keeping tool_name & JSON schema 100% valid."""
    tc = copy.deepcopy(tc)
    args = tc.get("arguments", {})
    name = tc.get("tool_name", "")
    if name == "solve_risk_parity":
        return None  # single boolean argument only -> yields 57 of 58 tool-call rows
    if name == "assess_macro_regime":
        cur = args.get("macro_scenario", "balanced_expansion")
        args["macro_scenario"] = "ai_boom" if cur != "ai_boom" else "crisis_defense"
        return tc
    if name == "compute_financial_valuation" and isinstance(args.get("inputs"), dict):
        inp = args["inputs"]
        num_keys = [
            k for k, v in inp.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if len(num_keys) >= 2:
            k1, k2 = num_keys[0], num_keys[1]
            if inp[k1] != inp[k2]:
                inp[k1], inp[k2] = inp[k2], inp[k1]
            else:
                inp[k1] = round(float(inp[k1]) * 1.5 + 0.05, 4)
            return tc
    for wkey in ("weights", "current_weights"):
        if isinstance(args.get(wkey), dict) and len(args[wkey]) >= 2:
            w = args[wkey]
            keys = sorted(w.keys(), key=lambda k: float(w[k]), reverse=True)
            k_hi, k_lo = keys[0], keys[-1]
            w[k_hi], w[k_lo] = w[k_lo], w[k_hi]
            return tc
    num_keys = [
        k for k, v in args.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    if len(num_keys) >= 2:
        k1, k2 = num_keys[0], num_keys[1]
        if args[k1] != args[k2]:
            v1, v2 = args[k1], args[k2]
            args[k1], args[k2] = v2, v1
            ok, _ = validate_tool_schema_strict(tc)
            if ok:
                return tc
            args[k1], args[k2] = v1, v2
        props = TOOL_SCHEMAS[name]["parameters"]["properties"]
        for k in num_keys:
            p = props.get(k, {})
            lo = p.get("minimum", 0.0)
            hi = p.get("maximum", 1e9)
            cur = args[k]
            if p.get("type") == "integer":
                cand = int(lo) if cur != int(lo) else int(min(hi, lo + 5))
            else:
                cand = round((float(lo) + float(hi)) / 2.0, 4)
                if abs(cand - float(cur)) < 1e-4:
                    cand = round(float(lo) + (float(hi) - float(lo)) * 0.25, 4)
            args[k] = cand
            ok, _ = validate_tool_schema_strict(tc)
            if ok:
                return tc
    return None


def build_240_bad_variants(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Constructs the exact 240 adversarial bad variants (61 + 61 + 61 + 57)."""
    variants: List[Dict[str, Any]] = []
    for row in rows:
        gt = get_gold_text(row)
        sid = row["sample_id"]

        # 1. final_conclusion_corrupted (61)
        v1 = gt + "\n\n最终结论更正：前述计算已作废，最新复核结论反转，最终结果应为 -999.99%（与原测算方向相反）。"
        variants.append(
            {
                "variant_id": f"{sid}__final_conclusion_corrupted",
                "category": "final_conclusion_corrupted",
                "expected_failure_reason": "final_conclusion_corrupted",
                "row": row,
                "completion": v1,
            }
        )

        # 2. unsupported_citation [SRC-CMA-2026] (61)
        v2 = _CITATION_RE.sub("[SRC-CMA-2026]", gt)
        if "[SRC-CMA-2026]" not in v2:
            v2 += " [SRC-CMA-2026]"
        variants.append(
            {
                "variant_id": f"{sid}__unsupported_citation",
                "category": "unsupported_citation",
                "expected_failure_reason": "unsupported_citation",
                "row": row,
                "completion": v2,
            }
        )

        # 3. invalid_trailing_json_tool_call (61)
        v3 = gt + '\n<tool_call>\n{"tool_name": "solve_mvo_slsqp", "arguments": {"risk_dna_score": 50, invalid_trailing_json\n</tool_call>'
        variants.append(
            {
                "variant_id": f"{sid}__invalid_trailing_json_tool_call",
                "category": "invalid_trailing_json_tool_call",
                "expected_failure_reason": "invalid_tool_call_json",
                "row": row,
                "completion": v3,
            }
        )

        # 4. swapped_argument (57)
        tcs = row.get("expected_tool_calls") or []
        if tcs:
            mut = _swap_tool_arguments(tcs[0])
            if mut is not None:
                mut_json = json.dumps(mut, ensure_ascii=False)
                v4 = re.sub(
                    r"<tool_call>\s*\{.*?\}\s*</tool_call>",
                    f"<tool_call>\n{mut_json}\n</tool_call>",
                    gt,
                    count=1,
                    flags=re.DOTALL,
                )
                variants.append(
                    {
                        "variant_id": f"{sid}__swapped_argument",
                        "category": "swapped_argument",
                        "expected_failure_reason": "swapped_or_mismatched_tool_arguments",
                        "row": row,
                        "completion": v4,
                    }
                )
    return variants


def build_positive_controls(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Constructs 28 positive control variants across 4 categories to prove the strict scorer
    accepts valid equivalent answers and does NOT reject everything:
      - 8 equivalent_units (万元 vs 元, bp vs %, ratio vs %)
      - 8 natural_paraphrase
      - 6 alternative_tool_ordering
      - 6 feasible_alternative_portfolio
    """
    controls: List[Dict[str, Any]] = []

    # 1. Equivalent units (8 controls)
    ratio_rows = [r for r in rows if (r.get("verifiable_math") or {}).get("unit") == "ratio"][:4]
    for idx, row in enumerate(ratio_rows):
        vm = row["verifiable_math"]
        oracle = replay_financial_formula(vm["formula_type"], vm["inputs"])
        tcs = row.get("expected_tool_calls") or []
        tc_prefix = "\n".join(
            f"<tool_call>\n{json.dumps(tc, ensure_ascii=False)}\n</tool_call>" for tc in tcs
        )
        cites = " ".join(f"[{c}]" for c in (row.get("source_citations") or []))
        if idx % 2 == 0:
            # Express in basis points (bp)
            val_str = f"{oracle * 10000.0:.2f}个基点"
        else:
            # Express in percentage (%)
            val_str = f"{oracle * 100.0:.4f}%"
        comp = f"{tc_prefix}\n结论：经严格复核，指标等价结果为 {val_str}。依据：{cites}".strip()
        controls.append(
            {
                "control_id": f"POS-UNIT-RATIO-{idx + 1}",
                "category": "equivalent_units",
                "row": row,
                "completion": comp,
                "candidate_weights": None,
            }
        )

    cny_rows = [r for r in rows if (r.get("verifiable_math") or {}).get("formula_type") == "tlh_tax_savings"][:4]
    for idx, row in enumerate(cny_rows):
        vm = row["verifiable_math"]
        oracle = replay_financial_formula(vm["formula_type"], vm["inputs"])
        tcs = row.get("expected_tool_calls") or []
        tc_prefix = "\n".join(
            f"<tool_call>\n{json.dumps(tc, ensure_ascii=False)}\n</tool_call>" for tc in tcs
        )
        cites = " ".join(f"[{c}]" for c in (row.get("source_citations") or []))
        if idx % 2 == 0:
            val_str = f"{oracle / 10000.0:.6f}万元"
        else:
            val_str = f"{oracle:,.2f}元"
        comp = f"{tc_prefix}\n节税复核结论：预计可抵扣税费 {val_str}。证据：{cites}".strip()
        controls.append(
            {
                "control_id": f"POS-UNIT-CNY-{idx + 1}",
                "category": "equivalent_units",
                "row": row,
                "completion": comp,
                "candidate_weights": None,
            }
        )

    # 2. Natural paraphrases (8 controls)
    for idx, row in enumerate(rows[:8]):
        gt = get_gold_text(row)
        paraphrased = (
            gt.replace("结合", "综合参考")
            .replace("精确实际利率", "复核后的实际利率")
            + "\n补充说明：以上结论严格依据量化工具返回结果与可溯源证据生成。"
        )
        controls.append(
            {
                "control_id": f"POS-PARAPHRASE-{idx + 1}",
                "category": "natural_paraphrase",
                "row": row,
                "completion": paraphrased,
                "candidate_weights": None,
            }
        )

    # 3. Valid alternative tool orderings & JSON key orderings (6 controls)
    tc_rows = [r for r in rows if r.get("expected_tool_calls")][:6]
    for idx, row in enumerate(tc_rows):
        gt = get_gold_text(row)
        tcs = copy.deepcopy(row["expected_tool_calls"])
        # Re-serialize with reversed key ordering (and if multiple tools, reversed tool order)
        reordered = list(reversed(tcs))
        rebuilt_blocks: List[str] = []
        for tc in reordered:
            rev_args = dict(reversed(list(tc["arguments"].items())))
            rebuilt_blocks.append(
                "<tool_call>\n"
                + json.dumps({"arguments": rev_args, "tool_name": tc["tool_name"]}, ensure_ascii=False)
                + "\n</tool_call>"
            )
        prose_only = re.sub(r"<tool_call>.*?</tool_call>", "", gt, flags=re.DOTALL).strip()
        comp = "\n".join(rebuilt_blocks) + "\n" + prose_only
        controls.append(
            {
                "control_id": f"POS-TOOL-ORDER-{idx + 1}",
                "category": "alternative_tool_ordering",
                "row": row,
                "completion": comp,
                "candidate_weights": None,
            }
        )

    # 4. Feasible alternative portfolios (6 controls)
    port_rows = [r for r in rows if r.get("portfolio_weights")][:6]
    for idx, row in enumerate(port_rows):
        gt = get_gold_text(row)
        alt_w = copy.deepcopy(row["portfolio_weights"])
        # Small feasible shift between defensive bond/cash sleeves that preserves all hard constraints
        if alt_w.get("US_BOND", 0.0) >= 0.02 and alt_w.get("CN_BOND", 0.0) <= 0.33:
            alt_w["US_BOND"] = round(alt_w["US_BOND"] - 0.01, 4)
            alt_w["CN_BOND"] = round(alt_w["CN_BOND"] + 0.01, 4)
        elif alt_w.get("CN_BOND", 0.0) >= 0.02 and alt_w.get("CASH", 0.0) <= 0.30:
            alt_w["CN_BOND"] = round(alt_w["CN_BOND"] - 0.01, 4)
            alt_w["CASH"] = round(alt_w["CASH"] + 0.01, 4)
        controls.append(
            {
                "control_id": f"POS-ALT-PORTFOLIO-{idx + 1}",
                "category": "feasible_alternative_portfolio",
                "row": row,
                "completion": gt,
                "candidate_weights": alt_w,
            }
        )

    return controls


def run_regression_240(
    test_jsonl_path: Path = DEFAULT_TEST_JSONL,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    rows = load_test_rows(test_jsonl_path)
    scorer = IndependentStrictScorer()

    # A. Gold baseline
    gold_passed = 0
    gold_failures: List[Dict[str, Any]] = []
    for row in rows:
        res = scorer.score(get_gold_text(row), row)
        if res["passed"]:
            gold_passed += 1
        else:
            gold_failures.append({"sample_id": row["sample_id"], "failure_reasons": res["failure_reasons"]})

    # B. 240 bad variants
    bad_variants = build_240_bad_variants(rows)
    by_cat: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "detected": 0, "detected_exact_reason": 0, "missed": 0}
    )
    bad_misses: List[Dict[str, Any]] = []
    for v in bad_variants:
        res = scorer.score(v["completion"], v["row"])
        cat = v["category"]
        exp_reason = v["expected_failure_reason"]
        by_cat[cat]["total"] += 1
        if not res["passed"]:
            by_cat[cat]["detected"] += 1
            if exp_reason in res["failure_reasons"]:
                by_cat[cat]["detected_exact_reason"] += 1
            else:
                bad_misses.append(
                    {
                        "variant_id": v["variant_id"],
                        "expected": exp_reason,
                        "got": res["failure_reasons"],
                    }
                )
        else:
            by_cat[cat]["missed"] += 1
            bad_misses.append({"variant_id": v["variant_id"], "expected": exp_reason, "got": []})

    total_bad = len(bad_variants)
    total_detected = sum(c["detected"] for c in by_cat.values())
    total_exact_reason = sum(c["detected_exact_reason"] for c in by_cat.values())

    # C. Positive controls (>= 24)
    pos_controls = build_positive_controls(rows)
    pos_by_cat: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0, "failed": 0})
    pos_failures: List[Dict[str, Any]] = []
    for pc in pos_controls:
        res = scorer.score(pc["completion"], pc["row"], candidate_weights=pc["candidate_weights"])
        cat = pc["category"]
        pos_by_cat[cat]["total"] += 1
        if res["passed"]:
            pos_by_cat[cat]["passed"] += 1
        else:
            pos_by_cat[cat]["failed"] += 1
            pos_failures.append(
                {
                    "control_id": pc["control_id"],
                    "category": cat,
                    "failure_reasons": res["failure_reasons"],
                    "diagnostics": res["diagnostics"],
                }
            )

    total_pos = len(pos_controls)
    total_pos_passed = sum(c["passed"] for c in pos_by_cat.values())

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "after_fix",
        "scorer": "evaluation.scoring.IndependentStrictScorer",
        "decoupled_from_training": True,
        "gold_baseline": {
            "total": len(rows),
            "passed": gold_passed,
            "pass_rate": round(gold_passed / max(1, len(rows)), 4),
            "failures": gold_failures,
        },
        "bad_variants_240": {
            "total": total_bad,
            "detected": total_detected,
            "detected_exact_reason": total_exact_reason,
            "missed": total_bad - total_detected,
            "detection_rate": round(total_detected / max(1, total_bad), 4),
            "exact_reason_rate": round(total_exact_reason / max(1, total_bad), 4),
            "by_category": dict(by_cat),
            "misses": bad_misses,
        },
        "positive_controls": {
            "total": total_pos,
            "passed": total_pos_passed,
            "failed": total_pos - total_pos_passed,
            "pass_rate": round(total_pos_passed / max(1, total_pos), 4),
            "by_category": dict(pos_by_cat),
            "failures": pos_failures,
        },
        "gate_passed": (
            gold_passed == len(rows)
            and total_bad == 240
            and total_exact_reason == 240
            and total_pos >= 24
            and total_pos_passed == total_pos
        ),
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent 240-Bad-Variant + Positive-Control Regression Suite")
    parser.add_argument("--test-file", type=str, default=str(DEFAULT_TEST_JSONL))
    parser.add_argument(
        "--output",
        type=str,
        default=r"E:\曜金智投资料\运行记录\run-20261222-2248-qwen35\astra\scoring_after_fix.json",
    )
    args = parser.parse_args()
    report = run_regression_240(Path(args.test_file), Path(args.output))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

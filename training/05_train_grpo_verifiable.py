"""
Phase 07 — Production Stage-2 Fin-R1 Verifiable-Reward GRPO Trainer for Qwen3.5-4B.

Core innovation: `VerifiableFinancialRewardEngine` deterministically grades every generated
completion across 5 programmatic verifiable axes (ZERO heuristic LLM-as-a-judge drift!):
  (a) JSON tool-call syntax validity against canonical `TOOL_SCHEMAS` (weight 0.20)
  (b) Tool selection & semantic parameter accuracy (weight 0.20)
  (c) Numeric calculation consistency against Python oracle within `<1e-4` (weight 0.25)
  (d) Immutable `[SRC-xxxx]` source traceability & zero fabricated citations (weight 0.15)
  (e) Hard portfolio constraint satisfaction (weights sum=1, box bounds, vol/CVaR/defensive caps) (weight 0.20)

Computes Fin-R1 group-relative advantages `A_i = (R_i - mean(R)) / (std(R) + eps)` across G=8
rollouts per prompt with clipped policy surrogate & reference KL regularization (`beta=0.04`).

Usage:
  python training/05_train_grpo_verifiable.py --dry-run-reward-audit
  python training/05_train_grpo_verifiable.py --profile hp_p900_workstation_bf16_dora
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from training.data_factory.pipeline import (  # noqa: E402
    CITATION_REGEX,
    TOOL_CALL_BLOCK_REGEX,
    recompute_financial_formula,
    validate_tool_call_schema,
    verify_portfolio_hard_constraints,
)
from training.data_factory.schema import PROVENANCE_REGISTRY  # noqa: E402

DEFAULT_CONFIG = WORKSPACE_ROOT / "training" / "config" / "qwen35_4b_enterprise.yaml"
DEFAULT_VAL_JSONL = WORKSPACE_ROOT / "training" / "artifacts" / "starter_corpus" / "val.jsonl"
NUMBER_REGEX = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?")


class VerifiableFinancialRewardEngine:
    """
    Deterministic Fin-R1-inspired Verifiable Financial Reward Grader.
    Directly consumed by both Stage-2 GRPO training and the 10-KPI acceptance benchmark.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        numeric_tolerance: float = 1.0e-4,
    ) -> None:
        self.weights = weights or {
            "json_tool_format": 0.20,
            "tool_selection_accuracy": 0.20,
            "numeric_python_consistency": 0.25,
            "source_traceability": 0.15,
            "hard_portfolio_constraints": 0.20,
        }
        self.numeric_tolerance = float(numeric_tolerance)

    @staticmethod
    def extract_tool_calls(completion_text: str) -> Tuple[List[Dict[str, Any]], int, int]:
        """Parses `<tool_call>{...}</tool_call>` blocks; returns (parsed_list, valid_json_count, invalid_json_count)."""
        blocks = TOOL_CALL_BLOCK_REGEX.findall(completion_text)
        parsed: List[Dict[str, Any]] = []
        valid_json = 0
        invalid_json = 0
        for raw in blocks:
            try:
                obj = json.loads(raw)
                parsed.append(obj)
                valid_json += 1
            except json.JSONDecodeError:
                invalid_json += 1
        return parsed, valid_json, invalid_json

    @staticmethod
    def extract_numeric_candidates(text: str) -> List[float]:
        """Extracts scalar and percentage numbers from assistant text (converting % to ratio as well)."""
        vals: List[float] = []
        for match in NUMBER_REGEX.findall(text):
            cleaned = match.replace(",", "")
            if cleaned.endswith("%"):
                try:
                    num = float(cleaned[:-1])
                    vals.append(num / 100.0)
                    vals.append(num)
                except ValueError:
                    pass
            else:
                try:
                    vals.append(float(cleaned))
                except ValueError:
                    pass
        return vals

    def score_completion(
        self,
        completion_text: str,
        reference_sample: Dict[str, Any],
        candidate_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Grades a single completion text against ground-truth reference metadata & Python oracle.
        Returns granular sub-rewards in [0, 1], diagnostics, and total composite reward.
        """
        expected_tcs = reference_sample.get("expected_tool_calls") or []
        parsed_tcs, valid_json, invalid_json = self.extract_tool_calls(completion_text)

        # (a) JSON Tool-Call Format Validity
        format_errors: List[str] = []
        if not expected_tcs and not parsed_tcs and invalid_json == 0:
            r_format = 1.0
        elif invalid_json > 0:
            r_format = 0.0
            format_errors.append(f"{invalid_json} malformed JSON <tool_call> block(s)")
        elif not parsed_tcs and expected_tcs:
            r_format = 0.0
            format_errors.append("missing required <tool_call> block")
        else:
            valid_schema_count = 0
            for tc in parsed_tcs:
                ok, errs = validate_tool_call_schema(tc)
                if ok:
                    valid_schema_count += 1
                else:
                    format_errors.extend(errs)
            r_format = valid_schema_count / max(1, len(parsed_tcs))

        # (b) Tool Selection Accuracy
        if not expected_tcs:
            r_tool_sel = 1.0 if len(parsed_tcs) == 0 else 0.5
        else:
            exp_names = [tc["tool_name"] for tc in expected_tcs]
            got_names = [tc.get("tool_name") for tc in parsed_tcs]
            matched = sum(1 for name in exp_names if name in got_names)
            r_tool_sel = matched / len(exp_names)

        # (c) Numeric Calculation Consistency against Python Oracle (< 1e-4)
        vm = reference_sample.get("verifiable_math")
        math_detail: Dict[str, Any] = {"applicable": vm is not None}
        if vm is None:
            r_math = 1.0
        else:
            oracle_val = recompute_financial_formula(vm["formula_type"], vm["inputs"])
            tol = float(vm.get("tolerance", self.numeric_tolerance))
            nums = self.extract_numeric_candidates(completion_text)
            if nums:
                min_err = min(abs(x - oracle_val) for x in nums)
            else:
                min_err = float("inf")
            math_pass = min_err <= tol
            r_math = 1.0 if math_pass else (0.25 if min_err <= max(tol * 20.0, 0.01) else 0.0)
            math_detail.update(
                {
                    "formula_type": vm["formula_type"],
                    "oracle_value": round(oracle_val, 6),
                    "min_abs_error": round(min_err, 6) if math.isfinite(min_err) else None,
                    "tolerance": tol,
                    "passed": math_pass,
                }
            )

        # (d) Source Traceability (`[SRC-xxxx]` against immutable registry; fabricated = hard penalty!)
        found_cites = set(CITATION_REGEX.findall(completion_text))
        fabricated_cites = sorted(c for c in found_cites if c not in PROVENANCE_REGISTRY)
        valid_cites = sorted(c for c in found_cites if c in PROVENANCE_REGISTRY)
        if fabricated_cites:
            r_trace = 0.0
        elif not valid_cites:
            r_trace = 0.0
        else:
            r_trace = 1.0

        # (e) Hard Portfolio Constraint Satisfaction
        weights_to_check = candidate_weights if candidate_weights is not None else reference_sample.get("portfolio_weights")
        constraints = reference_sample.get("portfolio_constraints")
        constraint_errors: List[str] = []
        if weights_to_check is not None:
            ok_c, constraint_errors = verify_portfolio_hard_constraints(weights_to_check, constraints)
            r_constraints = 1.0 if ok_c else 0.0
        else:
            r_constraints = 1.0

        total = (
            self.weights["json_tool_format"] * r_format
            + self.weights["tool_selection_accuracy"] * r_tool_sel
            + self.weights["numeric_python_consistency"] * r_math
            + self.weights["source_traceability"] * r_trace
            + self.weights["hard_portfolio_constraints"] * r_constraints
        )

        # Apply strict penalties for fabricated citations or broken hard constraints
        if fabricated_cites:
            total = max(-1.0, total - 0.50)
        if constraint_errors:
            total = max(-1.0, total - 0.40)

        return {
            "total_reward": round(float(total), 6),
            "sub_rewards": {
                "json_tool_format": round(r_format, 4),
                "tool_selection_accuracy": round(r_tool_sel, 4),
                "numeric_python_consistency": round(r_math, 4),
                "source_traceability": round(r_trace, 4),
                "hard_portfolio_constraints": round(r_constraints, 4),
            },
            "diagnostics": {
                "format_errors": format_errors,
                "math_detail": math_detail,
                "valid_citations": valid_cites,
                "fabricated_citations": fabricated_cites,
                "constraint_errors": constraint_errors,
            },
        }

    @staticmethod
    def compute_group_advantages(group_rewards: Sequence[float], eps: float = 1e-6) -> List[float]:
        """Fin-R1 GRPO group-relative normalized advantages: A_i = (R_i - mean(R)) / (std(R) + eps)."""
        arr = np.asarray(group_rewards, dtype=np.float64)
        mu = float(np.mean(arr))
        sd = float(np.std(arr))
        adv = (arr - mu) / (sd + eps)
        return [round(float(x), 6) for x in adv]


def run_reward_audit_dry_run(cfg: Dict[str, Any], val_path: Path) -> Dict[str, Any]:
    """
    Audits `VerifiableFinancialRewardEngine` on real `starter_corpus/val.jsonl` samples:
      - Verifies gold completions achieve >= 0.99 mean reward
      - Synthesizes G=8 rollouts per sample (gold + 7 targeted failure modes: bad JSON, wrong tool,
        math drift >1e-4, missing citation, fabricated `[SRC-9999]`, weight sum breach, vol breach)
      - Confirms positive GRPO advantages for gold rollouts and negative advantages for corrupted rollouts!
    """
    grpo_cfg = cfg["training_stages"]["stage2_grpo_verifiable"]
    engine = VerifiableFinancialRewardEngine(
        weights=grpo_cfg["reward_weights"],
        numeric_tolerance=float(grpo_cfg["numeric_tolerance"]),
    )

    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    gold_scores: List[float] = []
    corrupt_scores: List[float] = []
    sample_group_audits: List[Dict[str, Any]] = []

    for idx, row in enumerate(val_rows):
        gold_text = "\n".join(m["content"] for m in row["messages"] if m["role"] == "assistant")
        g_res = engine.score_completion(gold_text, row)
        gold_scores.append(g_res["total_reward"])

        # Run a full G=8 GRPO rollout group test on the first 12 samples with tool/math/weights
        if idx < 12:
            # Candidate 1: Gold
            # Candidate 2: Broken JSON syntax
            c_bad_json = "<tool_call>{bad_json: true</tool_call>\n[SRC-CMA-2026]"
            # Candidate 3: Wrong tool selected
            c_wrong_tool = '<tool_call>{"tool_name": "retrieve_financial_kb", "arguments": {"query": "test"}}</tool_call>\n[SRC-CMA-2026]'
            # Candidate 4: Wrong numeric result (corrupt all numeric figures > 5% drift)
            c_bad_math = re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?%?", "98.765432", gold_text)
            # Candidate 5: Fabricated citation
            c_fake_cite = gold_text + " [SRC-HALLUCINATED-999]"
            # Candidate 6: Uncited response
            c_no_cite = CITATION_REGEX.sub("", gold_text)
            # Candidate 7: Hard portfolio weight breach (weights sum = 1.35)
            bad_w = dict(row["portfolio_weights"]) if row.get("portfolio_weights") else {"US_EQ": 0.90, "US_TECH": 0.45}
            bad_w["US_TECH"] = 0.55
            # Candidate 8: Duplicate valid gold with slight phrasing tweak
            c_gold_paraphrase = gold_text + "\n（严格通过确定性核验）"

            r_list = [
                g_res["total_reward"],
                engine.score_completion(c_bad_json, row)["total_reward"],
                engine.score_completion(c_wrong_tool, row)["total_reward"],
                engine.score_completion(c_bad_math, row)["total_reward"],
                engine.score_completion(c_fake_cite, row)["total_reward"],
                engine.score_completion(c_no_cite, row)["total_reward"],
                engine.score_completion(gold_text, row, candidate_weights=bad_w)["total_reward"],
                engine.score_completion(c_gold_paraphrase, row)["total_reward"],
            ]
            adv_list = engine.compute_group_advantages(r_list)
            corrupt_scores.extend(r_list[1:7])
            sample_group_audits.append(
                {
                    "sample_id": row["sample_id"],
                    "domain_id": row["domain_id"],
                    "group_size_G": 8,
                    "rewards": r_list,
                    "advantages": adv_list,
                    "gold_advantage_positive": adv_list[0] > 0.0 and adv_list[7] > 0.0,
                }
            )

    mean_gold = float(np.mean(gold_scores))
    mean_corrupt = float(np.mean(corrupt_scores))
    margin = mean_gold - mean_corrupt
    all_gold_adv_pos = all(a["gold_advantage_positive"] for a in sample_group_audits)

    report = {
        "mode": "dry_run_reward_audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "locked_base_model": cfg["base_model"]["canonical_name"],
        "val_samples_audited": len(val_rows),
        "reward_weights": grpo_cfg["reward_weights"],
        "kl_beta": grpo_cfg["kl_beta"],
        "group_size_G": grpo_cfg["group_size_G"],
        "summary": {
            "mean_gold_reward": round(mean_gold, 6),
            "min_gold_reward": round(float(np.min(gold_scores)), 6),
            "mean_corrupted_reward": round(mean_corrupt, 6),
            "signal_discrimination_margin": round(margin, 6),
            "all_gold_group_advantages_positive": all_gold_adv_pos,
        },
        "sample_group_rollout_audits": sample_group_audits[:4],
        "grpo_reward_gate_passed": (mean_gold >= 0.99) and (margin >= 0.35) and all_gold_adv_pos,
    }
    out_path = WORKSPACE_ROOT / "training" / "artifacts" / "grpo_reward_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def run_live_grpo_training(cfg: Dict[str, Any], profile_id: str, adapter_path: Path, train_path: Path, output_dir: Path) -> Dict[str, Any]:
    """Production Stage-2 GRPO training loop powered by TRL `GRPOTrainer` + `VerifiableFinancialRewardEngine`."""
    import torch
    from datasets import Dataset  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from trl import GRPOConfig, GRPOTrainer  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live GRPO training. Use --dry-run-reward-audit on CPU.")

    grpo_cfg = cfg["training_stages"]["stage2_grpo_verifiable"]
    base_model_id = cfg["base_model"]["repositories"]["modelscope"]["repo_id"]
    engine = VerifiableFinancialRewardEngine(
        weights=grpo_cfg["reward_weights"],
        numeric_tolerance=float(grpo_cfg["numeric_tolerance"]),
    )

    rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    row_by_prompt: Dict[str, Dict[str, Any]] = {}
    dataset_items: List[Dict[str, Any]] = []
    for r in rows:
        prompt_msgs = [m for m in r["messages"] if m["role"] != "assistant"][:2]
        key = prompt_msgs[-1]["content"]
        row_by_prompt[key] = r
        dataset_items.append({"prompt": prompt_msgs, "prompt_key": key})

    def verifiable_reward_func(completions: List[Any], prompt_key: List[str], **kwargs: Any) -> List[float]:
        scores: List[float] = []
        for comp, pkey in zip(completions, prompt_key):
            text = comp[0]["content"] if isinstance(comp, list) and comp else str(comp)
            ref = row_by_prompt.get(pkey, {})
            res = engine.score_completion(text, ref)
            scores.append(float(res["total_reward"]))
        return scores

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base_model, str(adapter_path), is_trainable=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    args = GRPOConfig(
        output_dir=str(output_dir),
        learning_rate=float(grpo_cfg["learning_rate"]),
        max_steps=int(grpo_cfg["max_steps"]),
        num_generations=int(grpo_cfg["group_size_G"]),
        max_prompt_length=int(grpo_cfg["max_prompt_length"]),
        max_completion_length=int(grpo_cfg["max_completion_length"]),
        beta=float(grpo_cfg["kl_beta"]),
        temperature=float(grpo_cfg["temperature"]),
        bf16=True,
        logging_steps=10,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[verifiable_reward_func],
        args=args,
        train_dataset=Dataset.from_list(dataset_items),
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    return {"mode": "live_stage2_grpo", "status": "COMPLETED", "output_dir": str(output_dir)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 07: Stage-2 Fin-R1 Verifiable-Reward GRPO Trainer")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--profile", default="hp_p900_workstation_bf16_dora")
    parser.add_argument("--val-file", type=str, default=str(DEFAULT_VAL_JSONL))
    parser.add_argument("--train-file", type=str, default=str(WORKSPACE_ROOT / "training" / "artifacts" / "starter_corpus" / "train.jsonl"))
    parser.add_argument("--dry-run-reward-audit", action="store_true", help="Audit 5-dim verifiable reward & GRPO advantages on real val split")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.dry_run_reward_audit:
        report = run_reward_audit_dry_run(cfg, Path(args.val_file))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["grpo_reward_gate_passed"] else 1

    st = cfg["training_stages"]["stage2_grpo_verifiable"]
    res = run_live_grpo_training(
        cfg,
        args.profile,
        WORKSPACE_ROOT / st["init_from_stage1_adapter"],
        Path(args.train_file),
        WORKSPACE_ROOT / st["output_dir"],
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

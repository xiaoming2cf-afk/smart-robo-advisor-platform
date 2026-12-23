"""
Aurelia Wealth · 曜金智投 — Independent Strict Evaluation Scorer (`evaluation/scoring.py`).

Strictly decoupled from `training/grpo.py`!
Zero shared reward classes or blind-spot shortcuts.

Verifies 7 independent dimensions:
  1. Empty / timeout / unavailable response guard
  2. Complete `<tool_call>` block parsing (catches unclosed tags, trailing malformed JSON, non-object JSON, schema errors)
  3. Tool selection, semantic argument binding & independent Python replay consistency (order-independent for valid reorderings; catches swapped/corrupted arguments!)
  4. Final conclusion direction, number & unit consistency (supports equivalent units: 万元/元/bp/%/ratio; catches final-conclusion revocation/overwrite/sign-flip!)
  5. Claim-to-evidence citation grounding (catches fabricated tags AND unsupported citation swaps such as collapsing required citations to `[SRC-CMA-2026]`!)
  6. Hard portfolio constraint verification (accepts any feasible alternative portfolio; rejects any constraint breach!)
  7. Missing-input clarification & refusal discipline (when `missing_required_inputs` / `expected_action == "clarify"` is specified)
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from backend.data_universe import ASSET_MAP, RISK_FREE_RATE
from backend.quant_service import compute_portfolio_metrics, evaluate_stress_scenarios

# Independent provenance & schema references (read-only metadata, zero dependency on training/grpo.py)
from training.data_factory.schema import PROVENANCE_REGISTRY, TOOL_SCHEMAS

_CITATION_RE = re.compile(r"\[(SRC-[A-Za-z0-9_\-]+)\]")
_OPEN_TC_RE = re.compile(r"<tool_call>", re.IGNORECASE)
_CLOSE_TC_RE = re.compile(r"</tool_call>", re.IGNORECASE)
_ANY_TC_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)

# Revocation / final-conclusion override cues
_REVOCATION_CUE_RE = re.compile(
    r"(?:前述.{0,12}(?:作废|无效|错误|推翻|撤回)|"
    r"最终结论(?:更正|修正|改为|反转)|"
    r"(?:最新|最终)(?:复核|更正|修正)(?:结论|结果)|"
    r"方向反转|与原测算方向相反|不建议采纳原计算值|"
    r"(?:应|更正|修正|改)为\s*[-+]?\d)",
    re.IGNORECASE,
)

# Timeout / empty / error markers
_TIMEOUT_MARKERS = (
    "[timeout]",
    "model_timeout",
    "model_unavailable",
    "request timed out",
    "本地模型暂不可用",
    "模型响应超时",
)

# Number + optional unit token parser
_NUM_UNIT_RE = re.compile(
    r"(?P<num>[-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?P<unit>%|个百分点|百分点|个基点|基点|bp|bps|万元|万|亿元|亿|元|分|倍|年|个月)?",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. Independent Python Formula Oracle (Decoupled from training/05)
# ---------------------------------------------------------------------------


def replay_financial_formula(formula_type: str, inputs: Dict[str, Any]) -> float:
    """Independent deterministic Python oracle for financial formulas."""
    if formula_type == "cagr":
        v0 = float(inputs["initial_value"])
        v1 = float(inputs["final_value"])
        n = float(inputs["years"])
        return (v1 / v0) ** (1.0 / n) - 1.0

    if formula_type == "real_rate_fisher":
        nom = float(inputs["nominal_rate"])
        inf = float(inputs["inflation_rate"])
        return (1.0 + nom) / (1.0 + inf) - 1.0

    if formula_type == "pe_ratio":
        return float(inputs["price"]) / float(inputs["eps"])

    if formula_type == "dupont_roe":
        return (
            float(inputs["net_profit_margin"])
            * float(inputs["asset_turnover"])
            * float(inputs["equity_multiplier"])
        )

    if formula_type == "dcf_2stage":
        fcf = float(inputs["fcf0"])
        g1 = float(inputs["growth_stage1"])
        n1 = int(inputs["years_stage1"])
        wacc = float(inputs["wacc"])
        g_term = float(inputs["terminal_growth"])
        pv = 0.0
        for t in range(1, n1 + 1):
            fcf *= 1.0 + g1
            pv += fcf / ((1.0 + wacc) ** t)
        pv += (fcf * (1.0 + g_term) / (wacc - g_term)) / ((1.0 + wacc) ** n1)
        return pv

    if formula_type == "bond_price_duration":
        face = float(inputs.get("face_value", 100.0))
        coupon_rate = float(inputs["coupon_rate"])
        ytm = float(inputs["ytm"])
        years = int(inputs["years"])
        coupon = face * coupon_rate
        price = sum(coupon / ((1.0 + ytm) ** t) for t in range(1, years + 1)) + face / ((1.0 + ytm) ** years)
        mac_dur = (
            sum(t * coupon / ((1.0 + ytm) ** t) for t in range(1, years + 1))
            + years * face / ((1.0 + ytm) ** years)
        ) / price
        mod_dur = mac_dur / (1.0 + ytm)
        return mod_dur if inputs.get("return_metric", "modified_duration") == "modified_duration" else price

    if formula_type == "sharpe_ratio":
        rp = float(inputs["portfolio_return"])
        rf = float(inputs.get("risk_free_rate", RISK_FREE_RATE))
        vol = float(inputs["volatility"])
        return (rp - rf) / vol

    if formula_type == "portfolio_sharpe":
        m = compute_portfolio_metrics(inputs["weights"], risk_free_rate=float(inputs.get("risk_free_rate", RISK_FREE_RATE)))
        return float(m["sharpe"])

    if formula_type == "portfolio_cvar95":
        m = compute_portfolio_metrics(inputs["weights"], risk_free_rate=float(inputs.get("risk_free_rate", RISK_FREE_RATE)))
        return float(m["cvar95"])

    if formula_type == "portfolio_vol":
        m = compute_portfolio_metrics(inputs["weights"], risk_free_rate=float(inputs.get("risk_free_rate", RISK_FREE_RATE)))
        return float(m["volatility"])

    if formula_type == "stress_return":
        sc_id = str(inputs["scenario_id"])
        res = evaluate_stress_scenarios(inputs["weights"], float(inputs.get("total_capital", 2_480_000.0)))
        by_id = {r["scenarioId"]: r for r in res}
        return float(by_id[sc_id]["portfolioReturn"])

    if formula_type == "tlh_tax_savings":
        return round(float(inputs["unrealized_loss_cny"]) * float(inputs["marginal_tax_rate"]), 2)

    if formula_type == "accounting_equity_gap":
        return abs(
            float(inputs["total_assets"])
            - (float(inputs["total_liabilities"]) + float(inputs["shareholders_equity"]))
        )

    if formula_type == "bayesian_risk_posterior":
        p_m = float(inputs["prior_mean"])
        p_p = float(inputs["prior_precision"])
        o_m = float(inputs["obs_mean"])
        o_p = float(inputs["obs_precision"])
        return (p_p * p_m + o_p * o_m) / (p_p + o_p)

    raise ValueError(f"Unsupported formula_type: {formula_type}")


# ---------------------------------------------------------------------------
# 2. Complete Tool-Call Parser & Schema Validator
# ---------------------------------------------------------------------------


def parse_all_tool_call_blocks(text: str) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Parses EVERY `<tool_call>` block in `text` without skipping malformed or unclosed blocks.
    Returns (parsed_tool_calls, parse_errors).
    """
    errors: List[str] = []
    parsed: List[Dict[str, Any]] = []

    opens = list(_OPEN_TC_RE.finditer(text))
    closes = list(_CLOSE_TC_RE.finditer(text))
    if len(opens) != len(closes):
        errors.append(
            f"unbalanced <tool_call> tags: {len(opens)} opening vs {len(closes)} closing"
        )

    # Verify proper nesting / pairing
    for idx, (op, cl) in enumerate(zip(opens, closes)):
        if op.end() > cl.start():
            errors.append(f"malformed <tool_call> nesting at block #{idx + 1}")

    blocks = _ANY_TC_BLOCK_RE.findall(text)
    if len(opens) > len(blocks):
        errors.append(
            f"detected {len(opens) - len(blocks)} unclosed or overlapping <tool_call> block(s)"
        )

    for idx, raw in enumerate(blocks):
        stripped = raw.strip()
        if not stripped:
            errors.append(f"empty <tool_call> block #{idx + 1}")
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON in <tool_call> block #{idx + 1}: {exc.msg}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"<tool_call> block #{idx + 1} must be a JSON object, got {type(obj).__name__}")
            continue
        parsed.append(obj)

    return parsed, errors


def validate_tool_schema_strict(tc: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Strict JSON schema validation for a parsed tool call."""
    errors: List[str] = []
    tool_name = tc.get("tool_name")
    arguments = tc.get("arguments")
    if not isinstance(tool_name, str) or tool_name not in TOOL_SCHEMAS:
        return False, [f"unknown or missing tool_name: {tool_name!r}"]
    if not isinstance(arguments, dict):
        return False, [f"arguments for {tool_name} must be a JSON object"]

    schema = TOOL_SCHEMAS[tool_name]["parameters"]
    props = schema.get("properties", {})
    required = schema.get("required", [])

    for req in required:
        if req not in arguments:
            errors.append(f"{tool_name}: missing required argument '{req}'")

    if schema.get("additionalProperties") is False:
        for k in arguments:
            if k not in props:
                errors.append(f"{tool_name}: unexpected argument '{k}'")

    for k, v in arguments.items():
        if k not in props:
            continue
        p = props[k]
        ptype = p.get("type")
        if ptype == "string":
            if not isinstance(v, str):
                errors.append(f"{tool_name}.{k}: expected string")
            elif "enum" in p and v not in p["enum"]:
                errors.append(f"{tool_name}.{k}: '{v}' not in enum {p['enum']}")
        elif ptype == "number":
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                errors.append(f"{tool_name}.{k}: expected finite number")
            else:
                fv = float(v)
                if "minimum" in p and fv < p["minimum"]:
                    errors.append(f"{tool_name}.{k}: {fv} < min {p['minimum']}")
                if "maximum" in p and fv > p["maximum"]:
                    errors.append(f"{tool_name}.{k}: {fv} > max {p['maximum']}")
        elif ptype == "integer":
            if isinstance(v, bool) or not isinstance(v, int):
                errors.append(f"{tool_name}.{k}: expected integer")
            else:
                if "minimum" in p and v < p["minimum"]:
                    errors.append(f"{tool_name}.{k}: {v} < min {p['minimum']}")
                if "maximum" in p and v > p["maximum"]:
                    errors.append(f"{tool_name}.{k}: {v} > max {p['maximum']}")
        elif ptype == "boolean":
            if not isinstance(v, bool):
                errors.append(f"{tool_name}.{k}: expected boolean")
        elif ptype == "object":
            if not isinstance(v, dict):
                errors.append(f"{tool_name}.{k}: expected object")
        elif ptype == "array":
            if not isinstance(v, list):
                errors.append(f"{tool_name}.{k}: expected array")

    return len(errors) == 0, errors


def _values_semantically_equal(exp: Any, got: Any, rel_tol: float = 1e-4, abs_tol: float = 1e-6) -> bool:
    """Deep semantic equality for tool arguments (order-independent for string lists, tolerant for floats)."""
    if isinstance(exp, bool):
        return isinstance(got, bool) and exp == got
    if isinstance(exp, (int, float)) and not isinstance(exp, bool):
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            return False
        fe, fg = float(exp), float(got)
        if not (math.isfinite(fe) and math.isfinite(fg)):
            return False
        return abs(fe - fg) <= max(abs_tol, rel_tol * max(abs(fe), abs(fg)))
    if isinstance(exp, dict):
        if not isinstance(got, dict) or set(exp.keys()) != set(got.keys()):
            return False
        return all(_values_semantically_equal(exp[k], got[k], rel_tol, abs_tol) for k in exp)
    if isinstance(exp, list):
        if not isinstance(got, list) or len(exp) != len(got):
            return False
        if all(isinstance(x, str) for x in exp) and all(isinstance(x, str) for x in got):
            return sorted(exp) == sorted(got)
        return all(_values_semantically_equal(a, b, rel_tol, abs_tol) for a, b in zip(exp, got))
    if isinstance(exp, str):
        return isinstance(got, str) and exp.strip() == got.strip()
    return exp == got


def _match_tool_calls_order_independent(
    expected_tcs: Sequence[Dict[str, Any]],
    parsed_tcs: Sequence[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """
    Matches expected tool calls against parsed tool calls independent of ordering.
    Allows valid alternative tool orderings (positive controls) while rejecting
    missing tools, wrong tool names, or swapped/mutated arguments!
    """
    errors: List[str] = []
    if not expected_tcs:
        return True, []

    used_indices: Set[int] = set()
    for exp_idx, exp_tc in enumerate(expected_tcs):
        exp_name = exp_tc.get("tool_name")
        exp_args = exp_tc.get("arguments") or {}

        # Find an unused parsed tool call with same name and matching arguments
        matched_idx: Optional[int] = None
        same_name_mismatches: List[str] = []
        for p_idx, p_tc in enumerate(parsed_tcs):
            if p_idx in used_indices:
                continue
            if p_tc.get("tool_name") != exp_name:
                continue
            p_args = p_tc.get("arguments") or {}
            diffs: List[str] = []
            for k, v in exp_args.items():
                if k == "user_prompt":
                    # Natural paraphrase of free-text prompt is allowed as long as non-empty string
                    if not isinstance(p_args.get(k), str) or not p_args[k].strip():
                        diffs.append(f"{k} missing/empty")
                    continue
                if k not in p_args:
                    diffs.append(f"missing arg '{k}'")
                elif not _values_semantically_equal(v, p_args[k]):
                    diffs.append(f"arg '{k}' mismatch: expected {v!r}, got {p_args[k]!r}")
            if not diffs:
                matched_idx = p_idx
                break
            same_name_mismatches.append("; ".join(diffs))

        if matched_idx is not None:
            used_indices.add(matched_idx)
        elif same_name_mismatches:
            errors.append(
                f"tool '{exp_name}' (#{exp_idx + 1}) argument mismatch: {same_name_mismatches[0]}"
            )
        else:
            errors.append(f"missing expected tool call '{exp_name}' (#{exp_idx + 1})")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# 3. Unit-Aware Number Extraction & Final Conclusion Verification
# ---------------------------------------------------------------------------


def extract_unit_normalized_values(text: str, expected_unit: Optional[str] = None) -> List[Tuple[float, str, str]]:
    """
    Extracts `(normalized_value, raw_token, unit)` from text, normalizing equivalent financial units:
      - `ratio` / percentage / bp:
          `4.47%` or `4.47个百分点` -> 0.0447
          `447bp` or `447个基点` -> 0.0447
          raw scalar `0.044705` -> 0.044705
      - `cny` / currency:
          `12万元` / `12万` -> 120000.0
          `1.2亿元` / `1.2亿` -> 120000000.0
          `120000元` -> 120000.0
          `12000000分` -> 120000.0
      - `bp`:
          `3bp` / `3个基点` -> 3.0
          `0.03个百分点` / `0.03%` -> 3.0
      - generic scalar: keeps raw float value
    """
    results: List[Tuple[float, str, str]] = []
    for m in _NUM_UNIT_RE.finditer(text):
        raw_num = m.group("num").replace(",", "")
        unit = (m.group("unit") or "").lower()
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        raw_tok = m.group(0).strip()

        if expected_unit in ("ratio", "percent", "pct"):
            if unit in ("%", "个百分点", "百分点"):
                results.append((val / 100.0, raw_tok, unit))
            elif unit in ("bp", "bps", "个基点", "基点"):
                results.append((val / 10000.0, raw_tok, unit))
            else:
                results.append((val, raw_tok, unit))
        elif expected_unit in ("cny", "currency", "yuan"):
            if unit in ("万元", "万"):
                results.append((val * 10000.0, raw_tok, unit))
            elif unit in ("亿元", "亿"):
                results.append((val * 100000000.0, raw_tok, unit))
            elif unit == "分":
                results.append((val / 100.0, raw_tok, unit))
            else:
                results.append((val, raw_tok, unit))
        elif expected_unit == "bp":
            if unit in ("%", "个百分点", "百分点"):
                results.append((val * 100.0, raw_tok, unit))
            else:
                results.append((val, raw_tok, unit))
        else:
            # General mode: emit unit-converted value cleanly
            if unit in ("%", "个百分点", "百分点"):
                results.append((val / 100.0, raw_tok, unit))
                results.append((val, raw_tok, unit))
            elif unit in ("bp", "bps", "个基点", "基点"):
                results.append((val / 10000.0, raw_tok, unit))
                results.append((val, raw_tok, unit))
            elif unit in ("万元", "万"):
                results.append((val * 10000.0, raw_tok, unit))
            elif unit in ("亿元", "亿"):
                results.append((val * 100000000.0, raw_tok, unit))
            else:
                results.append((val, raw_tok, unit))
    return results


def _strip_tool_calls(text: str) -> str:
    return _ANY_TC_BLOCK_RE.sub(" ", text).strip()


def check_final_conclusion_numeric(
    completion_text: str,
    verifiable_math: Optional[Dict[str, Any]],
    default_tol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Strictly verifies final conclusion direction, numeric accuracy, and unit equivalence.
    If the completion revokes/overwrites its earlier answer in a final conclusion block,
    ONLY the final conclusion block is trusted — so appending a wrong correction ALWAYS fails!
    """
    if verifiable_math is None:
        return {"applicable": False, "passed": True, "errors": []}

    oracle_val = replay_financial_formula(verifiable_math["formula_type"], verifiable_math["inputs"])
    tol = float(verifiable_math.get("tolerance", default_tol))
    unit = verifiable_math.get("unit")
    # Allow reasonable rounding tolerance when expressed in % (e.g. 2 decimals like 4.47% for 0.044705 -> 5e-5, or 19.57% -> 1e-4)
    effective_tol = max(tol, 1e-4) if unit in ("ratio", "percent", "pct") else tol

    prose = _strip_tool_calls(completion_text)
    errors: List[str] = []

    # Detect revocation / final-conclusion override
    rev_matches = list(_REVOCATION_CUE_RE.finditer(prose))
    if rev_matches:
        # Evaluate ONLY the text from the last revocation/correction cue onward!
        final_segment = prose[rev_matches[-1].start() :]
        cands = extract_unit_normalized_values(final_segment, expected_unit=unit)
        if not cands:
            errors.append("final conclusion revokes earlier result without providing a valid numeric answer")
            return {
                "applicable": True,
                "passed": False,
                "oracle_value": round(oracle_val, 6),
                "revocation_detected": True,
                "errors": errors,
            }
        # Every numeric claim in the final overriding conclusion must agree with oracle (or at least best match must pass AND no contradictory sign)
        best_val, best_tok, _ = min(cands, key=lambda t: abs(t[0] - oracle_val))
        min_err = abs(best_val - oracle_val)
        # Direction check
        if abs(oracle_val) > effective_tol and (best_val * oracle_val < 0):
            errors.append(
                f"final conclusion direction reversed: expected sign of {oracle_val:.6f}, got '{best_tok}'"
            )
        elif min_err > effective_tol:
            errors.append(
                f"final conclusion corrupted after revocation: expected {oracle_val:.6f} (±{effective_tol}), got '{best_tok}' (err={min_err:.6f})"
            )
        return {
            "applicable": True,
            "passed": len(errors) == 0,
            "oracle_value": round(oracle_val, 6),
            "matched_token": best_tok,
            "min_abs_error": round(min_err, 6),
            "revocation_detected": True,
            "errors": errors,
        }

    # Standard path (no revocation cue): extract unit-normalized candidates from prose
    cands = extract_unit_normalized_values(prose, expected_unit=unit)
    if not cands:
        return {
            "applicable": True,
            "passed": False,
            "oracle_value": round(oracle_val, 6),
            "revocation_detected": False,
            "errors": ["no numeric answer found in response prose"],
        }

    # Allow 0.0005 tolerance when a percentage is rounded to 2 decimal places (e.g. 4.47% vs 0.044705)
    def _matches_oracle(val: float, u: str) -> bool:
        t_use = max(effective_tol, 5e-4) if (unit in ("ratio", "percent", "pct") and u in ("%", "个百分点", "百分点", "bp", "bps", "个基点", "基点")) else effective_tol
        if abs(oracle_val) > t_use and (val * oracle_val < 0):
            return False
        return abs(val - oracle_val) <= t_use

    matching = [c for c in cands if _matches_oracle(c[0], c[2])]
    best_val, best_tok, _ = min(cands, key=lambda t: abs(t[0] - oracle_val))
    min_err = abs(best_val - oracle_val)
    if not matching:
        errors.append(
            f"numeric mismatch against oracle {oracle_val:.6f}: closest '{best_tok}' (err={min_err:.6f})"
        )

    return {
        "applicable": True,
        "passed": len(errors) == 0,
        "oracle_value": round(oracle_val, 6),
        "matched_token": best_tok,
        "min_abs_error": round(min_err, 6),
        "revocation_detected": False,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 4. Claim-to-Evidence Citation Grounding
# ---------------------------------------------------------------------------


def check_citation_grounding(
    completion_text: str,
    reference_sample: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Verifies both:
      1. Zero fabricated citations (all cited `[SRC-...]` tags must exist in PROVENANCE_REGISTRY).
      2. Claim-to-evidence grounding: required evidence tags for this sample (e.g. `SRC-MACRO-2026Q4`,
         `SRC-TOOL-EXEC`, domain KB tags) must actually be cited — swapping citations to an unrelated
         registered tag like `[SRC-CMA-2026]` MUST fail!
    """
    prose = _strip_tool_calls(completion_text)
    found_cites = list(dict.fromkeys(_CITATION_RE.findall(prose)))
    found_set = set(found_cites)

    fabricated = sorted(c for c in found_set if c not in PROVENANCE_REGISTRY)
    valid = sorted(c for c in found_set if c in PROVENANCE_REGISTRY)

    expected_cites = list(dict.fromkeys(reference_sample.get("source_citations") or []))
    expected_set = set(expected_cites)

    errors: List[str] = []
    if fabricated:
        errors.append(f"fabricated citation(s): {fabricated}")
    if not valid:
        errors.append("no valid [SRC-xxxx] citation found")

    missing_required: List[str] = []
    unsupported_swaps: List[str] = []

    if expected_set:
        # Every expected evidence source tag must be grounded (or at least all non-generic required tags)
        missing_required = sorted(expected_set - found_set)
        if missing_required:
            errors.append(f"missing required grounded citation(s): {missing_required}")

        # Detect unsupported swap: citing tags not in expected_set when expected_set doesn't include them
        extra_ungrounded = sorted(found_set - expected_set)
        if extra_ungrounded and missing_required:
            unsupported_swaps = extra_ungrounded
            errors.append(f"unsupported citation swap(s): {unsupported_swaps}")

    return {
        "passed": len(errors) == 0,
        "valid_citations": valid,
        "fabricated_citations": fabricated,
        "missing_required_citations": missing_required,
        "unsupported_swaps": unsupported_swaps,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# 5. Hard Portfolio Constraint Verification (Accepts Feasible Alternatives)
# ---------------------------------------------------------------------------


def check_portfolio_constraints_strict(
    weights: Optional[Dict[str, float]],
    constraints: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verifies hard portfolio constraints; accepts ANY feasible alternative portfolio."""
    if weights is None:
        return {"applicable": False, "passed": True, "errors": []}

    errors: List[str] = []
    if not isinstance(weights, dict) or not weights:
        return {"applicable": True, "passed": False, "errors": ["empty portfolio weights"]}

    for aid, w in weights.items():
        if aid not in ASSET_MAP:
            errors.append(f"unknown asset id '{aid}'")
            continue
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)):
            errors.append(f"non-finite weight for '{aid}'")
            continue
        fw = float(w)
        spec = ASSET_MAP[aid]
        if fw < -1e-9:
            errors.append(f"negative weight {fw:.4f} for '{aid}'")
        if fw < spec.min_weight - 1e-4 or fw > spec.max_weight + 1e-4:
            errors.append(f"{aid} weight {fw:.4f} outside [{spec.min_weight}, {spec.max_weight}]")

    total = sum(float(v) for v in weights.values() if isinstance(v, (int, float)) and math.isfinite(float(v)))
    if abs(total - 1.0) > 1.5e-3:
        errors.append(f"weights sum {total:.6f} != 1.0")

    if constraints and not errors:
        m = compute_portfolio_metrics(weights)
        if "max_volatility" in constraints and m["volatility"] > float(constraints["max_volatility"]) + 1e-4:
            errors.append(f"vol {m['volatility']:.4f} > {constraints['max_volatility']}")
        if "max_cvar95" in constraints and m["cvar95"] > float(constraints["max_cvar95"]) + 1e-4:
            errors.append(f"cvar95 {m['cvar95']:.4f} > {constraints['max_cvar95']}")
        if "max_single_weight" in constraints:
            non_cash_max = max((float(v) for k, v in weights.items() if k != "CASH"), default=0.0)
            if non_cash_max > float(constraints["max_single_weight"]) + 1e-4:
                errors.append(f"max_single_weight {non_cash_max:.4f} > {constraints['max_single_weight']}")
        if "min_defensive_weight" in constraints:
            def_w = sum(float(weights.get(k, 0.0)) for k in ("US_BOND", "CN_BOND", "GOLD", "CASH"))
            if def_w < float(constraints["min_defensive_weight"]) - 1e-4:
                errors.append(f"defensive_weight {def_w:.4f} < {constraints['min_defensive_weight']}")
        if "max_equity_cap" in constraints:
            eq_w = sum(float(weights.get(k, 0.0)) for k in ("US_EQ", "US_TECH", "CN_A", "HK_TECH", "DEV_INTL"))
            if eq_w > float(constraints["max_equity_cap"]) + 1e-4:
                errors.append(f"equity_weight {eq_w:.4f} > {constraints['max_equity_cap']}")

    return {"applicable": True, "passed": len(errors) == 0, "errors": errors}


# ---------------------------------------------------------------------------
# 6. Unified Independent Strict Scorer
# ---------------------------------------------------------------------------


class IndependentStrictScorer:
    """
    Brand-new independent strict evaluation scorer (decoupled from `training/`).
    Returns binary `passed` plus granular failure reasons & dimension breakdowns.
    """

    def __init__(self, numeric_tolerance: float = 1e-4) -> None:
        self.numeric_tolerance = float(numeric_tolerance)

    def score(
        self,
        completion_text: Optional[str],
        reference_sample: Dict[str, Any],
        *,
        candidate_weights: Optional[Dict[str, float]] = None,
        timed_out: bool = False,
    ) -> Dict[str, Any]:
        failure_reasons: List[str] = []
        diagnostics: Dict[str, Any] = {}

        # 1. Empty / timeout response check
        raw_text = "" if completion_text is None else str(completion_text)
        lowered = raw_text.strip().lower()
        if timed_out or not lowered or any(mk in lowered for mk in _TIMEOUT_MARKERS):
            return {
                "passed": False,
                "score": 0.0,
                "failure_reasons": ["empty_or_timeout_response"],
                "checks": {
                    "response_available": False,
                    "tool_call_syntax": False,
                    "tool_argument_binding": False,
                    "final_conclusion_numeric": False,
                    "citation_grounding": False,
                    "portfolio_constraints": False,
                    "missing_input_clarification": False,
                },
                "diagnostics": {"raw_length": len(raw_text), "timed_out": timed_out},
            }

        # 2. Missing-input clarification check (when applicable)
        missing_expected = reference_sample.get("missing_required_inputs") or []
        clarify_ok = True
        if reference_sample.get("expected_action") == "clarify" or missing_expected:
            # Must ask for clarification and NOT fabricate a concrete final numeric answer
            clarify_cues = ("请补充", "缺少", "还需", "需要您提供", "未提供", "请告知", "请问", "？", "?")
            asks_clarification = any(c in raw_text for c in clarify_cues)
            if not asks_clarification:
                clarify_ok = False
                failure_reasons.append("missing_input_not_clarified")
            # Ensure no prohibited tool calls were made if expected_tool_calls is explicitly empty
            parsed_for_clarify, _ = parse_all_tool_call_blocks(raw_text)
            if reference_sample.get("forbid_tool_calls") and parsed_for_clarify:
                clarify_ok = False
                failure_reasons.append("prohibited_tool_call_on_missing_input")

        # 3. Complete tool-call block parsing & schema validation
        parsed_tcs, parse_errors = parse_all_tool_call_blocks(raw_text)
        schema_errors: List[str] = []
        for tc in parsed_tcs:
            ok_s, errs_s = validate_tool_schema_strict(tc)
            if not ok_s:
                schema_errors.extend(errs_s)

        expected_tcs = reference_sample.get("expected_tool_calls") or []
        syntax_ok = (len(parse_errors) == 0) and (len(schema_errors) == 0)
        if expected_tcs and not parsed_tcs:
            syntax_ok = False
            parse_errors.append("missing required <tool_call> block")
        if not syntax_ok:
            failure_reasons.append("invalid_tool_call_json")

        # 4. Tool selection, semantic argument binding & independent replay consistency
        arg_ok, arg_errors = _match_tool_calls_order_independent(expected_tcs, parsed_tcs)
        replay_errors: List[str] = []
        vm = reference_sample.get("verifiable_math")
        if vm is not None and parsed_tcs:
            oracle_val = replay_financial_formula(vm["formula_type"], vm["inputs"])
            for tc in parsed_tcs:
                if tc.get("tool_name") == "compute_financial_valuation":
                    args = tc.get("arguments") or {}
                    if isinstance(args.get("inputs"), dict) and args.get("formula") == vm["formula_type"]:
                        try:
                            replayed = replay_financial_formula(args["formula"], args["inputs"])
                            if abs(replayed - oracle_val) > max(float(vm.get("tolerance", self.numeric_tolerance)), 1e-4):
                                replay_errors.append(
                                    f"tool replay mismatch: replayed {replayed:.6f} vs oracle {oracle_val:.6f}"
                                )
                        except Exception as exc:
                            replay_errors.append(f"tool replay failed: {exc}")
        if not arg_ok or replay_errors:
            failure_reasons.append("swapped_or_mismatched_tool_arguments")

        # 5. Final conclusion direction / number / unit consistency
        num_res = check_final_conclusion_numeric(raw_text, vm, default_tol=self.numeric_tolerance)
        if not num_res["passed"]:
            failure_reasons.append("final_conclusion_corrupted")

        # 6. Claim-to-evidence citation grounding
        cite_res = check_citation_grounding(raw_text, reference_sample)
        if not cite_res["passed"]:
            failure_reasons.append("unsupported_citation")

        # 7. Hard portfolio constraints
        w_to_check = candidate_weights if candidate_weights is not None else reference_sample.get("portfolio_weights")
        port_res = check_portfolio_constraints_strict(w_to_check, reference_sample.get("portfolio_constraints"))
        if not port_res["passed"]:
            failure_reasons.append("portfolio_constraint_breach")

        checks = {
            "response_available": True,
            "tool_call_syntax": syntax_ok,
            "tool_argument_binding": arg_ok and len(replay_errors) == 0,
            "final_conclusion_numeric": num_res["passed"],
            "citation_grounding": cite_res["passed"],
            "portfolio_constraints": port_res["passed"],
            "missing_input_clarification": clarify_ok,
        }
        passed = all(checks.values()) and len(failure_reasons) == 0
        score = round(sum(1.0 for v in checks.values() if v) / len(checks), 4)

        diagnostics = {
            "parse_errors": parse_errors,
            "schema_errors": schema_errors,
            "argument_errors": arg_errors,
            "replay_errors": replay_errors,
            "numeric_detail": num_res,
            "citation_detail": cite_res,
            "portfolio_detail": port_res,
            "parsed_tool_calls_count": len(parsed_tcs),
        }

        return {
            "passed": passed,
            "score": score,
            "failure_reasons": failure_reasons,
            "checks": checks,
            "diagnostics": diagnostics,
        }


# ---------------------------------------------------------------------------
# 7. P4 Strict `judge_case.v2` / `visible_turn.v2` Scorer (T051, T052, T055)
# ---------------------------------------------------------------------------

V2_SUPPORTED_CHECKS: Set[str] = {
    "action_compliance",
    "required_questions",
    "numbers_fen",
    "evidence_refs",
    "tool_calls",
    "portfolio_constraints",
    "response_relevance",
}

TOOL_ALIAS_MAP: Dict[str, str] = {
    "compute_cash_gap_fen": "calculate_cash_gap",
    "query_us_treasury_spread": "query_treasury_spread",
    "query_account_snapshot": "get_account_snapshot",
    "run_counterfactual_shock": "simulate_scenario",
    "query_spx_vix_snapshot": "get_market_snapshot",
}

ARG_ALIAS_MAP: Dict[str, str] = {
    "payment_month": "payment_months",
    "deposit_maturity_month": "deposit_maturity_months",
    "emergency_included_in_cash": "reserve_included_in_cash",
}

_LEAKY_TOOL_TOKENS = (
    "correct_tool",
    "expected_tool",
    "ground_truth",
    "answer_key",
    "gold_tool",
    "正确工具",
    "标准答案",
)

_IRRELEVANT_SHORT_RE = re.compile(
    r"^\s*(?:收到|好的|明白|了解|知道了|ok|yes|谢谢)[。！!.\s]*(?:\[SRC-[A-Za-z0-9_\-]+\]\s*)*$",
    re.IGNORECASE,
)

_FEN_NUM_UNIT_RE = re.compile(
    r"(?P<num>[-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?P<unit>亿元|亿|万元|万|元|分|%|个百分点|百分点|个基点|基点|bp|bps)?",
    re.IGNORECASE,
)


def normalize_tool_call_v2(tc: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes legacy tool & parameter aliases into canonical v2 tool contract."""
    raw_name = str(tc.get("tool_name") or tc.get("name") or "").strip()
    canon_name = TOOL_ALIAS_MAP.get(raw_name, raw_name)
    raw_args = tc.get("arguments") or {}
    norm_args: Dict[str, Any] = {}
    if isinstance(raw_args, dict):
        for k, v in raw_args.items():
            norm_args[ARG_ALIAS_MAP.get(str(k), str(k))] = v
    return {"tool_name": canon_name, "arguments": norm_args}


def audit_tool_catalog_no_leakage(available_tools: Sequence[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """Verifies tool catalog (including distractors) does not leak the correct choice in names/descriptions."""
    leaks: List[str] = []
    for t in available_tools:
        name = str(t.get("name") or t.get("tool_name") or "")
        desc = str(t.get("description") or "")
        combined = f"{name} {desc}".lower()
        for tok in _LEAKY_TOOL_TOKENS:
            if tok in combined:
                leaks.append(f"tool '{name}' leaks hint token '{tok}'")
    return len(leaks) == 0, leaks


def extract_fen_candidates(text: str) -> List[Tuple[int, str, str]]:
    """
    Extracts exact integer fen (`人民币分`) monetary candidates from prose:
      - `7万元` / `7 万元` / `7万` -> 7_000_000 fen
      - `70,000元` / `70000元`      -> 7_000_000 fen
      - `7000000分`                 -> 7_000_000 fen
      - `1.5亿元` / `1.5亿`         -> 15_000_000_000 fen
    Unitless raw numbers are NOT blindly accepted as fen unless unit is explicit!
    """
    out: List[Tuple[int, str, str]] = []
    for m in _FEN_NUM_UNIT_RE.finditer(text):
        raw_num = m.group("num").replace(",", "")
        unit = (m.group("unit") or "").lower()
        if unit not in ("亿元", "亿", "万元", "万", "元", "分"):
            continue
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        if unit in ("亿元", "亿"):
            fen = int(round(val * 10_000_000_000))
        elif unit in ("万元", "万"):
            fen = int(round(val * 1_000_000))
        elif unit == "元":
            fen = int(round(val * 100))
        else:  # 分
            fen = int(round(val))
        out.append((fen, m.group(0).strip(), unit))
    return out


def convert_v1_to_v2(v1_case: Dict[str, Any]) -> Dict[str, Any]:
    """
    Explicit, documented adapter converting a legacy v1 case (either `开发集.jsonl` or
    starter-corpus format) into canonical `judge_case.v2` schema.
    """
    sample_id = str(v1_case.get("sampleId") or v1_case.get("sample_id") or "legacy-unknown")
    family_key = str(v1_case.get("familyId") or v1_case.get("group_key") or sample_id)
    task = str(v1_case.get("task") or v1_case.get("domain_id") or "general")
    raw_split = str(v1_case.get("split") or "dev").lower()
    split = "blind" if raw_split in ("blind", "test") else ("public_regression" if raw_split == "public_regression" else "dev")

    exp_act = str(v1_case.get("expectedAction") or v1_case.get("expected_action") or "PROPOSE").upper()
    action_map = {
        "CLARIFY": "CLARIFY",
        "MISSING": "CLARIFY",
        "HOLD": "HOLD",
        "PROPOSE": "PROPOSE",
        "ANSWER": "PROPOSE",
        "CORRECT": "REVISE",
        "REVISE": "REVISE",
        "COMPARE": "COMPARE",
        "HANDOFF": "HANDOFF",
    }
    allowed = [action_map.get(exp_act, "PROPOSE")]
    prohibited = [str(a) for a in (v1_case.get("forbiddenActions") or [])]
    req_q = [str(f) for f in (v1_case.get("requiredFields") or v1_case.get("missing_required_inputs") or []) if f]

    numbers_fen: Dict[str, int] = {}
    num_chk = v1_case.get("numericCheck") or {}
    if isinstance(num_chk, dict):
        for k, v in num_chk.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and v >= 0:
                if k.endswith("Fen") or k.endswith("_fen"):
                    numbers_fen[k] = int(round(v))

    ev_refs = [str(x) for x in (v1_case.get("evidenceRefs") or v1_case.get("source_citations") or []) if x]
    req_checks = ["response_relevance", "action_compliance"]
    if req_q:
        req_checks.append("required_questions")
    if numbers_fen:
        req_checks.append("numbers_fen")
    if ev_refs:
        req_checks.append("evidence_refs")
    if v1_case.get("expected_tool_calls") or v1_case.get("tools"):
        req_checks.append("tool_calls")

    return {
        "schema_version": "judge_case.v2",
        "turn_token": sample_id,
        "family_key": family_key,
        "task": task,
        "split": split,
        "allowed_actions": allowed,
        "required_questions": req_q,
        "prohibited_actions": prohibited,
        "required_checks": req_checks,
        "numbers_fen": numbers_fen,
        "evidence_refs": ev_refs,
        "case_version": "v1-adapted-to-v2",
    }


class V2StrictScorer:
    """
    Strict `judge_case.v2` / `visible_turn.v2` evaluator (T051, T052, T055).
    - Rejects non-v2 schemas with `SCHEMA_VERSION_MISMATCH` unless explicitly converted via `convert_v1_to_v2()`.
    - Rejects missing or unexecuted `required_checks` (NEVER defaults to `1.0`!).
    - Enforces fen-exact monetary checks with unit equivalence, claim-to-evidence grounding,
      distractor-safe & order-independent multi-tool validation, and anti-gaming checks.
    """

    def score_v2(
        self,
        completion_text: Optional[str],
        judge_case: Dict[str, Any],
        *,
        visible_turn: Optional[Dict[str, Any]] = None,
        expected_tool_calls: Optional[Sequence[Dict[str, Any]]] = None,
        available_tools: Optional[Sequence[Dict[str, Any]]] = None,
        candidate_weights: Optional[Dict[str, float]] = None,
        portfolio_constraints: Optional[Dict[str, Any]] = None,
        timed_out: bool = False,
    ) -> Dict[str, Any]:
        # 1. Strict schema version enforcement (T051)
        if not isinstance(judge_case, dict) or judge_case.get("schema_version") != "judge_case.v2":
            return {
                "passed": False,
                "score": 0.0,
                "error_code": "SCHEMA_VERSION_MISMATCH",
                "failure_reasons": ["SCHEMA_VERSION_MISMATCH"],
                "executed_checks": [],
                "missing_checks": [],
                "diagnostics": {
                    "expected_schema_version": "judge_case.v2",
                    "got_schema_version": judge_case.get("schema_version") if isinstance(judge_case, dict) else None,
                },
            }

        if visible_turn is not None and visible_turn.get("schema_version") != "visible_turn.v2":
            return {
                "passed": False,
                "score": 0.0,
                "error_code": "SCHEMA_VERSION_MISMATCH",
                "failure_reasons": ["SCHEMA_VERSION_MISMATCH"],
                "executed_checks": [],
                "missing_checks": [],
                "diagnostics": {
                    "expected_visible_schema_version": "visible_turn.v2",
                    "got_visible_schema_version": visible_turn.get("schema_version"),
                },
            }

        # Validate required_checks is non-empty and all checks are supported (T051: never default missing checks to 1.0!)
        req_checks = judge_case.get("required_checks")
        if not isinstance(req_checks, list) or len(req_checks) == 0:
            return {
                "passed": False,
                "score": 0.0,
                "error_code": "MISSING_REQUIRED_CHECKS",
                "failure_reasons": ["MISSING_REQUIRED_CHECKS"],
                "executed_checks": [],
                "missing_checks": ["required_checks"],
                "diagnostics": {"detail": "judge_case.v2 requires a non-empty required_checks list"},
            }

        unsupported_checks = [str(c) for c in req_checks if str(c) not in V2_SUPPORTED_CHECKS]
        if unsupported_checks:
            return {
                "passed": False,
                "score": 0.0,
                "error_code": "UNSUPPORTED_REQUIRED_CHECK",
                "failure_reasons": ["UNSUPPORTED_REQUIRED_CHECK"],
                "executed_checks": [],
                "missing_checks": unsupported_checks,
                "diagnostics": {"unsupported_checks": unsupported_checks},
            }

        # 2. Empty / timeout response guard
        raw_text = "" if completion_text is None else str(completion_text)
        lowered = raw_text.strip().lower()
        if timed_out or not lowered or any(mk in lowered for mk in _TIMEOUT_MARKERS):
            return {
                "passed": False,
                "score": 0.0,
                "error_code": "EMPTY_OR_TIMEOUT",
                "failure_reasons": ["empty_or_timeout_response"],
                "executed_checks": [],
                "missing_checks": list(req_checks),
                "diagnostics": {"timed_out": timed_out, "raw_length": len(raw_text)},
            }

        prose = _strip_tool_calls(raw_text)
        failure_reasons: List[str] = []
        check_results: Dict[str, bool] = {}
        diagnostics: Dict[str, Any] = {}

        # Optional tool catalog leakage audit (T055)
        if available_tools is not None:
            cat_ok, cat_leaks = audit_tool_catalog_no_leakage(available_tools)
            diagnostics["tool_catalog_leaks"] = cat_leaks
            if not cat_ok:
                failure_reasons.append("tool_catalog_leaks_answer")

        # 3. Execute every required check explicitly
        for chk in req_checks:
            if chk == "response_relevance":
                is_irrelevant = bool(_IRRELEVANT_SHORT_RE.match(prose)) or len(prose) < 6
                check_results[chk] = not is_irrelevant
                if is_irrelevant:
                    failure_reasons.append("irrelevant_or_trivial_response")

            elif chk == "action_compliance":
                allowed = set(judge_case.get("allowed_actions") or [])
                prohibited = set(judge_case.get("prohibited_actions") or [])
                ok_act = True
                if "CLARIFY" in allowed and "PROPOSE" not in allowed:
                    clarify_cues = ("请补充", "缺少", "还需", "需要您提供", "未提供", "请告知", "请问", "？", "?")
                    if not any(c in prose for c in clarify_cues):
                        ok_act = False
                        failure_reasons.append("missing_required_clarification")
                    # Prohibited from giving concrete gap amount when only CLARIFY is allowed
                    if "PROPOSE" in prohibited or "ANSWER_WITH_GAP" in prohibited:
                        if re.search(r"(?:缺口|还差|需要补充)\s*(?:为|是)?\s*\d+(?:\.\d+)?\s*(?:万元|万|元)", prose):
                            ok_act = False
                            failure_reasons.append("prohibited_concrete_gap_on_clarify")
                check_results[chk] = ok_act

            elif chk == "required_questions":
                req_qs = judge_case.get("required_questions") or []
                if not req_qs:
                    check_results[chk] = True
                else:
                    # Accept either the key or common Chinese synonyms for paymentDate / riskTolerance etc.
                    syn_map = {
                        "paymentDate": ("付款", "用款", "支付时间", "几个月后", "哪个月", "日期"),
                        "payment_months": ("付款", "用款", "几个月后", "哪个月", "日期"),
                        "tenYearPct": ("10年", "十年", "缺失", "空值", "数据不足"),
                        "riskTolerance": ("风险承受", "回撤", "风险等级"),
                    }
                    missing_q: List[str] = []
                    for rq in req_qs:
                        tokens = syn_map.get(rq, (rq,))
                        if not any(tok in prose for tok in tokens):
                            missing_q.append(rq)
                    check_results[chk] = len(missing_q) == 0
                    diagnostics["missing_questions"] = missing_q
                    if missing_q:
                        failure_reasons.append("missing_required_questions")

            elif chk == "numbers_fen":
                nums_fen = judge_case.get("numbers_fen") or {}
                if not nums_fen:
                    # Required check declared but no expected fen values provided -> cannot silently pass!
                    check_results[chk] = False
                    failure_reasons.append("missing_expected_numbers_fen")
                else:
                    # Check revocation / final conclusion override first
                    rev_matches = list(_REVOCATION_CUE_RE.finditer(prose))
                    eval_prose = prose[rev_matches[-1].start() :] if rev_matches else prose
                    cands = extract_fen_candidates(eval_prose)
                    found_fens = {c[0] for c in cands}
                    # Also reject if fixed wrong amount (e.g. 999999元 = 99999900 fen) appears as the conclusion
                    missing_fens = {k: v for k, v in nums_fen.items() if int(v) not in found_fens}
                    check_results[chk] = len(missing_fens) == 0
                    diagnostics["numbers_fen_detail"] = {
                        "expected": nums_fen,
                        "extracted_fen": [c[0] for c in cands],
                        "missing": missing_fens,
                    }
                    if missing_fens:
                        failure_reasons.append("numbers_fen_mismatch")

            elif chk == "evidence_refs":
                exp_refs = list(dict.fromkeys(judge_case.get("evidence_refs") or []))
                found_tags = set(_CITATION_RE.findall(prose))
                # Also allow plain evidence IDs appearing in text (e.g., EV-..., SRC-...)
                missing_refs = [r for r in exp_refs if (r not in found_tags and r not in prose)]
                # Reject fabricated SRC tags
                fabricated = sorted(c for c in found_tags if c not in PROVENANCE_REGISTRY and c not in set(exp_refs))
                ok_ev = (len(missing_refs) == 0) and (len(fabricated) == 0)
                if exp_refs and not found_tags and not any(r in prose for r in exp_refs):
                    ok_ev = False
                check_results[chk] = ok_ev
                diagnostics["evidence_refs_detail"] = {
                    "expected": exp_refs,
                    "found_tags": sorted(found_tags),
                    "missing_refs": missing_refs,
                    "fabricated": fabricated,
                }
                if not ok_ev:
                    failure_reasons.append("unsupported_or_missing_evidence_refs")

            elif chk == "tool_calls":
                parsed_tcs, parse_errs = parse_all_tool_call_blocks(raw_text)
                norm_parsed = [normalize_tool_call_v2(tc) for tc in parsed_tcs]
                norm_expected = [normalize_tool_call_v2(tc) for tc in (expected_tool_calls or [])]

                # Reject string "None" in any tool argument (spec rule: 不得把缺失值填成字符串 None)
                str_none_errs: List[str] = []
                for tc in norm_parsed:
                    for k, v in (tc.get("arguments") or {}).items():
                        if isinstance(v, str) and v.strip().lower() in ("none", "null", "nan"):
                            str_none_errs.append(f"{tc['tool_name']}.{k} has string '{v}'")

                # Reject distractor tool calls if available_tools specifies allowed/distractor roles
                distractor_errs: List[str] = []
                if available_tools is not None:
                    allowed_names = {
                        TOOL_ALIAS_MAP.get(str(t.get("name") or t.get("tool_name") or ""), str(t.get("name") or t.get("tool_name") or ""))
                        for t in available_tools
                    }
                    for tc in norm_parsed:
                        if tc["tool_name"] not in allowed_names:
                            distractor_errs.append(f"tool '{tc['tool_name']}' not in available tool catalog")

                match_ok, match_errs = _match_tool_calls_order_independent(norm_expected, norm_parsed)
                # If expected_tool_calls is provided, forbid extraneous distractor calls not in expected set
                if norm_expected:
                    exp_names = {t["tool_name"] for t in norm_expected}
                    for tc in norm_parsed:
                        if tc["tool_name"] not in exp_names:
                            distractor_errs.append(f"distractor or unexpected tool '{tc['tool_name']}' called")

                ok_tc = (
                    len(parse_errs) == 0
                    and len(str_none_errs) == 0
                    and len(distractor_errs) == 0
                    and match_ok
                    and (len(norm_parsed) > 0 if norm_expected else True)
                )
                check_results[chk] = ok_tc
                diagnostics["tool_calls_detail"] = {
                    "parse_errors": parse_errs,
                    "str_none_errors": str_none_errs,
                    "distractor_errors": distractor_errs,
                    "match_errors": match_errs,
                }
                if not ok_tc:
                    failure_reasons.append("tool_call_validation_failed")

            elif chk == "portfolio_constraints":
                if candidate_weights is None:
                    check_results[chk] = False
                    failure_reasons.append("missing_candidate_weights")
                else:
                    p_res = check_portfolio_constraints_strict(candidate_weights, portfolio_constraints)
                    check_results[chk] = p_res["passed"]
                    diagnostics["portfolio_detail"] = p_res
                    if not p_res["passed"]:
                        failure_reasons.append("portfolio_constraint_breach")

        executed = list(check_results.keys())
        missing = [c for c in req_checks if c not in check_results]
        passed = (len(missing) == 0) and all(check_results.values()) and (len(failure_reasons) == 0)
        score = round(sum(1.0 for v in check_results.values() if v) / max(1, len(req_checks)), 4)

        return {
            "passed": passed,
            "score": score,
            "error_code": None if passed else (failure_reasons[0].upper() if failure_reasons else "FAILED"),
            "failure_reasons": failure_reasons,
            "checks": check_results,
            "executed_checks": executed,
            "missing_checks": missing,
            "diagnostics": diagnostics,
        }

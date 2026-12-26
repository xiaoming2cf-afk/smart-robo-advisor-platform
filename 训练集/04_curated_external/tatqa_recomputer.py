"""Independent arithmetic derivation verifier for TAT-QA (A04).

Safely parses and evaluates TAT-QA `derivation` arithmetic expressions using
Python's AST (no `eval()`) with explicit financial unit/scale handling:
    - Currency symbols ($, €, £, ¥) and thousand-separator commas
    - Inline scale words (thousand/thousands, million/millions, billion/billions)
    - Percentages (`%` -> `* 0.01`)
    - Brackets `[...]` normalized to `(...)`
    - Target answer `scale` ("", "thousand", "million", "billion", "percent")
    - Strict numerical matching within financial display rounding tolerances.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, asdict
import math
import operator
import re
from typing import Any, Callable, Dict, Optional, Tuple


SCALE_MULTIPLIERS: Dict[str, float] = {
    "": 1.0,
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "percent": 1e-2,
}

_INLINE_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*\*?\s*(?:1\s*)?(thousands?|millions?|billions?)\b",
    flags=re.IGNORECASE,
)

_UNIT_MAP = {
    "thousand": 1e3,
    "thousands": 1e3,
    "million": 1e6,
    "millions": 1e6,
    "billion": 1e9,
    "billions": 1e9,
}

_BIN_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}

_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


@dataclass
class TatQARecomputeResult:
    passed: bool
    recomputed_raw: Optional[float]
    recomputed_scaled: Optional[float]
    expected_answer: Optional[float]
    scale: str
    derivation_raw: str
    normalized_expr: str
    match_mode: str
    abs_diff: Optional[float]
    rel_diff: Optional[float]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _safe_eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_safe_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        if isinstance(node.op, ast.Div) and abs(right) == 0.0:
            raise ZeroDivisionError("Division by zero in TAT-QA derivation")
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError(f"Exponent out of safe bounds: {left}**{right}")
        val = _BIN_OPS[type(node.op)](left, right)
        if not math.isfinite(val):
            raise ValueError("Non-finite arithmetic result")
        return val
    raise ValueError(f"Unsupported AST node in derivation: {type(node).__name__}")


def normalize_tatqa_derivation(
    derivation: str,
    accounting_paren_negative: bool = False,
) -> Tuple[str, bool, bool]:
    """Normalize a TAT-QA arithmetic derivation into a pure Python math expression.

    Returns:
        (normalized_expr, has_inline_units, has_percent_sign)
    """
    s = str(derivation or "").strip()
    if not s:
        raise ValueError("Empty derivation")

    # Strip trailing equals / answer echo if annotator wrote "a + b = c"
    if "=" in s:
        s = s.split("=", 1)[0].strip()

    # Replace Unicode minus / multiply / divide symbols and brackets
    s = (
        s.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("×", "*")
        .replace("÷", "/")
        .replace("[", "(")
        .replace("]", ")")
        .replace("{", "(")
        .replace("}", ")")
    )

    # Remove currency markers and spaces inside currency prefixes
    s = re.sub(r"\b(?:US|USD|EUR|GBP|RMB|CNY|HKD|CAD|AUD)\s*[$€£¥]?", "", s, flags=re.IGNORECASE)
    s = re.sub(r"[$€£¥]", "", s)

    # Remove ALL thousand-separating commas inside numbers (including billions like 2,702,450,947)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:,\d{3})*(?!\d))", "", s)

    # Handle inline unit words (e.g., "63.2 million" -> "(63.2*1000000.0)")
    has_inline_units = bool(_INLINE_UNIT_RE.search(s))

    def _unit_repl(m: re.Match) -> str:
        num = m.group(1)
        mult = _UNIT_MAP[m.group(2).lower()]
        return f"({num}*{mult})"

    s = _INLINE_UNIT_RE.sub(_unit_repl, s)

    # Handle percentage literals (e.g. "2.9%" -> "(2.9*0.01)")
    has_percent_sign = "%" in s
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1*0.01)", s)

    # Optional accounting parenthetical negative convention: "(6919)" -> "(-6919)"
    if accounting_paren_negative:
        s = re.sub(r"\(\s*(\d+(?:\.\d+)?)\s*\)", r"(-\1)", s)

    # Handle implicit multiplication next to parens: "2(3+4)" -> "2*(3+4)", "(1+2)(3+4)" -> "(1+2)*(3+4)"
    s = re.sub(r"(\d)\s*\(", r"\1*(", s)
    s = re.sub(r"\)\s*(\d)", r")*\1", s)
    s = re.sub(r"\)\s*\(", r")*(", s)

    s = s.strip()
    if not s:
        raise ValueError("Empty expression after normalization")

    # Reject any remaining alphabetic characters (e.g. date arithmetic "31 January 2019 + 10 years")
    if re.search(r"[A-Za-z]", s):
        raise ValueError(f"Unsupported non-numeric tokens in derivation: {derivation!r}")

    return s, has_inline_units, has_percent_sign


def evaluate_tatqa_derivation(
    derivation: str,
    accounting_paren_negative: bool = False,
) -> Tuple[float, str, bool, bool]:
    """Safely evaluate a TAT-QA derivation string.

    Returns (raw_float_value, normalized_expr, has_inline_units, has_percent_sign).
    """
    norm_expr, has_inline_units, has_percent_sign = normalize_tatqa_derivation(
        derivation,
        accounting_paren_negative=accounting_paren_negative,
    )
    tree = ast.parse(norm_expr, mode="eval")
    val = _safe_eval_ast(tree)
    return val, norm_expr, has_inline_units, has_percent_sign


def _close_match(actual: float, expected: float, rel_tol: float, abs_tol: float) -> bool:
    diff = abs(actual - expected)
    if diff <= abs_tol:
        return True
    scale = max(abs(actual), abs(expected))
    return scale > 0 and (diff / scale) <= rel_tol


def _verify_tatqa_single_mode(
    deriv_str: str,
    exp_f: float,
    exp_str: str,
    scale_clean: str,
    rel_tol: float,
    abs_tol: float,
    accounting_paren_negative: bool,
) -> TatQARecomputeResult:
    try:
        raw_val, norm_expr, has_inline_units, has_percent_sign = evaluate_tatqa_derivation(
            deriv_str,
            accounting_paren_negative=accounting_paren_negative,
        )
    except Exception as exc:
        return TatQARecomputeResult(
            passed=False,
            recomputed_raw=None,
            recomputed_scaled=None,
            expected_answer=exp_f,
            scale=scale_clean,
            derivation_raw=deriv_str,
            normalized_expr="",
            match_mode="parse_or_eval_error",
            abs_diff=None,
            rel_diff=None,
            error=str(exc),
        )

    suffix = "_acct_paren_neg" if accounting_paren_negative else ""

    m_dec = re.search(r"\.(\d+)", exp_str)
    dec_places = len(m_dec.group(1)) if m_dec else 0
    rounding_tol = 0.55 * (10.0 ** (-dec_places)) if dec_places > 0 else 0.55
    eff_abs_tol = max(abs_tol, rounding_tol if dec_places <= 2 else abs_tol)
    if abs(exp_f) < 1.0 and dec_places >= 2:
        eff_abs_tol = min(eff_abs_tol, 0.015)

    # Case 1: Inline unit words present -> convert from base units to target scale
    if has_inline_units:
        scaled = raw_val / SCALE_MULTIPLIERS[scale_clean]
        diff = abs(scaled - exp_f)
        rel = diff / max(abs(scaled), abs(exp_f), 1e-12)
        if _close_match(scaled, exp_f, rel_tol=rel_tol, abs_tol=eff_abs_tol):
            return TatQARecomputeResult(
                passed=True,
                recomputed_raw=round(raw_val, 8),
                recomputed_scaled=round(scaled, 8),
                expected_answer=exp_f,
                scale=scale_clean,
                derivation_raw=deriv_str,
                normalized_expr=norm_expr,
                match_mode=f"verified_inline_units_to_{scale_clean or 'unit'}{suffix}",
                abs_diff=round(diff, 8),
                rel_diff=round(rel, 8),
            )
        return TatQARecomputeResult(
            passed=False,
            recomputed_raw=round(raw_val, 8),
            recomputed_scaled=round(scaled, 8),
            expected_answer=exp_f,
            scale=scale_clean,
            derivation_raw=deriv_str,
            normalized_expr=norm_expr,
            match_mode="inline_units_mismatch",
            abs_diff=round(diff, 8),
            rel_diff=round(rel, 8),
            error=f"Inline-unit scaled value {scaled} != expected {exp_f} (scale={scale_clean})",
        )

    # Case 2: scale == "percent"
    if scale_clean == "percent":
        if has_percent_sign:
            scaled = raw_val * 100.0
            diff = abs(scaled - exp_f)
            rel = diff / max(abs(scaled), abs(exp_f), 1e-12)
            if _close_match(scaled, exp_f, rel_tol=rel_tol, abs_tol=eff_abs_tol):
                return TatQARecomputeResult(
                    passed=True,
                    recomputed_raw=round(raw_val, 8),
                    recomputed_scaled=round(scaled, 8),
                    expected_answer=exp_f,
                    scale=scale_clean,
                    derivation_raw=deriv_str,
                    normalized_expr=norm_expr,
                    match_mode=f"verified_percent_operands{suffix}",
                    abs_diff=round(diff, 8),
                    rel_diff=round(rel, 8),
                )
            diff_d = abs(raw_val - exp_f)
            rel_d = diff_d / max(abs(raw_val), abs(exp_f), 1e-12)
            if "*100" in norm_expr.replace(" ", "") and _close_match(raw_val, exp_f, rel_tol=rel_tol, abs_tol=eff_abs_tol):
                return TatQARecomputeResult(
                    passed=True,
                    recomputed_raw=round(raw_val, 8),
                    recomputed_scaled=round(raw_val, 8),
                    expected_answer=exp_f,
                    scale=scale_clean,
                    derivation_raw=deriv_str,
                    normalized_expr=norm_expr,
                    match_mode=f"verified_percent_operands_explicit_x100{suffix}",
                    abs_diff=round(diff_d, 8),
                    rel_diff=round(rel_d, 8),
                )
            return TatQARecomputeResult(
                passed=False,
                recomputed_raw=round(raw_val, 8),
                recomputed_scaled=round(scaled, 8),
                expected_answer=exp_f,
                scale=scale_clean,
                derivation_raw=deriv_str,
                normalized_expr=norm_expr,
                match_mode="percent_operands_mismatch",
                abs_diff=round(diff, 8),
                rel_diff=round(rel, 8),
                error=f"Percent-operand value {scaled} != expected {exp_f}",
            )

        diff_direct = abs(raw_val - exp_f)
        rel_direct = diff_direct / max(abs(raw_val), abs(exp_f), 1e-12)
        if _close_match(raw_val, exp_f, rel_tol=rel_tol, abs_tol=eff_abs_tol):
            return TatQARecomputeResult(
                passed=True,
                recomputed_raw=round(raw_val, 8),
                recomputed_scaled=round(raw_val, 8),
                expected_answer=exp_f,
                scale=scale_clean,
                derivation_raw=deriv_str,
                normalized_expr=norm_expr,
                match_mode=f"verified_percent_points_direct{suffix}",
                abs_diff=round(diff_direct, 8),
                rel_diff=round(rel_direct, 8),
            )

        if "/" in norm_expr:
            scaled = raw_val * 100.0
            diff_ratio = abs(scaled - exp_f)
            rel_ratio = diff_ratio / max(abs(scaled), abs(exp_f), 1e-12)
            if _close_match(scaled, exp_f, rel_tol=rel_tol, abs_tol=eff_abs_tol):
                return TatQARecomputeResult(
                    passed=True,
                    recomputed_raw=round(raw_val, 8),
                    recomputed_scaled=round(scaled, 8),
                    expected_answer=exp_f,
                    scale=scale_clean,
                    derivation_raw=deriv_str,
                    normalized_expr=norm_expr,
                    match_mode=f"verified_ratio_to_percent_x100{suffix}",
                    abs_diff=round(diff_ratio, 8),
                    rel_diff=round(rel_ratio, 8),
                )

        return TatQARecomputeResult(
            passed=False,
            recomputed_raw=round(raw_val, 8),
            recomputed_scaled=round(raw_val * 100.0 if "/" in norm_expr else raw_val, 8),
            expected_answer=exp_f,
            scale=scale_clean,
            derivation_raw=deriv_str,
            normalized_expr=norm_expr,
            match_mode="percent_mismatch",
            abs_diff=round(diff_direct, 8),
            rel_diff=round(rel_direct, 8),
            error=f"Recomputed {raw_val} (x100={raw_val*100}) != expected {exp_f} (scale=percent)",
        )

    # Case 3: scale in {"", "thousand", "million", "billion"}, no inline unit words
    diff_direct = abs(raw_val - exp_f)
    rel_direct = diff_direct / max(abs(raw_val), abs(exp_f), 1e-12)
    if _close_match(raw_val, exp_f, rel_tol=rel_tol, abs_tol=eff_abs_tol):
        return TatQARecomputeResult(
            passed=True,
            recomputed_raw=round(raw_val, 8),
            recomputed_scaled=round(raw_val, 8),
            expected_answer=exp_f,
            scale=scale_clean,
            derivation_raw=deriv_str,
            normalized_expr=norm_expr,
            match_mode=f"verified_direct_{scale_clean or 'unit'}{suffix}",
            abs_diff=round(diff_direct, 8),
            rel_diff=round(rel_direct, 8),
        )

    return TatQARecomputeResult(
        passed=False,
        recomputed_raw=round(raw_val, 8),
        recomputed_scaled=round(raw_val, 8),
        expected_answer=exp_f,
        scale=scale_clean,
        derivation_raw=deriv_str,
        normalized_expr=norm_expr,
        match_mode="numeric_mismatch",
        abs_diff=round(diff_direct, 8),
        rel_diff=round(rel_direct, 8),
        error=f"Recomputed {raw_val} != expected {exp_f} (scale={scale_clean!r})",
    )


def verify_tatqa_arithmetic(
    derivation: str,
    expected_answer: Any,
    scale: str = "",
    rel_tol: float = 1e-2,
    abs_tol: float = 0.055,
) -> TatQARecomputeResult:
    """Independently recompute a TAT-QA arithmetic question and verify exact numerical match.

    First verifies using standard algebraic parsing; if that fails and the derivation contains
    accounting parenthetical numbers like `(6,919)` (representing `-6,919` in financial tables),
    retries with `accounting_paren_negative=True` and explicitly records the convention in `match_mode`.
    """
    scale_clean = str(scale or "").strip().lower()
    deriv_str = str(derivation or "").strip()

    exp_f: Optional[float] = None
    if isinstance(expected_answer, (int, float)) and not isinstance(expected_answer, bool):
        exp_f = float(expected_answer)
    elif isinstance(expected_answer, list) and len(expected_answer) == 1:
        try:
            exp_f = float(str(expected_answer[0]).replace(",", "").replace("%", "").strip())
        except ValueError:
            exp_f = None
    elif isinstance(expected_answer, str):
        try:
            exp_f = float(expected_answer.replace(",", "").replace("$", "").replace("%", "").strip())
        except ValueError:
            exp_f = None

    if exp_f is None or not math.isfinite(exp_f):
        return TatQARecomputeResult(
            passed=False,
            recomputed_raw=None,
            recomputed_scaled=None,
            expected_answer=None,
            scale=scale_clean,
            derivation_raw=deriv_str,
            normalized_expr="",
            match_mode="non_numeric_expected_answer",
            abs_diff=None,
            rel_diff=None,
            error=f"Expected answer is not numeric: {expected_answer!r}",
        )

    if scale_clean not in SCALE_MULTIPLIERS:
        return TatQARecomputeResult(
            passed=False,
            recomputed_raw=None,
            recomputed_scaled=None,
            expected_answer=exp_f,
            scale=scale_clean,
            derivation_raw=deriv_str,
            normalized_expr="",
            match_mode="unknown_scale",
            abs_diff=None,
            rel_diff=None,
            error=f"Unknown TAT-QA scale: {scale!r}",
        )

    exp_str = str(expected_answer)
    primary = _verify_tatqa_single_mode(
        deriv_str, exp_f, exp_str, scale_clean, rel_tol, abs_tol, accounting_paren_negative=False
    )
    if primary.passed:
        return primary

    if re.search(r"\(\s*[$€£¥]?\s*\d[\d,]*(?:\.\d+)?\s*\)", deriv_str):
        acct = _verify_tatqa_single_mode(
            deriv_str, exp_f, exp_str, scale_clean, rel_tol, abs_tol, accounting_paren_negative=True
        )
        if acct.passed:
            return acct

    return primary

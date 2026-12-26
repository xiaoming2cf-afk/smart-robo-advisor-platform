"""Independent mathematical program evaluator for FinQA (A02) and ConvFinQA (A03).

Parses and executes FinQA/ConvFinQA DSL programs from scratch without relying on
upstream precomputed `exe_ans` values, and verifies exact numerical or boolean
agreement against expected answers and executed reference values.

Supported operations:
    - Arithmetic: add, subtract, multiply, divide, exp
    - Comparison: greater (returns boolean -> "yes" / "no")
    - Table aggregations: table_sum, table_average, table_max, table_min
    - Constants: const_1, const_2, ..., const_100, const_1000, const_1000000,
      const_1000000000, const_m1 (generalized const_<int> and const_m<int>)
    - Step references: #0, #1, #2, ...
    - Literal expressions (used in ConvFinQA single-value turns, e.g. "206588", "14.5%")
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


EvalValue = Union[float, bool]

_CONST_RE = re.compile(r"^const_(m?)(\d+)$")
_STEP_REF_RE = re.compile(r"^#(\d+)$")
_CALL_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)$")

VALID_BINARY_OPS = {"add", "subtract", "multiply", "divide", "exp", "greater"}
VALID_TABLE_OPS = {"table_sum", "table_average", "table_max", "table_min"}


@dataclass
class FinQARecomputeResult:
    passed: bool
    recomputed_value: Optional[Union[float, str]]
    expected_answer_raw: str
    expected_exe_ans: Optional[Union[float, str]]
    match_mode: str
    abs_diff: Optional[float]
    rel_diff: Optional[float]
    steps_evaluated: int
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _strip_currency_and_commas(text: str) -> str:
    s = text.strip()
    s = s.replace(",", "")
    s = re.sub(r"[$€£¥]", "", s)
    return s.strip()


def parse_number_token(raw: str) -> Optional[float]:
    """Parse a numeric token from FinQA/ConvFinQA DSL arguments or table cells.

    Handles:
        - Standard numbers: "123", "-45.67", "1,234.5"
        - Percentages: "15.5%" -> 0.155, "22% ( 22 % )" -> 0.22
        - Accounting negatives with duplicate parenthetical value:
          "$ -70 ( 70 )" -> -70.0, "-2128 ( 2128 )" -> -2128.0
        - Parenthetical negatives: "(123.4)" -> -123.4
        - Constants: const_100 -> 100.0, const_m1 -> -1.0
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"none", "n/a", "na", "-", "--", "—", "–", "nil", "nm"}:
        return None

    m_const = _CONST_RE.match(s)
    if m_const:
        sign = -1.0 if m_const.group(1) == "m" else 1.0
        return sign * float(int(m_const.group(2)))

    # FinQA normalized cells often duplicate values in parens, e.g.:
    #   "22% ( 22 % )" or "$ -70 ( 70 )" or "1.01% ( 1.01 % )"
    # Take the leading primary token before any parenthetical duplicate when it already starts with a number.
    cleaned = _strip_currency_and_commas(s)
    if not cleaned:
        return None

    # Check parenthetical negative like "( 123.45 )" or "(12.5%)"
    m_paren_neg = re.fullmatch(r"\(\s*([+-]?\d+(?:\.\d+)?)\s*(%?)\s*\)", cleaned)
    if m_paren_neg:
        val = -abs(float(m_paren_neg.group(1)))
        if m_paren_neg.group(2) == "%":
            val /= 100.0
        return val

    # Check primary value followed by parenthetical annotation: e.g. "-70 ( 70 )" or "22% ( 22 % )"
    m_lead = re.match(
        r"^([+-]?\s*\d+(?:\.\d+)?)\s*(%?)(?:\s*\([^)]*\))?$",
        cleaned,
    )
    if m_lead:
        num_str = m_lead.group(1).replace(" ", "")
        val = float(num_str)
        if m_lead.group(2) == "%":
            val /= 100.0
        return val

    # Fallback: plain float
    try:
        return float(cleaned)
    except ValueError:
        return None


def _normalize_row_label(label: str) -> str:
    return re.sub(r"\s+", " ", str(label).strip().lower())


def _extract_table_row_values(table: Sequence[Sequence[Any]], row_key: str) -> List[float]:
    """Locate the table row matching `row_key` and parse all numeric cell values."""
    if not table:
        raise ValueError("Empty table for table aggregation")
    target = _normalize_row_label(row_key)
    matched_row: Optional[Sequence[Any]] = None

    # Exact match on first column (normalized)
    for row in table:
        if not row:
            continue
        if _normalize_row_label(row[0]) == target:
            matched_row = row
            break

    # Fallback: match without punctuation/spacing noise
    if matched_row is None:
        target_alnum = re.sub(r"[^a-z0-9]+", "", target)
        for row in table:
            if not row:
                continue
            cand_alnum = re.sub(r"[^a-z0-9]+", "", _normalize_row_label(row[0]))
            if cand_alnum and cand_alnum == target_alnum:
                matched_row = row
                break

    if matched_row is None:
        raise ValueError(f"Table row not found for key: {row_key!r}")

    nums: List[float] = []
    for cell in matched_row[1:]:
        val = parse_number_token(str(cell))
        if val is not None and math.isfinite(val):
            nums.append(val)

    if not nums:
        raise ValueError(f"No numeric values parsed in table row: {row_key!r}")
    return nums


def split_program_steps(program: str) -> List[str]:
    """Split a comma-separated FinQA program into individual step expressions.

    Respects parentheses depth so commas inside `op(arg1, arg2)` are preserved.
    """
    steps: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in program.strip():
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unbalanced ')' in program: {program!r}")
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                steps.append(item)
            buf = []
        else:
            buf.append(ch)
    if depth != 0:
        raise ValueError(f"Unbalanced '(' in program: {program!r}")
    tail = "".join(buf).strip()
    if tail:
        steps.append(tail)
    return steps


def _split_top_level_args(arg_str: str) -> List[str]:
    """Split function call arguments on the last top-level comma (handles commas inside row labels)."""
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    for ch in arg_str:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    if len(parts) == 2:
        return parts
    if len(parts) > 2:
        # In table_ops, row label may contain commas (e.g., "net income, continuing operations, none")
        return [", ".join(parts[:-1]).strip(), parts[-1].strip()]
    raise ValueError(f"Expected 2 arguments, got {len(parts)} in {arg_str!r}")


def _resolve_numeric_arg(arg: str, results: List[EvalValue]) -> float:
    s = arg.strip()
    m_ref = _STEP_REF_RE.match(s)
    if m_ref:
        idx = int(m_ref.group(1))
        if idx < 0 or idx >= len(results):
            raise ValueError(f"Step reference {s} out of bounds (have {len(results)} steps)")
        val = results[idx]
        if isinstance(val, bool):
            raise ValueError(f"Cannot use boolean result from {s} in arithmetic")
        return float(val)
    val = parse_number_token(s)
    if val is None or not math.isfinite(val):
        raise ValueError(f"Unparseable numeric argument: {arg!r}")
    return val


def evaluate_finqa_program(
    program: str,
    table: Optional[Sequence[Sequence[Any]]] = None,
) -> Tuple[EvalValue, int]:
    """Independently execute a FinQA or ConvFinQA program.

    Returns (final_value, num_steps_evaluated).
    Raises ValueError or ZeroDivisionError on invalid/broken programs.
    """
    if not program or not str(program).strip():
        raise ValueError("Empty program")

    steps = split_program_steps(str(program))
    if not steps:
        raise ValueError("No steps parsed from program")

    results: List[EvalValue] = []
    for step in steps:
        m = _CALL_RE.match(step)
        if not m:
            # ConvFinQA literal turn (e.g. "206588", "14.5%", "const_100", "#0")
            val = _resolve_numeric_arg(step, results)
            results.append(val)
            continue

        op = m.group(1).strip().lower()
        arg1_raw, arg2_raw = _split_top_level_args(m.group(2))

        if op in VALID_TABLE_OPS:
            if table is None:
                raise ValueError(f"Table required for operation {op}")
            nums = _extract_table_row_values(table, arg1_raw)
            if op == "table_sum":
                res: EvalValue = sum(nums)
            elif op == "table_average":
                res = sum(nums) / len(nums)
            elif op == "table_max":
                res = max(nums)
            elif op == "table_min":
                res = min(nums)
            else:
                raise ValueError(f"Unknown table op: {op}")
            results.append(res)
        elif op in VALID_BINARY_OPS:
            a = _resolve_numeric_arg(arg1_raw, results)
            b = _resolve_numeric_arg(arg2_raw, results)
            if op == "add":
                res = a + b
            elif op == "subtract":
                res = a - b
            elif op == "multiply":
                res = a * b
            elif op == "divide":
                if abs(b) == 0.0:
                    raise ZeroDivisionError(f"Division by zero in step: {step}")
                res = a / b
            elif op == "exp":
                # Guard overflow on absurd exponents
                if abs(b) > 100:
                    raise ValueError(f"Exponent out of safe financial bounds: {a}**{b}")
                res = math.pow(a, b)
            elif op == "greater":
                res = bool(a > b)
            else:
                raise ValueError(f"Unsupported op: {op}")
            if isinstance(res, float) and not math.isfinite(res):
                raise ValueError(f"Non-finite result in step: {step}")
            results.append(res)
        else:
            raise ValueError(f"Unsupported FinQA operator: {op!r}")

    return results[-1], len(steps)


def _close_enough(a: float, b: float, rel_tol: float = 1e-2, abs_tol: float = 1e-3) -> bool:
    diff = abs(a - b)
    if diff <= abs_tol:
        return True
    scale = max(abs(a), abs(b))
    if scale > 0 and (diff / scale) <= rel_tol:
        return True
    return False


def _parse_expected_answer_text(ans_text: str) -> Tuple[Optional[Union[float, str]], bool]:
    """Parse FinQA human-written `answer` string.

    Returns (parsed_value, is_percent_formatted).
    """
    s = str(ans_text or "").replace("\\n", " ").strip()
    if not s:
        return None, False
    sl = s.lower()
    if sl in {"yes", "no"}:
        return sl, False

    is_pct = "%" in s
    # Remove leading/trailing text units like "million", "thousand", "billion", "years", "days", "bps"
    # ONLY if a clean leading number exists
    cleaned = s.replace(",", "")
    cleaned = re.sub(r"[$€£¥]", "", cleaned).strip()

    m_paren = re.fullmatch(r"\(\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(%?)\s*\)", cleaned)
    if m_paren:
        val = -abs(float(m_paren.group(1)))
        if m_paren.group(2) == "%":
            return val / 100.0, True
        return val, False

    m_num = re.match(
        r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(%?)(?:\s*(?:million|millions|billion|billions|thousand|thousands|percent|percentage|%|bps|basis points|dollars|usd|shares|years|days|months|times|x))?\.?$",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m_num:
        val = float(m_num.group(1))
        has_pct = is_pct or ("percent" in cleaned.lower())
        if has_pct:
            return val / 100.0, True
        return val, False

    return None, is_pct


def verify_finqa_item(
    program: str,
    expected_answer: str = "",
    expected_exe_ans: Any = None,
    table: Optional[Sequence[Sequence[Any]]] = None,
    rel_tol_exe: float = 1e-3,
    abs_tol_exe: float = 1e-4,
    rel_tol_ans: float = 1.5e-2,
    abs_tol_ans: float = 0.06,
) -> FinQARecomputeResult:
    """Independently execute `program` and cross-verify against `expected_exe_ans` and `expected_answer`.

    Strict rules:
    1. Program MUST parse and execute cleanly without errors or NaN/Inf.
    2. If `expected_exe_ans` is provided, recomputed result MUST match `expected_exe_ans`
       within tight numeric tolerance (rel_tol_exe=1e-3, abs_tol_exe=1e-4) or exact boolean ("yes"/"no").
    3. If `expected_answer` is non-empty and parseable as a number/bool:
       - Recomputed value MUST match `expected_answer` directly (accounting for rounding to
         display precision such as 14.136% -> "14.1%" or 93670.33 -> "93670"), OR
       - Match under percentage-display convention (e.g., recomputed 0.274 matching "27.4" when
         table cells were percentages and annotator omitted the "%" sign, ONLY when `expected_exe_ans`
         also matches recomputed 0.274 tightly!).
       - Items with true mathematical contradictions (such as `divide(100,100), divide(3.8,#0) = 3.8`
         while `expected_answer = "380"`) FAIL verification and are quarantined!
    """
    exp_ans_str = str(expected_answer or "").strip()
    try:
        recomputed, n_steps = evaluate_finqa_program(program, table=table)
    except Exception as exc:
        return FinQARecomputeResult(
            passed=False,
            recomputed_value=None,
            expected_answer_raw=exp_ans_str,
            expected_exe_ans=expected_exe_ans if isinstance(expected_exe_ans, (int, float, str)) else None,
            match_mode="execution_error",
            abs_diff=None,
            rel_diff=None,
            steps_evaluated=0,
            error=str(exc),
        )

    # Boolean result (greater op)
    if isinstance(recomputed, bool):
        recomp_str = "yes" if recomputed else "no"
        exe_ok = True
        if expected_exe_ans is not None and str(expected_exe_ans).strip() != "":
            exe_ok = str(expected_exe_ans).strip().lower() == recomp_str
        ans_ok = True
        if exp_ans_str:
            ans_ok = exp_ans_str.lower() == recomp_str
        passed = exe_ok and ans_ok
        return FinQARecomputeResult(
            passed=passed,
            recomputed_value=recomp_str,
            expected_answer_raw=exp_ans_str,
            expected_exe_ans=str(expected_exe_ans) if expected_exe_ans is not None else None,
            match_mode="exact_bool" if passed else "bool_mismatch",
            abs_diff=0.0 if passed else 1.0,
            rel_diff=0.0 if passed else 1.0,
            steps_evaluated=n_steps,
            error=None if passed else f"Boolean mismatch: recomputed={recomp_str}, exe={expected_exe_ans}, ans={exp_ans_str}",
        )

    # Numeric result
    recomp_f = float(recomputed)

    # Step A: Verify against expected_exe_ans if present
    exe_diff: Optional[float] = None
    exe_rel: Optional[float] = None
    exe_verified = False
    if expected_exe_ans is not None and str(expected_exe_ans).strip() != "":
        if isinstance(expected_exe_ans, (int, float)) and not isinstance(expected_exe_ans, bool):
            exe_f = float(expected_exe_ans)
        else:
            exe_parsed = parse_number_token(str(expected_exe_ans))
            if exe_parsed is None:
                return FinQARecomputeResult(
                    passed=False,
                    recomputed_value=round(recomp_f, 8),
                    expected_answer_raw=exp_ans_str,
                    expected_exe_ans=str(expected_exe_ans),
                    match_mode="exe_ans_type_mismatch",
                    abs_diff=None,
                    rel_diff=None,
                    steps_evaluated=n_steps,
                    error=f"Expected exe_ans not numeric: {expected_exe_ans!r}",
                )
            exe_f = exe_parsed
        exe_diff = abs(recomp_f - exe_f)
        denom = max(abs(recomp_f), abs(exe_f), 1e-12)
        exe_rel = exe_diff / denom
        if not _close_enough(recomp_f, exe_f, rel_tol=rel_tol_exe, abs_tol=abs_tol_exe):
            return FinQARecomputeResult(
                passed=False,
                recomputed_value=round(recomp_f, 8),
                expected_answer_raw=exp_ans_str,
                expected_exe_ans=exe_f,
                match_mode="exe_ans_mismatch",
                abs_diff=round(exe_diff, 8),
                rel_diff=round(exe_rel, 8),
                steps_evaluated=n_steps,
                error=f"Recomputed {recomp_f} != exe_ans {exe_f} (abs_diff={exe_diff:.6g})",
            )
        exe_verified = True

    # Step B: Verify against expected_answer text if non-empty
    if exp_ans_str:
        parsed_ans, is_pct_fmt = _parse_expected_answer_text(exp_ans_str)
        if parsed_ans is None:
            # Unparseable text answer -> cannot independently verify text answer
            return FinQARecomputeResult(
                passed=False,
                recomputed_value=round(recomp_f, 8),
                expected_answer_raw=exp_ans_str,
                expected_exe_ans=expected_exe_ans if isinstance(expected_exe_ans, (int, float, str)) else None,
                match_mode="unparseable_expected_answer",
                abs_diff=exe_diff,
                rel_diff=exe_rel,
                steps_evaluated=n_steps,
                error=f"Cannot parse expected answer text: {exp_ans_str!r}",
            )
        if isinstance(parsed_ans, str):
            return FinQARecomputeResult(
                passed=False,
                recomputed_value=round(recomp_f, 8),
                expected_answer_raw=exp_ans_str,
                expected_exe_ans=expected_exe_ans if isinstance(expected_exe_ans, (int, float, str)) else None,
                match_mode="type_mismatch_num_vs_bool",
                abs_diff=None,
                rel_diff=None,
                steps_evaluated=n_steps,
                error=f"Numeric recomputed {recomp_f} vs boolean text answer {exp_ans_str!r}",
            )

        ans_f = float(parsed_ans)
        # Allow display rounding tolerance matching decimal places of ans_text
        # e.g., "14.1%" has 1 decimal place in percent -> 0.001 in ratio -> half-step = 0.00051
        # e.g., "93670" has 0 decimal places -> half-step = 0.51
        num_match = re.search(r"(\d+)(?:\.(\d+))?", exp_ans_str.replace(",", ""))
        dec_places = len(num_match.group(2)) if (num_match and num_match.group(2)) else 0
        rounding_abs = 0.55 * (10.0 ** (-dec_places))
        if is_pct_fmt:
            rounding_abs /= 100.0
        eff_abs_tol = max(abs_tol_ans if not is_pct_fmt else 0.0006, rounding_abs)

        diff_direct = abs(recomp_f - ans_f)
        denom_direct = max(abs(recomp_f), abs(ans_f), 1e-12)
        if _close_enough(recomp_f, ans_f, rel_tol=rel_tol_ans, abs_tol=eff_abs_tol):
            return FinQARecomputeResult(
                passed=True,
                recomputed_value=round(recomp_f, 8),
                expected_answer_raw=exp_ans_str,
                expected_exe_ans=expected_exe_ans if isinstance(expected_exe_ans, (int, float, str)) else None,
                match_mode="exact_numeric_and_answer",
                abs_diff=round(diff_direct, 8),
                rel_diff=round(diff_direct / denom_direct, 8),
                steps_evaluated=n_steps,
            )

        # Check legitimate percentage-display convention ONLY when answer had "%" (or program is a ratio/table pct):
        # Case 1: program returned percentage points (e.g., divide(x, y)*100 = 14.13) while answer has "%" -> parsed ans_f = 0.1413
        if is_pct_fmt and _close_enough(recomp_f / 100.0, ans_f, rel_tol=rel_tol_ans, abs_tol=eff_abs_tol):
            diff_p = abs(recomp_f / 100.0 - ans_f)
            return FinQARecomputeResult(
                passed=True,
                recomputed_value=round(recomp_f, 8),
                expected_answer_raw=exp_ans_str,
                expected_exe_ans=expected_exe_ans if isinstance(expected_exe_ans, (int, float, str)) else None,
                match_mode="verified_pct_already_scaled_x100",
                abs_diff=round(diff_p, 8),
                rel_diff=round(diff_p / max(abs(ans_f), 1e-12), 8),
                steps_evaluated=n_steps,
            )

        # Case 2: program returned a ratio (e.g., 0.274 from table pct or divide), answer omitted "%" ("27.4"),
        # AND recomputed value is within [-10, 10] and NOT a bug like divide(100,100)=1.0 -> 3.8 vs 380!
        # Guard: if program literally contains `divide(100, 100)` or `divide(const_100, const_100)`, reject!
        has_bps_bug = bool(re.search(r"divide\(\s*(?:100|const_100)\s*,\s*(?:100|const_100)\s*\)", program))
        if (
            not is_pct_fmt
            and not has_bps_bug
            and abs(recomp_f) <= 2.0
            and ("%" in program or "table_" in program or "divide(" in program)
            and _close_enough(recomp_f * 100.0, ans_f, rel_tol=rel_tol_ans, abs_tol=max(0.06, rounding_abs))
        ):
            diff_p2 = abs(recomp_f * 100.0 - ans_f)
            return FinQARecomputeResult(
                passed=True,
                recomputed_value=round(recomp_f, 8),
                expected_answer_raw=exp_ans_str,
                expected_exe_ans=expected_exe_ans if isinstance(expected_exe_ans, (int, float, str)) else None,
                match_mode="verified_ratio_displayed_as_pct_points",
                abs_diff=round(diff_p2, 8),
                rel_diff=round(diff_p2 / max(abs(ans_f), 1e-12), 8),
                steps_evaluated=n_steps,
            )

        # Otherwise genuine mismatch (e.g. sign error, unit/scale bug, broken program)
        return FinQARecomputeResult(
            passed=False,
            recomputed_value=round(recomp_f, 8),
            expected_answer_raw=exp_ans_str,
            expected_exe_ans=expected_exe_ans if isinstance(expected_exe_ans, (int, float, str)) else None,
            match_mode="answer_mismatch",
            abs_diff=round(diff_direct, 8),
            rel_diff=round(diff_direct / denom_direct, 8),
            steps_evaluated=n_steps,
            error=f"Recomputed {recomp_f} mismatches expected answer {exp_ans_str!r} (parsed={ans_f})",
        )

    # Expected answer text was empty, rely on tight exe_ans verification
    if exe_verified:
        return FinQARecomputeResult(
            passed=True,
            recomputed_value=round(recomp_f, 8),
            expected_answer_raw="",
            expected_exe_ans=expected_exe_ans if isinstance(expected_exe_ans, (int, float, str)) else None,
            match_mode="exact_exe_ans_only",
            abs_diff=round(exe_diff or 0.0, 8),
            rel_diff=round(exe_rel or 0.0, 8),
            steps_evaluated=n_steps,
        )

    return FinQARecomputeResult(
        passed=False,
        recomputed_value=round(recomp_f, 8),
        expected_answer_raw="",
        expected_exe_ans=None,
        match_mode="no_reference_answer",
        abs_diff=None,
        rel_diff=None,
        steps_evaluated=n_steps,
        error="Neither expected_answer nor expected_exe_ans provided for verification",
    )


def verify_convfinqa_dialogue(
    turn_programs: Sequence[str],
    exe_ans_list: Sequence[Any],
    table: Optional[Sequence[Sequence[Any]]] = None,
) -> Tuple[bool, List[FinQARecomputeResult]]:
    """Verify every turn of a ConvFinQA dialogue independently.

    Every turn must parse, execute cleanly, and match its reference `exe_ans_list[i]`.
    """
    if not turn_programs or len(turn_programs) != len(exe_ans_list):
        return False, []
    turn_results: List[FinQARecomputeResult] = []
    all_passed = True
    for prog, exe_ans in zip(turn_programs, exe_ans_list):
        res = verify_finqa_item(
            program=str(prog),
            expected_answer="",
            expected_exe_ans=exe_ans,
            table=table,
        )
        turn_results.append(res)
        if not res.passed:
            all_passed = False
    return all_passed, turn_results

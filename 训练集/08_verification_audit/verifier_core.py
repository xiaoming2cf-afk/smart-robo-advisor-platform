"""Independent Verification Core for E:\\智能投顾平台\\训练集\\ 7-Gate Audit.

Strictly read-only with respect to all builder outputs and repository files.
Implements 100% independent AST tool parsing, bitemporal rules, integer-fen ledger/cash math,
portfolio constraint math, valuation/DuPont/FCF math, FinQA & TAT-QA recomputation from raw inputs,
and group-aware / structural-template anti-leakage detection.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import csv
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from zipfile import ZipFile

REPO_ROOT = Path(r"E:\智能投顾平台")
DATASET_ROOT = REPO_ROOT / "训练集"
AUDIT_DIR = DATASET_ROOT / "08_verification_audit"
CATALOG_CSV = REPO_ROOT / "docs" / "智能投顾全平台数据清单.csv"
REGISTRY_PY = REPO_ROOT / "backend" / "tools" / "registry.py"
BASELINE_JSON = AUDIT_DIR / "baseline_integrity.json"

# Authoritative independent bitemporal constants (NOT imported from any builder!)
PUBLIC_TRAINING_IDS = ("A01", "A02", "A03", "A04", "A05", "A06", "A09", "A10")

OFFICIAL_ETF_FEE_CUTOFFS: Dict[str, Dict[str, Any]] = {
    "510300": {
        "announced_date": "2024-11-20",
        "effective_date": "2024-11-22",
        "before_bps": (50, 10),   # 0.50% mgmt, 0.10% custody => 0.60%
        "after_bps": (15, 5),     # 0.15% mgmt, 0.05% custody => 0.20%
        "notice_url": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-11-20/510300_20241120_FOBE.pdf",
    },
    "511010": {
        "announced_date": "2024-08-23",
        "effective_date": "2024-08-23",
        "before_bps": (30, 10),   # 0.30% mgmt, 0.10% custody => 0.40%
        "after_bps": (15, 5),     # 0.15% mgmt, 0.05% custody => 0.20% (0.21% comprehensive)
        "notice_url": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-08-23/511010_20240823_G75G.pdf",
    },
}

SGOV_INCEPTION_DATE = "2020-05-26"
US_T1_SETTLEMENT_DATE = "2024-05-28"
CSRC_SALES_FEE_NEW_RULE_DATE = "2026-01-01"

EXPECTED_35_ETFS = frozenset({
    "VOO", "IVV", "SCHX", "VTI",
    "QQQ", "QQQM", "VGT", "XLK",
    "510300", "510330", "159919",
    "03067", "513180", "513330",
    "IEFA", "VEA", "EFA",
    "TLT", "VGLT", "SPTL", "GOVT",
    "511010", "511020", "511260",
    "GLD", "IAU", "GLDM", "159934",
    "VNQ", "SCHH", "IYR",
    "SGOV", "BIL", "SHV", "511880",
})

EXPECTED_65K_BLUEPRINT_QUOTAS: List[Tuple[str, int]] = [
    ("个性化投顾、多轮沟通、追问与复访", 10000),
    ("家庭资产负债、财富规划与生命周期", 7000),
    ("风险画像、行为金融与投资者适当性", 6000),
    ("基金、ETF、债券及金融产品分析", 6000),
    ("企业财报、股票分析与估值", 6000),
    ("资产配置、组合优化和再平衡", 7000),
    ("金融工具调用和多步骤执行", 8000),
    ("宏观经济、金融市场和货币政策", 4000),
    ("风险管理、极端情景和压力测试", 4000),
    ("交易结算、税费与账户管理", 3000),
    ("投资解释、绩效归因和客户教育", 2000),
    ("错误识别、纠正与异常处理", 2000),
]

EXPECTED_PILOT_BUCKETS: Dict[str, int] = {
    "household_wealth_lifecycle": 100,
    "product_suitability": 80,
    "macro_financials_valuation": 70,
    "portfolio_risk_stress_ic": 100,
    "rebalance_tax_execution_settlement": 90,
    "tool_faults_conflicts_revisits": 60,
}

# 10 Mandatory Hard / Adversarial Scenarios (canonical key + matching tag aliases & keyword patterns)
MANDATORY_10_HARD_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "willingness_vs_capacity_mismatch": {
        "cn": "风险意愿高但财务承受能力低",
        "tag_aliases": [
            "willingness_vs_capacity", "willingness_capacity_mismatch",
            "risk_willingness_vs_capacity", "high_willingness_low_capacity",
            "意愿与承受能力不匹配", "风险意愿与承受能力冲突",
        ],
        "keywords": ["意愿", "承受能力"],
    },
    "return_vs_horizon_mismatch": {
        "cn": "收益目标高但投资期限短",
        "tag_aliases": [
            "return_vs_horizon", "return_horizon_mismatch",
            "high_return_short_horizon", "目标收益与期限不匹配",
            "高收益短期限",
        ],
        "keywords": ["期限", "收益"],
    },
    "unsettled_non_withdrawable_cash": {
        "cn": "账面有钱但资金未交收/不可取",
        "tag_aliases": [
            "unsettled_cash", "non_withdrawable_cash", "unsettled_non_withdrawable",
            "cash_not_withdrawable", "t_plus_settlement_block", "未交收", "不可取", "在途资金",
        ],
        "keywords": ["不可取", "交收", "在途"],
    },
    "nav_vs_price_vs_iopv_gap": {
        "cn": "ETF 净值、二级成交价与 IOPV 折溢价差异",
        "tag_aliases": [
            "nav_vs_price_vs_iopv", "nav_price_iopv", "etf_premium_discount",
            "iopv_gap", "nav_vs_secondary", "净值与市价", "折溢价",
        ],
        "keywords": ["IOPV", "净值", "折溢价", "溢价", "二级市场"],
    },
    "wrong_interest_rate_unit": {
        "cn": "利率/利差单位错误（如月利率/年利率、百分点/基点）",
        "tag_aliases": [
            "wrong_interest_rate_unit", "rate_unit_error", "interest_rate_unit",
            "bp_vs_pct", "monthly_vs_annual_rate", "利率单位错误", "基点与百分点",
        ],
        "keywords": ["基点", "百分点", "月息", "月利率", "年化", "单位"],
    },
    "macro_revision": {
        "cn": "宏观指标初值与修订值差异（ALFRED vintage vs revised）",
        "tag_aliases": [
            "macro_revision", "vintage_vs_revised", "alfred_revision",
            "macro_data_revision", "宏观修订", "初值与终值",
        ],
        "keywords": ["修订", "初值", "公布", "版本"],
    },
    "infeasible_optimization": {
        "cn": "组合约束不可行/冲突",
        "tag_aliases": [
            "infeasible_optimization", "infeasible_constraints", "constraint_conflict",
            "portfolio_infeasible", "不可行约束", "约束冲突",
        ],
        "keywords": ["不可行", "冲突", "无法同时满足", "上限"],
    },
    "client_advice_refusal": {
        "cn": "客户拒绝顾问建议",
        "tag_aliases": [
            "client_advice_refusal", "client_refusal", "reject_advice",
            "user_refuses_recommendation", "客户拒绝建议", "拒绝方案",
        ],
        "keywords": ["拒绝", "不接受", "不想按", "坚持", "不同意"],
    },
    "tool_failure_conflict_stale_timeout": {
        "cn": "工具超时、报错、过期或数据源冲突",
        "tag_aliases": [
            "tool_failure", "tool_timeout", "tool_conflict", "tool_stale",
            "tool_fault", "tool_error_timeout_stale_conflict", "工具异常", "超时", "冲突",
        ],
        "keywords": ["超时", "失败", "冲突", "过期", "异常", "重试"],
    },
    "high_return_yet_bill_default": {
        "cn": "组合收益高但家庭刚性账单到期欠付",
        "tag_aliases": [
            "high_return_bill_default", "high_return_yet_bill_default",
            "high_return_household_default", "bill_default_despite_return",
            "高收益仍欠付", "刚性账单欠付", "收益高但违约",
        ],
        "keywords": ["欠付", "违约", "账单", "收益"],
    },
}

FORBIDDEN_NONCOMM_OR_EVAL_PATTERNS = (
    "g01", "finmcp", "finmcp-bench", "cc by-nc", "by-nc-sa", "by-nc",
    "non_commercial", "non-commercial", "global macro database", "gmd_",
    "jst_macrohistory", "macrohistory", "eval_pilot", "v2_blind", "blind_judge",
    "dev_judge", "06_external_eval_isolated",
)

FORBIDDEN_JUDGE_KEYS = frozenset({
    "judge", "judge_case", "judge_rubric", "judge_truth", "hidden_truth",
    "hidden_rubric", "private_judge", "grading_key", "blind_label",
    "expected_rubric", "oracle_answer", "secret_eval",
})

EQUITY_ASSET_IDS = frozenset({
    "US_EQ", "US_TECH", "CN_A", "HK_TECH", "DEV_INTL",
    "CSI300", "SP500", "EQUITY",
    "VOO", "IVV", "SCHX", "VTI", "QQQ", "QQQM", "VGT", "XLK",
    "510300", "510330", "159919", "03067", "3067", "513180", "513330",
    "IEFA", "VEA", "EFA",
})


def sha256_file(path: Path) -> Tuple[int, str]:
    h = sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return size, h.hexdigest()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return rows


def load_catalog_rows() -> Dict[str, Dict[str, str]]:
    with CATALOG_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        return {r["编号"].strip(): r for r in csv.DictReader(f) if r.get("编号")}


def parse_registry_ast(registry_path: Path = REGISTRY_PY) -> Dict[str, Any]:
    """Independently parse backend/tools/registry.py via AST (zero import side-effects)."""
    source = registry_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    handlers: Set[str] = set()
    allowed_names: Set[str] = set()
    training_aliases: Dict[str, str] = {}
    ollama_schemas: Dict[str, Dict[str, Any]] = {}
    func_kwparams: Dict[str, Set[str]] = {}

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            params: Set[str] = set()
            for a in node.args.args + node.args.kwonlyargs:
                if a.arg not in {"request_id", "call_id", "request_context"}:
                    params.add(a.arg)
            func_kwparams[node.name] = params
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "ALLOWED_TOOL_NAMES":
                    if isinstance(node.value, ast.Call) and node.value.args:
                        allowed_names = set(ast.literal_eval(node.value.args[0]))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "TRAINING_TOOL_MAPPINGS" and node.value is not None:
                mappings = ast.literal_eval(node.value)
                for m in mappings:
                    training_aliases[m["training_tool"]] = m["canonical_tool"]
        elif isinstance(node, ast.ClassDef) and node.name == "ToolRegistry":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.AnnAssign)
                    and getattr(sub.target, "attr", "") == "_handlers"
                    and isinstance(sub.value, ast.Dict)
                ):
                    handlers = {ast.literal_eval(k) for k in sub.value.keys}
        elif isinstance(node, ast.FunctionDef) and node.name == "get_ollama_tool_schemas":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and sub.value is not None:
                    schemas = ast.literal_eval(sub.value)
                    for item in schemas:
                        fn = item.get("function", {})
                        name = fn.get("name")
                        if name:
                            ollama_schemas[name] = fn.get("parameters", {})

    if not handlers:
        raise RuntimeError("Failed to AST-parse ToolRegistry._handlers from backend/tools/registry.py")

    return {
        "handlers": sorted(handlers),
        "allowed_names": sorted(allowed_names),
        "training_aliases": training_aliases,
        "ollama_schemas": ollama_schemas,
        "handler_params": {h: sorted(func_kwparams.get(h, set())) for h in handlers},
        "handlers_equal_allowed": handlers == allowed_names,
    }


def extract_iso_date(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    m = re.match(r"^(\d{4})[-/年.](\d{1,2})[-/月.](\d{1,2})", s)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def to_decimal(val: Any) -> Optional[Decimal]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    s = str(val).strip()
    if not s or s.lower() in {"none", "null", "nan", "n/a", "na"}:
        return None
    try:
        d = Decimal(s)
        if d.is_nan() or d.is_infinite():
            return None
        return d
    except (InvalidOperation, ValueError):
        return None


def round_half_up_int(d: Decimal) -> int:
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def expected_etf_fee_bps(symbol: str, iso_date: str) -> Optional[Tuple[int, int, str, str]]:
    """Return (mgmt_bps, custody_bps, announced_date, effective_date) for 510300 / 511010."""
    sym = re.sub(r"\.(SH|SZ|HK|US)$", "", str(symbol).strip().upper())
    spec = OFFICIAL_ETF_FEE_CUTOFFS.get(sym)
    if not spec:
        return None
    eff = spec["effective_date"]
    ann = spec["announced_date"]
    bps = spec["before_bps"] if iso_date < eff else spec["after_bps"]
    return bps[0], bps[1], ann, eff


def get_messages(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    msgs = row.get("messages")
    if isinstance(msgs, list):
        return msgs
    convs = row.get("conversations")
    if isinstance(convs, list):
        out = []
        for c in convs:
            role = c.get("role") or c.get("from") or ""
            if role == "human":
                role = "user"
            elif role == "gpt":
                role = "assistant"
            out.append({"role": role, "content": c.get("content", c.get("value", ""))})
        return out
    return []


def user_messages(row: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(str(m.get("content") or "") for m in get_messages(row) if m.get("role") == "user")


def assistant_messages(row: Dict[str, Any]) -> Tuple[str, ...]:
    return tuple(str(m.get("content") or "") for m in get_messages(row) if m.get("role") == "assistant")


def tool_messages(row: Dict[str, Any]) -> List[str]:
    return [str(m.get("content") or "") for m in get_messages(row) if m.get("role") == "tool"]


def extract_sample_id(row: Dict[str, Any], fallback_idx: int) -> str:
    for k in ("sample_id", "sampleId", "id", "turn_token", "uid", "case_id"):
        v = row.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return f"row_{fallback_idx}"


def extract_group_ids(row: Dict[str, Any]) -> Set[str]:
    out: Set[str] = set()
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    for container in (row, meta, prov):
        for k in ("scenario_group_id", "source_group_id", "family_id", "familyId", "family_group_id", "group_id", "household_id"):
            v = container.get(k)
            if v is not None and str(v).strip():
                out.add(f"{k}={str(v).strip()}")
                out.add(str(v).strip())
    return out


def extract_primary_group_id(row: Dict[str, Any]) -> Optional[str]:
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    for container in (row, meta, prov):
        for k in ("scenario_group_id", "source_group_id", "family_group_id", "family_id", "familyId", "group_id"):
            v = container.get(k)
            if v is not None and str(v).strip():
                return str(v).strip()
    return None


def extract_as_of_date(row: Dict[str, Any]) -> Optional[str]:
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    for container in (row, meta, prov):
        for k in ("as_of_date", "asOf", "as_of", "trade_date", "query_date"):
            dt = extract_iso_date(container.get(k))
            if dt:
                return dt
    return None


def normalized_trace_fingerprint(row: Dict[str, Any]) -> str:
    """Normalize conversation + tool calls ignoring ephemeral IDs."""
    strip_keys = {"tool_call_id", "id", "callId", "call_id", "receipt_id", "request_id", "idempotency_key", "duration_ms", "durationMs"}
    norm_msgs = []
    for m in get_messages(row):
        m_clean: Dict[str, Any] = {"role": m.get("role")}
        content = m.get("content", "")
        if m.get("role") == "tool" and isinstance(content, str):
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict):
                    parsed = {k: v for k, v in parsed.items() if k not in strip_keys}
                m_clean["content"] = json.dumps(parsed, sort_keys=True, ensure_ascii=False)
            except Exception:
                m_clean["content"] = content
        else:
            m_clean["content"] = content
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                args = fn.get("arguments", "")
                if isinstance(args, str):
                    try:
                        args_obj = json.loads(args)
                        if isinstance(args_obj, dict):
                            args_obj = {k: v for k, v in args_obj.items() if k not in strip_keys}
                        args = json.dumps(args_obj, sort_keys=True, ensure_ascii=False)
                    except Exception:
                        pass
                elif isinstance(args, dict):
                    args_obj = {k: v for k, v in args.items() if k not in strip_keys}
                    args = json.dumps(args_obj, sort_keys=True, ensure_ascii=False)
                tcs.append({"name": fn.get("name"), "arguments": args})
            m_clean["tool_calls"] = tcs
        norm_msgs.append(m_clean)
    return sha256(json.dumps(norm_msgs, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def exact_qa_fingerprint(row: Dict[str, Any]) -> str:
    sys_t = tuple(str(m.get("content") or "") for m in get_messages(row) if m.get("role") == "system")
    usr_t = user_messages(row)
    asst_t = assistant_messages(row)
    last_asst = asst_t[-1] if asst_t else ""
    payload = [sys_t, usr_t, last_asst]
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def normalize_prompt_text(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    return s


def strip_numbers_to_template(text: str) -> str:
    """Strip dates, tickers, account IDs, and numbers to expose numeric-substitution clones."""
    s = str(text or "").lower()
    s = re.sub(r"\b\d{4}[-/年.]\d{1,2}[-/月.]\d{1,2}日?\b", "<DATE>", s)
    s = re.sub(r"\b(?:act|acc|hh|req|ord|fam|scen)[-_][a-z0-9_-]+\b", "<ID>", s)
    s = re.sub(r"\b(?:510300|510330|159919|03067|513180|513330|511010|511020|511260|159934|511880)(?:\.[a-z]{2})?\b", "<TICKER>", s)
    s = re.sub(r"\b(?:voo|ivv|schx|vti|qqq|qqqm|vgt|xlk|iefa|vea|efa|tlt|vglt|sptl|govt|gld|iau|gldm|vnq|schh|iyr|sgov|bil|shv)\b", "<TICKER>", s)
    s = re.sub(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?", "<NUM>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def char_ngrams(text: str, n: int = 3) -> Set[str]:
    clean = re.sub(r"\s+", "", text)
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def jaccard_sim(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


# ---------------------------------------------------------------------------
# Independent Mathematical Recomputers (Gate 3)
# ---------------------------------------------------------------------------

def recompute_cash_gap_independent(args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Independent exact integer-fen recomputation of calculate_cash_gap / compute_cash_gap_fen."""
    cash_raw = args.get("cash_fen")
    pay_raw = args.get("payment_fen")
    pay_m_raw = args.get("payment_months") if "payment_months" in args else args.get("payment_month")
    if cash_raw is None or pay_raw is None or pay_m_raw is None:
        return None
    dep_raw = args.get("deposit_fen", 0) or 0
    dep_m_raw = args.get("deposit_maturity_months") if "deposit_maturity_months" in args else args.get("deposit_maturity_month")
    res_raw = args.get("emergency_reserve_fen", 0) or 0
    res_in_cash = args.get("reserve_included_in_cash")
    if res_in_cash is None:
        res_in_cash = args.get("emergency_included_in_cash", True)
    early_ok = bool(args.get("deposit_early_withdrawable", False))
    early_terms = args.get("early_withdrawal_terms")

    cash_d = to_decimal(cash_raw)
    dep_d = to_decimal(dep_raw)
    res_d = to_decimal(res_raw)
    pay_d = to_decimal(pay_raw)
    pay_m = to_decimal(pay_m_raw)
    if any(x is None for x in (cash_d, dep_d, res_d, pay_d, pay_m)):
        return None
    if cash_d != cash_d.to_integral_value() or dep_d != dep_d.to_integral_value() or res_d != res_d.to_integral_value() or pay_d != pay_d.to_integral_value():
        return {"error": "non_integer_fen"}

    cash = int(cash_d)
    dep = int(dep_d)
    res = int(res_d)
    pay = int(pay_d)

    dep_counted = 0
    include_dep = False
    if dep > 0:
        dep_m = to_decimal(dep_m_raw)
        if dep_m is None:
            return None
        if dep_m <= pay_m:
            include_dep = True
            dep_counted = dep
        elif early_ok:
            if not isinstance(early_terms, dict):
                return {"status": "missing", "missing_field": "early_withdrawal_terms"}
            if "net_proceeds_fen" in early_terms and early_terms["net_proceeds_fen"] is not None:
                dep_counted = int(to_decimal(early_terms["net_proceeds_fen"]))
                include_dep = True
            elif "penalty_fen" in early_terms and early_terms["penalty_fen"] is not None:
                pen = int(to_decimal(early_terms["penalty_fen"]))
                dep_counted = max(0, dep - pen)
                include_dep = True
            else:
                return {"status": "missing", "missing_field": "early_withdrawal_terms"}

    avail = cash + dep_counted
    req = pay + (res if bool(res_in_cash) else 0)
    gap = max(0, req - avail)
    surplus = max(0, avail - req)
    return {
        "status": "ok",
        "available_fen": avail,
        "required_fen": req,
        "gap_fen": gap,
        "surplus_fen": surplus,
        "include_deposit": include_dep,
    }


def recompute_portfolio_constraints_independent(args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    weights = args.get("weights")
    if not isinstance(weights, dict) or not weights:
        return None
    parsed: Dict[str, Decimal] = {}
    for k, v in weights.items():
        d = to_decimal(v)
        if d is None:
            return None
        parsed[str(k)] = d
    w_sum = sum(parsed.values(), Decimal("0"))
    min_w = min(parsed.values())
    max_w = max(parsed.values())
    eq_w = sum((v for k, v in parsed.items() if k.upper() in EQUITY_ASSET_IDS), Decimal("0"))

    s_cap = to_decimal(args.get("single_asset_cap"))
    if s_cap is None:
        s_cap = Decimal("0.35")
    e_cap = to_decimal(args.get("equity_cap"))
    if e_cap is None:
        e_cap = Decimal("0.70")
    c_lim = to_decimal(args.get("cvar_95_limit"))
    if c_lim is None:
        c_lim = Decimal("0.18")
    c_est = to_decimal(args.get("cvar_95_est")) or Decimal("0")

    tol = Decimal("1e-4")
    failed = []
    if min_w < Decimal("-1e-9"):
        failed.append("negative_weight")
    if abs(w_sum - Decimal("1")) > tol:
        failed.append("weight_sum_not_one")
    if max_w > s_cap + Decimal("1e-6"):
        failed.append("single_asset_cap_breach")
    if eq_w > e_cap + Decimal("1e-6"):
        failed.append("equity_cap_breach")
    if c_est > c_lim + Decimal("1e-6"):
        failed.append("cvar_95_breach")
    return {
        "weight_sum": float(w_sum),
        "min_w": float(min_w),
        "max_w": float(max_w),
        "equity_weight": float(eq_w),
        "failed": failed,
        "passed": len(failed) == 0,
    }


def recompute_shock_independent(args: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    pv = to_decimal(args.get("portfolio_value_fen"))
    eq_w = to_decimal(args.get("equity_weight"))
    eq_s = to_decimal(args.get("equity_shock_pct"))
    bd_w = to_decimal(args.get("bond_weight"))
    bd_s = to_decimal(args.get("bond_shock_pct"))
    me = to_decimal(args.get("monthly_expense_fen")) or Decimal("0")
    rm = to_decimal(args.get("reserve_months")) or Decimal("0")
    if any(x is None for x in (pv, eq_w, eq_s, bd_w, bd_s)):
        return None
    # Note: eq_s may be in decimal (-0.22) or percent (-22.0) depending on schema; detect carefully!
    # In backend/tools/registry.py, simulate_scenario takes decimal (e.g. -0.22); in v2_train let's check both!
    port_ret = eq_w * eq_s + bd_w * bd_s
    # If weights sum ~1 and shock magnitude > 1.5, shocks were given in percentage points (e.g. -22)
    scale = Decimal("1")
    if abs(eq_s) > Decimal("1.5") or abs(bd_s) > Decimal("1.5"):
        scale = Decimal("0.01")
    port_ret_dec = port_ret * scale
    pnl_fen = round_half_up_int(pv * port_ret_dec)
    post_val = max(0, int(pv) + pnl_fen)
    req_res = round_half_up_int(me * rm)
    net_after = post_val - req_res
    shortfall = max(0, req_res - post_val)
    return {
        "portfolio_return_dec": float(port_ret_dec),
        "portfolio_return_pct": float(port_ret_dec * Decimal("100")),
        "pnl_fen": pnl_fen,
        "post_shock_value_fen": post_val,
        "required_reserve_fen": req_res,
        "net_after_reserve_fen": net_after,
        "shortfall_fen": shortfall,
    }


# ---------------------------------------------------------------------------
# Independent FinQA & TAT-QA Evaluators (Gate 3F)
# ---------------------------------------------------------------------------

def _parse_finqa_num(tok: str) -> Optional[float]:
    s = tok.strip()
    if not s:
        return None
    if s.startswith("const_m"):
        return -float(s[7:])
    if s.startswith("const_"):
        return float(s[6:])
    pct = s.endswith("%")
    if pct:
        s = s[:-1]
    s = s.replace(",", "").replace("$", "").strip()
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    try:
        v = float(s)
        return v / 100.0 if pct else v
    except ValueError:
        return None


def _split_finqa_steps(program: str) -> List[Tuple[str, str, str]]:
    """Split 'op1(a, b), op2(#0, c)' safely respecting parentheses."""
    steps: List[Tuple[str, str, str]] = []
    cur = []
    depth = 0
    for ch in program:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(cur).strip()
            if part:
                steps.append(_parse_one_finqa_step(part))
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        steps.append(_parse_one_finqa_step(tail))
    return steps


def _parse_one_finqa_step(part: str) -> Tuple[str, str, str]:
    s = part.strip()
    m = re.match(r"^([a-zA-Z0-9_]+)\((.*)\)$", s)
    if not m:
        # Bare numeric / constant / step reference literal (common in ConvFinQA turn 0)
        if _parse_finqa_num(s) is not None or s.startswith("#"):
            return "__literal__", s, ""
        raise ValueError(f"Unparseable FinQA step: {part!r}")
    op = m.group(1).strip().lower()
    inner = m.group(2)
    # Last comma splits arg1, arg2 (table row labels can contain commas!)
    idx = inner.rfind(",")
    if idx == -1:
        return op, inner.strip(), ""
    return op, inner[:idx].strip(), inner[idx + 1 :].strip()


def _extract_table_row_numbers(table: Sequence[Sequence[Any]], label: str) -> List[float]:
    target = re.sub(r"\s+", " ", label.strip().lower())
    matched_row = None
    for row in table:
        if not row:
            continue
        head = re.sub(r"\s+", " ", str(row[0]).strip().lower())
        if head == target:
            matched_row = row
            break
    if matched_row is None:
        for row in table:
            if not row:
                continue
            head = re.sub(r"\s+", " ", str(row[0]).strip().lower())
            if target and (target in head or head in target):
                matched_row = row
                break
    if matched_row is None:
        return []
    nums = []
    for cell in matched_row[1:]:
        s = str(cell).strip()
        if not s or s in {"-", "—", "n/a", "N/A"}:
            continue
        # Handle "$ 1,234 (12%)" -> grab leading numeric token
        m = re.search(r"\(?-?\$?\s*\d[\d,]*(?:\.\d+)?\)?%?", s)
        if m:
            v = _parse_finqa_num(m.group(0).replace(" ", ""))
            if v is not None:
                nums.append(v)
    return nums


def eval_finqa_program(program: str, table: Optional[Sequence[Sequence[Any]]] = None) -> Tuple[bool, Any]:
    """Independently execute a FinQA / ConvFinQA program string."""
    if not program or not str(program).strip():
        return False, None
    try:
        steps = _split_finqa_steps(str(program))
    except Exception:
        return False, None
    results: List[Any] = []

    def resolve(arg: str) -> Optional[float]:
        a = arg.strip()
        if a.startswith("#"):
            idx = int(a[1:])
            val = results[idx]
            return float(val) if isinstance(val, (int, float)) else None
        return _parse_finqa_num(a)

    for op, a1, a2 in steps:
        if op == "__literal__":
            v1 = resolve(a1)
            if v1 is None:
                return False, None
            results.append(v1)
        elif op.startswith("table_"):
            if not table:
                return False, None
            nums = _extract_table_row_numbers(table, a1)
            if not nums:
                return False, None
            if op == "table_sum":
                results.append(sum(nums))
            elif op == "table_average":
                results.append(sum(nums) / len(nums))
            elif op == "table_max":
                results.append(max(nums))
            elif op == "table_min":
                results.append(min(nums))
            else:
                return False, None
        else:
            v1 = resolve(a1)
            v2 = resolve(a2)
            if v1 is None or v2 is None:
                return False, None
            if op == "add":
                results.append(v1 + v2)
            elif op == "subtract":
                results.append(v1 - v2)
            elif op == "multiply":
                results.append(v1 * v2)
            elif op == "divide":
                if abs(v2) < 1e-15:
                    return False, None
                results.append(v1 / v2)
            elif op == "exp":
                if abs(v2) > 100:
                    return False, None
                results.append(v1 ** v2)
            elif op == "greater":
                results.append("yes" if v1 > v2 else "no")
            else:
                return False, None
    return (True, results[-1]) if results else (False, None)


def _safe_eval_arith_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_arith_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _safe_eval_arith_ast(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Unsupported unary op")
    if isinstance(node, ast.BinOp):
        l = _safe_eval_arith_ast(node.left)
        r = _safe_eval_arith_ast(node.right)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            if abs(r) < 1e-15:
                raise ZeroDivisionError("division by zero")
            return l / r
        if isinstance(node.op, ast.Pow):
            if abs(r) > 50:
                raise ValueError("exponent too large")
            return l ** r
        raise ValueError("Unsupported binary op")
    raise ValueError(f"Unsupported AST node: {type(node)}")


def eval_tatqa_derivation_candidates(derivation: str) -> List[float]:
    """Safely evaluate a TAT-QA arithmetic derivation via Python AST under standard and accounting-negative-paren rules."""
    if not derivation or not str(derivation).strip():
        return []
    s = str(derivation).strip()
    if "=" in s:
        s = s.split("=")[0].strip()
    s = s.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    s = s.replace("−", "-").replace("–", "-").replace("—", "-").replace("×", "*").replace("÷", "/")
    # Remove currency symbols
    s = re.sub(r"[$€£¥]", "", s)
    # Remove thousands commas inside digits
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Convert accounting scale words attached to numbers into exact multipliers
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:billions?|bn)\b", r"(\1*1000000000)", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:millions?|mn)\b", r"(\1*1000000)", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*(?:thousands?)\b", r"(\1*1000)", s, flags=re.IGNORECASE)
    # Drop benign unit labels
    s = re.sub(r"\b(?:usd|rmb|eur|gbp|days|years|months|percent|bps)\b", "", s, flags=re.IGNORECASE)
    # Convert percents like `45.1 %` or `12.5%` -> `(45.1/100)`
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)

    variants = [s]
    # Accounting negative parentheses: `(1234.5)` -> `(-1234.5)`
    acct = re.sub(r"\(\s*(\d+(?:\.\d+)?)\s*\)", r"(-\1)", s)
    if acct != s:
        variants.append(acct)

    out: List[float] = []
    for expr in variants:
        clean = re.sub(r"\s+", "", expr)
        if not clean or not re.fullmatch(r"[0-9.+\-*/()]+", clean):
            continue
        try:
            val = _safe_eval_arith_ast(ast.parse(clean, mode="eval"))
            if not (math.isnan(val) or math.isinf(val)):
                out.append(val)
        except Exception:
            continue
    return out


def eval_tatqa_derivation(derivation: str) -> Tuple[bool, Optional[float]]:
    """Safely evaluate a TAT-QA arithmetic derivation expression via Python AST."""
    cands = eval_tatqa_derivation_candidates(derivation)
    return (True, cands[0]) if cands else (False, None)


def tatqa_values_match(recomputed: float, expected: Any, scale: str = "") -> bool:
    exp_d = to_decimal(expected)
    if exp_d is None:
        return False
    exp = float(exp_d)
    candidates = [recomputed]
    sc = str(scale or "").strip().lower()
    if sc == "percent":
        candidates.extend([recomputed * 100.0, recomputed / 100.0])
    elif sc == "thousand":
        candidates.extend([recomputed / 1e3, recomputed * 1e3])
    elif sc == "million":
        candidates.extend([recomputed / 1e6, recomputed * 1e6])
    elif sc == "billion":
        candidates.extend([recomputed / 1e9, recomputed * 1e9])
    for c in candidates:
        tol = max(0.02, 0.01 * abs(exp))
        if abs(c - exp) <= tol:
            return True
    return False


def finqa_page_key(filename: str) -> str:
    return re.sub(r"\.pdf.*$", ".pdf", str(filename).strip().lower())


def finqa_table_key(table: Any) -> str:
    content = json.dumps(table, ensure_ascii=False, separators=(",", ":"))
    return sha256(re.sub(r"\s+", "", content).lower().encode("utf-8")).hexdigest()


def build_raw_finqa_convfinqa_index(public_training_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load raw A02_FinQA.json & A03_ConvFinQA.zip (train.json ONLY) into an independent lookup index."""
    idx: Dict[str, Dict[str, Any]] = {}
    a02_path = public_training_dir / "A02_FinQA.json"
    if a02_path.is_file():
        rows = json.loads(a02_path.read_text(encoding="utf-8"))
        for r in rows:
            rid = str(r.get("id", ""))
            qa = r.get("qa") or {}
            idx[f"A02::{rid}"] = {
                "source_id": "A02",
                "raw_id": rid,
                "page_key": finqa_page_key(r.get("filename", "")),
                "table_key": finqa_table_key(r.get("table", [])),
                "table": r.get("table", []),
                "program": qa.get("program", ""),
                "exe_ans": qa.get("exe_ans"),
                "answer": qa.get("answer"),
                "question": qa.get("question", ""),
            }
            idx[rid] = idx[f"A02::{rid}"]

    a03_path = public_training_dir / "A03_ConvFinQA.zip"
    if a03_path.is_file():
        with ZipFile(a03_path, "r") as zf:
            rows = json.loads(zf.read("data/train.json").decode("utf-8"))
        for r in rows:
            rid = str(r.get("id", ""))
            ann = r.get("annotation") or {}
            qa = r.get("qa") or {}
            programs = ann.get("turn_program") or ([qa["program"]] if qa.get("program") else [])
            exe_answers = ann.get("exe_ans_list") or ([qa["exe_ans"]] if "exe_ans" in qa else [])
            idx[f"A03::{rid}"] = {
                "source_id": "A03",
                "raw_id": rid,
                "page_key": finqa_page_key(r.get("filename", "")),
                "table_key": finqa_table_key(r.get("table", [])),
                "table": r.get("table", []),
                "programs": programs,
                "exe_answers": exe_answers,
                "dialogue": ann.get("dialogue_break") or [],
            }
            if rid not in idx:
                idx[rid] = idx[f"A03::{rid}"]
    return idx


def build_raw_tatqa_index(public_training_dir: Path) -> Dict[str, Dict[str, Any]]:
    idx: Dict[str, Dict[str, Any]] = {}
    a04_path = public_training_dir / "A04_TAT-QA.json"
    if not a04_path.is_file():
        return idx
    docs = json.loads(a04_path.read_text(encoding="utf-8"))
    for doc in docs:
        table_uid = str((doc.get("table") or {}).get("uid", ""))
        for q in doc.get("questions") or []:
            qid = str(q.get("uid", ""))
            idx[qid] = {
                "table_uid": table_uid,
                "question": q.get("question", ""),
                "answer_type": q.get("answer_type", ""),
                "answer": q.get("answer"),
                "derivation": q.get("derivation", ""),
                "scale": q.get("scale", ""),
            }
    return idx

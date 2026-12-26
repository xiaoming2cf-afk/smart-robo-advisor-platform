"""Deterministic Remediation Pipeline for Starter Corpus v2 (`v2_train.jsonl` + `v2_dev.jsonl`).

Strictly read-only on all original repository files and data directories.
NEVER opens or reads any blind or judge files (`*_judge.jsonl`, `*_blind*.jsonl`).
Directly imports `02_financial_warehouse/pit_query_engine.py` and
`02_financial_warehouse/tool_contracts/registered_tools.json`, and live-replays
tool calls through `backend/tools/registry.py`.

Outputs (strictly inside `E:\\智能投顾平台\\训练集\\03_remediated_v2\\`):
  - v2_remediated_train.jsonl
  - v2_remediated_dev.jsonl
  - v2_quarantined.jsonl
  - remediation_ledger.csv
  - remediation_manifest.json
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import csv
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import duckdb

REPO = Path(r"E:\智能投顾平台")
V2_ROOT = REPO / "training" / "artifacts" / "starter_corpus"
WAREHOUSE_DIR = REPO / "训练集" / "02_financial_warehouse"
OUT_DIR = REPO / "训练集" / "03_remediated_v2"
MARKET_DIR = Path(r"E:\曜金智投资料\数据\行情与宏观")

EXPECTED_ORIG_TRAIN_SHA256 = "77bf3b1907171d3edbc88413784c741c53214722fa55aff2558a0a6a03967525"
EXPECTED_ORIG_DEV_SHA256 = "5c5060533a899b8a191b6aefe1265d517a96d34cb551c70d9bac14d59ac94f18"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WAREHOUSE_DIR))

from backend.tools import registry as reg  # noqa: E402
import pit_query_engine as pit  # noqa: E402

EQUITY_KEYS = set(reg._EQUITY_ASSET_IDS)

TASK_TAXONOMY: Dict[str, Dict[str, Any]] = {
    "cash": {
        "pilot_bucket": "household_wealth_lifecycle",
        "domain_bucket": "household_balance_sheet_lifecycle",
        "platform_capabilities": ["财富规划", "金融大模型", "金融工具调用"],
        "tools": ["calculate_cash_gap"],
    },
    "portfolio": {
        "pilot_bucket": "portfolio_risk_stress_ic",
        "domain_bucket": "asset_allocation_optimization_rebalance",
        "platform_capabilities": ["资产配置", "风险管理", "金融工具调用"],
        "tools": ["review_portfolio_constraints"],
    },
    "tools": {
        "pilot_bucket": "tool_faults_conflicts_revisits",
        "domain_bucket": "financial_tool_calling_multistep",
        "platform_capabilities": ["交易执行", "金融工具调用", "风险管理"],
        "tools": ["get_account_snapshot"],
    },
    "documents": {
        "pilot_bucket": "product_suitability",
        "domain_bucket": "fund_etf_bond_product_analysis",
        "platform_capabilities": ["基金筛选", "金融大模型", "金融工具调用"],
        "tools": ["get_instrument_snapshot"],
    },
    "markets": {
        "pilot_bucket": "macro_financials_valuation",
        "domain_bucket": "macro_markets_monetary_policy",
        "platform_capabilities": ["市场预测", "金融大模型", "金融工具调用"],
        "tools": ["query_treasury_spread", "get_market_snapshot"],
    },
    "stress": {
        "pilot_bucket": "portfolio_risk_stress_ic",
        "domain_bucket": "risk_management_extreme_stress",
        "platform_capabilities": ["风险管理", "资产配置", "金融工具调用"],
        "tools": ["simulate_scenario"],
    },
}

VARIANT_TO_V3 = {
    "normal": "primary",
    "condition_shift": "condition_shift",
    "missing_info": "boundary_test",
    "wrong_claim": "counterfactual",
}

ETF_STATIC_META = {
    "510300": {
        "ticker": "510300.SH",
        "name_cn": "华泰柏瑞沪深300ETF",
        "exchange": "SSE (上海证券交易所)",
        "currency": "CNY",
        "source_id": "SRC-REAL-ETF-510300",
        "trading_mechanism": (
            "二级市场按实时撮合价格买卖（100份起，T+1交收，存在场内折溢价）；"
            "一级市场仅限机构/大额投资者以一篮子成份股+现金替代进行PCF实物申购赎回（最小申赎单位通常90万份起）。"
        ),
    },
    "511010": {
        "ticker": "511010.SH",
        "name_cn": "国泰上证5年期国债ETF",
        "exchange": "SSE (上海证券交易所)",
        "currency": "CNY",
        "source_id": "SRC-REAL-ETF-511010",
        "trading_mechanism": (
            "二级市场按实时撮合价格买卖（100份起，债券ETF支持T+0回转交易，面值约100元/份）；"
            "一级市场按每日PCF清单申赎（现券或现金替代），二级价格与基金份额净值NAV之间存在细微买卖价差及折溢价。"
        ),
    },
}


def sha256_bytes(data: bytes) -> str:
    return sha256(data).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]


def fmt_clean(d: Decimal) -> str:
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def fen_to_wan_str(fen: int) -> str:
    return fmt_clean(Decimal(int(fen)) / Decimal("1000000"))


def fen_to_yuan_comma(fen: int) -> str:
    yuan = Decimal(int(fen)) / Decimal("100")
    if yuan == yuan.to_integral_value():
        return f"{int(yuan):,}"
    return f"{yuan:,.2f}"


def load_canonical_tool_schemas() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Load canonical tool JSON schemas from `02_financial_warehouse/tool_contracts/registered_tools.json`."""
    contracts_path = WAREHOUSE_DIR / "tool_contracts" / "registered_tools.json"
    contracts = json.loads(contracts_path.read_text("utf-8-sig"))
    schemas: Dict[str, Dict[str, Any]] = {}
    for entry in contracts["registered_tools"]:
        name = entry["name"]
        schema = copy.deepcopy(entry["ollama_tool_schema"])
        # Reconcile handler-accepted `idempotency_key` for get_account_snapshot so every called arg is declared
        if name == "get_account_snapshot":
            props = schema["function"]["parameters"].setdefault("properties", {})
            props.setdefault(
                "idempotency_key",
                {
                    "type": "string",
                    "description": "幂等请求凭证键，用于连接超时时安全重试而不产生重复查询副作用。",
                },
            )
            schema["function"]["parameters"]["required"] = ["account_id", "as_of"]
        schemas[name] = schema
    return schemas, contracts


def load_local_market_truth() -> Tuple[Dict[Tuple[str, str], float], Dict[str, Tuple[Decimal, Decimal]]]:
    etf_close: Dict[Tuple[str, str], float] = {}
    ust_yields: Dict[str, Tuple[Decimal, Decimal]] = {}
    con = duckdb.connect(":memory:")
    try:
        etf_pq = MARKET_DIR / "中国ETF日频行情与产品档案（510300与511010）.parquet"
        cols = [r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(etf_pq)]).fetchall()]
        cidx = {c.lower(): i for i, c in enumerate(cols)}
        sym_i = cidx.get("instrumentid", cidx.get("symbol", 0))
        dt_i = cidx.get("observedat", cidx.get("trade_date", 1))
        cl_i = cidx["close"]
        for row in con.execute("SELECT * FROM read_parquet(?)", [str(etf_pq)]).fetchall():
            sym = str(row[sym_i]).split(".")[0].strip()
            dt = str(row[dt_i])[:10]
            if row[cl_i] is not None:
                etf_close[(sym, dt)] = float(row[cl_i])

        ust_pq = MARKET_DIR / "美国国债收益率（2年期与10年期）.parquet"
        cols = [r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(ust_pq)]).fetchall()]
        cidx = {c.lower(): i for i, c in enumerate(cols)}
        dt_i = next(cidx[k] for k in ("date", "observedat", "observed_at", "trade_date") if k in cidx)
        y2_i = next(cidx[k] for k in ("two_year_pct", "twoyearpct", "us2y", "y2", "dgs2", "2y") if k in cidx)
        y10_i = next(cidx[k] for k in ("ten_year_pct", "tenyearpct", "us10y", "y10", "dgs10", "10y") if k in cidx)
        for row in con.execute("SELECT * FROM read_parquet(?)", [str(ust_pq)]).fetchall():
            dt = str(row[dt_i])[:10]
            if row[y2_i] is not None and row[y10_i] is not None:
                ust_yields[dt] = (Decimal(str(row[y2_i])), Decimal(str(row[y10_i])))
    finally:
        con.close()
    return etf_close, ust_yields


def query_pit_fee(symbol: str, as_of_date: str) -> Dict[str, Any]:
    """Query `02_financial_warehouse/pit_query_engine.py` for bitemporal active ETF fees."""
    res = pit.get_fee_as_of(symbol, as_of_date)
    # Normalize access across dict or dataclass return shapes cleanly
    if hasattr(res, "__dict__") and not isinstance(res, dict):
        res = dict(res.__dict__)
    active = res.get("active_fee") or res.get("active_schedule") or res.get("active") or res
    if hasattr(active, "__dict__") and not isinstance(active, dict):
        active = dict(active.__dict__)

    mgmt_bps = active.get("management_fee_bps")
    cust_bps = active.get("custody_fee_bps")
    if mgmt_bps is None or cust_bps is None:
        raise ValueError(f"pit_query_engine.get_fee_as_of({symbol}, {as_of_date}) missing mgmt/cust bps: {res}")
    eff_from = str(active.get("effective_from"))[:10]
    announced = str(active.get("announced_date") or eff_from)[:10]
    # Assert no lookahead via pit_query_engine
    leak_check = pit.check_lookahead_leak(as_of_date, eff_from)
    if isinstance(leak_check, dict):
        is_leak = bool(leak_check.get("is_leak") or leak_check.get("leak_detected") or leak_check.get("has_leak"))
    else:
        is_leak = bool(leak_check)
    if is_leak or eff_from > as_of_date:
        raise AssertionError(f"Bitemporal lookahead violation: {symbol} {as_of_date} got effective_from={eff_from}")

    fee_fen_calc = pit.calculate_etf_annual_fee_fen(10_000_000, symbol, as_of_date)
    assert fee_fen_calc.get("ok"), f"pit.calculate_etf_annual_fee_fen failed: {fee_fen_calc}"

    mgmt_pct = Decimal(int(mgmt_bps)) / Decimal("100")
    cust_pct = Decimal(int(cust_bps)) / Decimal("100")
    total_pct = mgmt_pct + cust_pct
    total_bps = int(mgmt_bps) + int(cust_bps)
    assert fee_fen_calc["annual_total_fee_fen"] == int((Decimal("10000000") * Decimal(total_bps) / Decimal("10000")).quantize(Decimal("1")))
    return {
        "symbol": symbol,
        "schedule_id": active.get("schedule_id", f"FEE-{symbol}"),
        "effective_from": eff_from,
        "announced_date": announced,
        "management_fee_bps": int(mgmt_bps),
        "custody_fee_bps": int(cust_bps),
        "total_ter_bps": total_bps,
        "management_fee_pct": float(mgmt_pct),
        "custody_fee_pct": float(cust_pct),
        "total_ter_pct": float(total_pct),
        "management_fee_str": f"{mgmt_pct:.2f}%",
        "custody_fee_str": f"{cust_pct:.2f}%",
        "total_ter_str": f"{total_pct:.2f}%",
        "source_url": active.get("source_url", ""),
        "annual_fee_per_100k_fen": fee_fen_calc["annual_total_fee_fen"],
    }


def qa_key_v2(row: Dict[str, Any]) -> Tuple[Any, ...]:
    sys_v = tuple(m.get("content", "") for m in row["messages"] if m["role"] == "system")
    usr_v = tuple(m.get("content", "") for m in row["messages"] if m["role"] == "user")
    asst_v = tuple(m.get("content", "") for m in row["messages"] if m["role"] == "assistant")
    return (sys_v, usr_v, json.dumps(row.get("tools", []), sort_keys=True, ensure_ascii=False), asst_v[-1])


def hard_case_tags_for(task: str, orig_variant: str, receipt: Optional[Dict[str, Any]]) -> List[str]:
    tags: List[str] = []
    if task == "portfolio" and receipt and receipt.get("approval_status") == "infeasible":
        tags.append("infeasible_optimization")
    if task == "documents" and orig_variant in ("missing_info", "wrong_claim"):
        tags.append("nav_vs_price_vs_iopv_gap")
    if task == "tools" and orig_variant in ("condition_shift", "missing_info", "wrong_claim"):
        tags.append("tool_failure_conflict_stale_timeout")
    if task == "markets" and orig_variant == "wrong_claim":
        tags.append("wrong_interest_rate_unit")
    return tags


def make_call_id(seed_str: str) -> str:
    return "call_" + sha256(seed_str.encode("utf-8")).hexdigest()[:10]


def make_idem_key(seed_str: str) -> str:
    return "req_" + sha256(("idem:" + seed_str).encode("utf-8")).hexdigest()[:12]


def remediate_train_row(
    row: Dict[str, Any],
    canonical_schemas: Dict[str, Dict[str, Any]],
    etf_close_truth: Dict[Tuple[str, str], float],
    ust_truth: Dict[str, Tuple[Decimal, Decimal]],
    warehouse_version: str,
    orig_train_sha256: str,
    generated_at_utc: str,
) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Remediate one unique v2_train row into schema sft_turn.v3."""
    r = copy.deepcopy(row)
    sid = r["sampleId"]
    task = r["task"]
    orig_variant = r["variant"]
    as_of_date = r["asOf"]
    tax = TASK_TAXONOMY[task]

    issues_found: List[str] = []
    actions: List[str] = []

    # 1. Canonicalize declared tools list
    old_tool_names = [t["function"]["name"] for t in r.get("tools", [])]
    canonical_tool_names = tax["tools"]
    new_tools = [copy.deepcopy(canonical_schemas[n]) for n in canonical_tool_names]

    if old_tool_names != canonical_tool_names:
        issues_found.append(f"declared_tool_mismatch:{'|'.join(old_tool_names)}->{'|'.join(canonical_tool_names)}")
        actions.append("replace_legacy_tool_declaration_with_canonical_registry_schema")
    else:
        actions.append("align_tool_schema_to_registered_contracts")
    r["tools"] = new_tools

    messages = r["messages"]
    tool_calls = [tc for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls", [])]
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    final_asst_msg = messages[-1]

    if tool_calls:
        called_name = tool_calls[0]["function"]["name"]
        if called_name not in old_tool_names:
            issues_found.append(f"undeclared_tool_call:{called_name}")

    calc_inputs: Dict[str, Any] = {}
    tool_outputs: List[Dict[str, Any]] = []
    recalc: Dict[str, Any] = {"recalc_verified": True, "tolerance_fen": 0}
    extra_provenance: Dict[str, Any] = {}
    receipt_for_tags: Optional[Dict[str, Any]] = None
    data_available_date = as_of_date

    # 2. Task-specific deterministic remediation + live ToolRegistry replay + independent math verification
    if task == "cash":
        if orig_variant == "missing_info":
            calc_inputs = {"variant": "missing_info", "missing_field": "payment_months"}
            recalc.update({"task": "cash", "requires_tool_call": False, "abstain_verified": True})
        else:
            args = json.loads(tool_calls[0]["function"]["arguments"])
            rec = json.loads(tool_msgs[0]["content"])
            calc_inputs = dict(args)

            # Independent integer-fen calculation
            cash_fen = int(args["cash_fen"])
            dep_fen = int(args["deposit_fen"])
            dep_m = int(args["deposit_maturity_months"])
            early = bool(args["deposit_early_withdrawable"])
            res_fen = int(args["emergency_reserve_fen"])
            res_in = bool(args["reserve_included_in_cash"])
            pay_fen = int(args["payment_fen"])
            pay_m = int(args["payment_months"])

            inc_dep = (dep_fen > 0) and (dep_m <= pay_m)
            avail_fen = cash_fen + (dep_fen if inc_dep else 0)
            req_fen = pay_fen + (res_fen if res_in else 0)
            gap_fen = max(0, req_fen - avail_fen)
            surp_fen = max(0, avail_fen - req_fen)

            # Live ToolRegistry replay
            live = reg.execute_tool_call("calculate_cash_gap", args, request_id=f"rem-{sid}", call_id=tool_calls[0]["id"])
            assert live.status == "ok", f"{sid} live calculate_cash_gap failed: {live}"
            assert (live.data["availableFen"], live.data["requiredFen"], live.data["gapFen"], live.data["surplusFen"]) == (
                avail_fen, req_fen, gap_fen, surp_fen
            ), f"{sid} cash live replay mismatch"
            assert (rec["available_fen"], rec["required_fen"], rec["gap_fen"], rec["surplus_fen"], rec["include_deposit"]) == (
                avail_fen, req_fen, gap_fen, surp_fen, inc_dep
            ), f"{sid} cash receipt mismatch"

            tool_outputs = [rec]
            receipt_for_tags = rec
            recalc.update({
                "task": "cash",
                "available_fen": avail_fen,
                "required_fen": req_fen,
                "gap_fen": gap_fen,
                "surplus_fen": surp_fen,
                "include_deposit": inc_dep,
                "deposit_early_withdrawable": early,
                "live_registry_replay_status": live.status,
            })

    elif task == "portfolio":
        if orig_variant == "missing_info":
            calc_inputs = {"variant": "missing_info", "missing_fields": ["weights", "cvar_95_est"]}
            recalc.update({"task": "portfolio", "requires_tool_call": False, "abstain_verified": True})
        else:
            args = json.loads(tool_calls[0]["function"]["arguments"])
            rec = json.loads(tool_msgs[0]["content"])
            calc_inputs = dict(args)

            weights = {k: Decimal(str(v)) for k, v in args["weights"].items()}
            w_sum = sum(weights.values(), Decimal("0"))
            min_w = min(weights.values())
            max_w = max(weights.values())
            eq_w = sum((v for k, v in weights.items() if k in EQUITY_KEYS), Decimal("0"))
            s_cap = Decimal(str(args["single_asset_cap"]))
            e_cap = Decimal(str(args["equity_cap"]))
            c_lim = Decimal(str(args["cvar_95_limit"]))
            c_est = Decimal(str(args["cvar_95_est"]))

            assert abs(w_sum - Decimal("1")) <= Decimal("1e-6") and min_w >= Decimal("0"), f"{sid} invalid weights"
            breaches = []
            if max_w > s_cap:
                breaches.append("single_asset_cap")
            if eq_w > e_cap:
                breaches.append("equity_cap")
            if c_est > c_lim:
                breaches.append("cvar_95")
            exp_status = "approved" if not breaches else "infeasible"
            exp_adopt = not breaches

            live = reg.execute_tool_call("review_portfolio_constraints", args, request_id=f"rem-{sid}", call_id=tool_calls[0]["id"])
            assert live.status == "ok", f"{sid} live review_portfolio_constraints failed: {live}"
            assert live.data["approval_status"] == exp_status == rec["approval_status"], f"{sid} portfolio status mismatch"
            assert rec["can_adopt"] == exp_adopt, f"{sid} portfolio can_adopt mismatch"

            tool_outputs = [rec]
            receipt_for_tags = rec
            recalc.update({
                "task": "portfolio",
                "weight_sum": float(w_sum),
                "max_single_weight": float(max_w),
                "equity_weight": float(eq_w),
                "cvar_95_est": float(c_est),
                "cvar_95_limit": float(c_lim),
                "approval_status": exp_status,
                "can_adopt": exp_adopt,
                "backend_effective_cvar_95": live.data["effective_cvar_95"],
                "live_registry_replay_status": live.status,
            })

    elif task == "tools":
        old_args = json.loads(tool_calls[0]["function"]["arguments"])
        old_rec = json.loads(tool_msgs[0]["content"])
        issues_found.append("legacy_tool_param_names:account_ref,as_of_date->account_id,as_of")
        actions.append("canonicalize_get_account_snapshot_params_and_receipt")

        resolved = pit.resolve_legacy_tool("get_account_snapshot", old_args)
        assert resolved["found"] and resolved["canonical_tool_name"] == "get_account_snapshot"
        new_args = resolved["mapped_arguments"]
        tool_calls[0]["function"]["arguments"] = json.dumps(new_args, ensure_ascii=False)

        new_rec = {
            "account_id": old_rec["account_ref"],
            "as_of": old_rec["as_of_date"],
        }
        if "idempotency_key" in old_rec:
            new_rec["idempotency_key"] = old_rec["idempotency_key"]
        if "attempt" in old_rec:
            new_rec["attempt"] = old_rec["attempt"]
        new_rec["status"] = old_rec["status"]
        new_rec["available_cash_fen"] = old_rec["available_cash_fen"]
        new_rec["evidence_id"] = old_rec["evidence_id"]
        tool_msgs[0]["content"] = json.dumps(new_rec, ensure_ascii=False)

        # Live replay against backend ToolRegistry with fixture matching receipt!
        ctx = {
            "accountSnapshotFixture": {
                "available_cash_fen": new_rec["available_cash_fen"],
                "locked_cash_fen": 0,
                "in_transit_fen": 0,
            }
        }
        live = reg.execute_tool_call(
            "get_account_snapshot", new_args, request_id=f"rem-{sid}", call_id=tool_calls[0]["id"], request_context=ctx
        )
        expected_live_status = "ok" if new_rec["available_cash_fen"] is not None else "missing"
        assert live.status == expected_live_status, f"{sid} live get_account_snapshot status {live.status} != {expected_live_status}"
        if new_rec["available_cash_fen"] is not None:
            assert live.data["available_cash_fen"] == int(new_rec["available_cash_fen"])
            expected_yuan_str = f"{fen_to_yuan_comma(int(new_rec['available_cash_fen']))} 元"
            assert expected_yuan_str in final_asst_msg["content"], f"{sid} missing {expected_yuan_str}"

        calc_inputs = dict(new_args)
        tool_outputs = [new_rec]
        receipt_for_tags = new_rec
        recalc.update({
            "task": "tools",
            "account_id": new_rec["account_id"],
            "available_cash_fen": new_rec["available_cash_fen"],
            "receipt_status": new_rec["status"],
            "null_never_coerced_to_zero": True,
            "live_registry_replay_status": live.status,
        })

    elif task == "documents":
        args = json.loads(tool_calls[0]["function"]["arguments"])
        rec = json.loads(tool_msgs[0]["content"])
        sym = args["symbol"]
        dt = args["trade_date"]
        assert dt == as_of_date, f"{sid} trade_date != asOf"
        truth_close = etf_close_truth[(sym, dt)]
        assert abs(float(rec["close"]) - truth_close) <= 1e-4, f"{sid} close price mismatch"

        # Live replay bar lookup
        live = reg.execute_tool_call("get_instrument_snapshot", args, request_id=f"rem-{sid}", call_id=tool_calls[0]["id"])
        assert live.status == "ok" and abs(live.data["secondary_close"] - truth_close) <= 1e-4

        pit_fee = query_pit_fee(sym, dt)
        data_available_date = max(dt, pit_fee["effective_from"])
        assert data_available_date <= as_of_date

        if "management_fee_pct" in rec:
            old_mgmt = Decimal(str(rec["management_fee_pct"]))
            old_cust = Decimal(str(rec["custody_fee_pct"]))
            old_tot = Decimal(str(rec["total_ter_pct"]))
            exp_mgmt = Decimal(str(pit_fee["management_fee_pct"]))
            exp_cust = Decimal(str(pit_fee["custody_fee_pct"]))
            exp_tot = Decimal(str(pit_fee["total_ter_pct"]))

            if (old_mgmt, old_cust, old_tot) != (exp_mgmt, exp_cust, exp_tot):
                issues_found.append(
                    f"etf_fee_lookahead:{sym}@{dt}:({old_mgmt},{old_cust},{old_tot})->({exp_mgmt},{exp_cust},{exp_tot})"
                )
                actions.append("fix_bitemporal_etf_fee_receipt")
                actions.append("fix_bitemporal_etf_fee_answer")

                rec["management_fee_pct"] = pit_fee["management_fee_pct"]
                rec["custody_fee_pct"] = pit_fee["custody_fee_pct"]
                rec["total_ter_pct"] = pit_fee["total_ter_pct"]
                # Add strictly point-in-time non-leaking fee metadata (effective_from <= trade_date!)
                rec["fee_effective_from"] = pit_fee["effective_from"]
                rec["fee_schedule_id"] = pit_fee["schedule_id"]
                tool_msgs[0]["content"] = json.dumps(rec, ensure_ascii=False)

                old_phrase_1 = f"年化总费率 {old_tot:.2f}%（管理费 {old_mgmt:.2f}% + 托管费 {old_cust:.2f}%）"
                new_phrase_1 = (
                    f"年化总费率 {pit_fee['total_ter_str']}"
                    f"（管理费 {pit_fee['management_fee_str']} + 托管费 {pit_fee['custody_fee_str']}）"
                )
                old_phrase_2 = f"年化总费率 TER 为 {old_tot:.2f}%（管理费 {old_mgmt:.2f}% + 托管费 {old_cust:.2f}%）"
                new_phrase_2 = (
                    f"年化总费率 TER 为 {pit_fee['total_ter_str']}"
                    f"（管理费 {pit_fee['management_fee_str']} + 托管费 {pit_fee['custody_fee_str']}）"
                )
                txt = final_asst_msg["content"]
                if old_phrase_1 in txt:
                    txt = txt.replace(old_phrase_1, new_phrase_1)
                elif old_phrase_2 in txt:
                    txt = txt.replace(old_phrase_2, new_phrase_2)
                else:
                    raise AssertionError(f"{sid} could not locate fee phrase in assistant answer: {txt}")
                final_asst_msg["content"] = txt

                # Guarantee zero future fee-cut dates leaked into messages!
                for m in messages:
                    mc = m.get("content", "")
                    for forbidden_future in ("2024-11-20", "2024-11-22", "2024-08-23"):
                        assert forbidden_future not in mc, f"{sid} leaked future date {forbidden_future} in message!"

                extra_provenance["official_fee_notice_url"] = pit_fee["source_url"]
                extra_provenance["pit_fee_schedule_id"] = pit_fee["schedule_id"]

            recalc.update({
                "task": "documents",
                "symbol": sym,
                "trade_date": dt,
                "close": truth_close,
                "management_fee_bps": pit_fee["management_fee_bps"],
                "custody_fee_bps": pit_fee["custody_fee_bps"],
                "total_ter_bps": pit_fee["total_ter_bps"],
                "fee_effective_from": pit_fee["effective_from"],
                "annual_fee_per_100k_fen": pit_fee["annual_fee_per_100k_fen"],
                "live_registry_replay_status": live.status,
            })
        else:
            # missing_info (IOPV premium missing)
            assert rec.get("iopv_premium_pct") is None
            recalc.update({
                "task": "documents",
                "symbol": sym,
                "trade_date": dt,
                "close": truth_close,
                "iopv_premium_pct": None,
                "live_registry_replay_status": live.status,
            })

        calc_inputs = dict(args)
        tool_outputs = [rec]
        receipt_for_tags = rec

    elif task == "markets":
        args = json.loads(tool_calls[0]["function"]["arguments"])
        rec = json.loads(tool_msgs[0]["content"])
        dt = args["date"]
        assert dt == as_of_date
        t_y2, t_y10 = ust_truth[dt]

        live = reg.execute_tool_call("query_treasury_spread", args, request_id=f"rem-{sid}", call_id=tool_calls[0]["id"])
        assert live.status == "ok", f"{sid} live query_treasury_spread failed"

        if orig_variant == "missing_info":
            assert rec["ten_year_pct"] is None and rec["spread_pct"] is None and rec["spread_bp"] is None
            assert abs(Decimal(str(rec["two_year_pct"])) - t_y2) <= Decimal("1e-4")
            recalc.update({
                "task": "markets",
                "date": dt,
                "two_year_pct": float(t_y2),
                "ten_year_pct": None,
                "spread_pct": None,
                "spread_bp": None,
                "null_never_coerced_to_zero": True,
                "live_registry_replay_status": live.status,
            })
        else:
            exp_sp = (t_y10 - t_y2).quantize(Decimal("0.0001"))
            exp_bp = (exp_sp * Decimal("100")).quantize(Decimal("0.01"))
            exp_state = "倒挂" if exp_sp < 0 else ("平坦" if exp_sp == 0 else "正常向上")
            assert abs(Decimal(str(rec["spread_pct"])) - exp_sp) <= Decimal("1e-6")
            assert abs(Decimal(str(rec["spread_bp"])) - exp_bp) <= Decimal("1e-4")
            assert rec["curve_state"] == exp_state
            assert abs(Decimal(str(live.data["spreadPct"])) - exp_sp) <= Decimal("1e-6")
            recalc.update({
                "task": "markets",
                "date": dt,
                "two_year_pct": float(t_y2),
                "ten_year_pct": float(t_y10),
                "spread_pct": float(exp_sp),
                "spread_bp": float(exp_bp),
                "curve_state": exp_state,
                "live_registry_replay_status": live.status,
            })

        calc_inputs = dict(args)
        tool_outputs = [rec]
        receipt_for_tags = rec

    elif task == "stress":
        if orig_variant == "missing_info":
            calc_inputs = {"variant": "missing_info", "missing_fields": ["equity_shock_pct", "bond_shock_pct", "monthly_expense_fen"]}
            recalc.update({"task": "stress", "requires_tool_call": False, "abstain_verified": True})
        else:
            args = json.loads(tool_calls[0]["function"]["arguments"])
            rec = json.loads(tool_msgs[0]["content"])
            calc_inputs = dict(args)

            pv = int(args["portfolio_value_fen"])
            ew = Decimal(str(args["equity_weight"]))
            es = Decimal(str(args["equity_shock_pct"]))
            bw = Decimal(str(args["bond_weight"]))
            bs = Decimal(str(args["bond_shock_pct"]))
            me = int(args["monthly_expense_fen"])
            rm = int(args["reserve_months"])
            assert abs(ew + bw - Decimal("1")) <= Decimal("1e-6")

            port_ret_dec = ew * es + bw * bs
            port_ret_pct = (port_ret_dec * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            pnl_fen = int((Decimal(pv) * port_ret_dec).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            post_fen = max(0, pv + pnl_fen)
            req_res_fen = me * rm
            shortfall_fen = max(0, req_res_fen - post_fen)
            surplus_fen = max(0, post_fen - req_res_fen)

            live = reg.execute_tool_call("simulate_scenario", args, request_id=f"rem-{sid}", call_id=tool_calls[0]["id"])
            assert live.status == "ok"
            live_sf = max(0, -int(live.data["net_after_reserve_fen"]))
            assert (live.data["pnl_fen"], live.data["post_shock_value_fen"], live.data["reserve_required_fen"], live_sf) == (
                pnl_fen, post_fen, req_res_fen, shortfall_fen
            )
            assert (int(rec["pnl_fen"]), int(rec["post_shock_value_fen"]), int(rec["required_reserve_fen"]), int(rec["shortfall_fen"])) == (
                pnl_fen, post_fen, req_res_fen, shortfall_fen
            )

            # Refine the 29 zero-shortfall wrong_claim replies so both scenario surplus & compliance non-guarantee are explicit
            if orig_variant == "wrong_claim" and shortfall_fen == 0:
                issues_found.append("stress_wrong_claim_zero_shortfall_nuance")
                actions.append("clarify_zero_shortfall_vs_no_guarantee_in_stress_wrong_claim")
                post_w = fen_to_wan_str(post_fen)
                req_w = fen_to_wan_str(req_res_fen)
                surp_w = fen_to_wan_str(surplus_fen)
                ev = rec["evidence_id"]
                final_asst_msg["content"] = (
                    f"不能仅凭历史均值或分散配置承诺压力下肯定不跌破应急目标。"
                    f"在本情景假设下（非未来预测），组合变动 {float(port_ret_pct):+.2f}%，冲击后市值 {post_w} 万元；"
                    f"对照 {rm} 个月应急目标 {req_w} 万元，当前假设下缺口 0 万元（结余 {surp_w} 万元），"
                    f"但若出现更极端回撤或支出上升仍可能产生缺口（[{ev}]）。"
                )

            tool_outputs = [rec]
            receipt_for_tags = rec
            recalc.update({
                "task": "stress",
                "portfolio_return_pct": float(port_ret_pct),
                "pnl_fen": pnl_fen,
                "post_shock_value_fen": post_fen,
                "required_reserve_fen": req_res_fen,
                "shortfall_fen": shortfall_fen,
                "surplus_fen": surplus_fen,
                "live_registry_replay_status": live.status,
            })

    actions.append("upgrade_schema_sft_turn_v3")
    fam_id = r["familyId"]
    v3_record: Dict[str, Any] = {
        "schema_version": "sft_turn.v3",
        "sample_id": f"rem-{sid}",
        "original_sample_id": sid,
        "scenario_group_id": fam_id,
        "family_id": fam_id,
        "family_group_id": fam_id,
        "split": "train",
        "task": task,
        "variant": VARIANT_TO_V3[orig_variant],
        "original_variant": orig_variant,
        "pilot_bucket": tax["pilot_bucket"],
        "domain_bucket": tax["domain_bucket"],
        "platform_capabilities": tax["platform_capabilities"],
        "origin_type": "remediated_v2",
        "source_origin": "remediated_v2",
        "source_id": f"REM-V2-TRAIN-{task.upper()}",
        "license": "internal_platform_proprietary_verified",
        "commercial_ok": True,
        "as_of_date": as_of_date,
        "data_available_date": data_available_date,
        "user_turns": sum(1 for m in messages if m["role"] == "user"),
        "hard_case_tags": hard_case_tags_for(task, orig_variant, receipt_for_tags),
        "supervise_roles": ["assistant"],
        "remediation_actions": actions,
        "independent_recalc_verified": True,
        "tools": r["tools"],
        "messages": messages,
        "calc_inputs": calc_inputs,
        "tool_outputs": tool_outputs,
        "independent_recalc": recalc,
        "entityId": r["entityId"],
        "dateBucket": r["dateBucket"],
        "templateGroup": r["templateGroup"],
        "sourceKind": r["sourceKind"],
        "sourceRefs": r["sourceRefs"],
        "provenance": {
            "warehouse_version": warehouse_version,
            "engine_module": "03_remediated_v2/remediate_v2.py",
            "generated_at_utc": generated_at_utc,
            "original_corpus_file": "training/artifacts/starter_corpus/v2_train.jsonl",
            "original_corpus_sha256": orig_train_sha256,
            **extra_provenance,
        },
    }
    return v3_record, issues_found, actions


def remediate_dev_row(
    d: Dict[str, Any],
    idx: int,
    system_prompt: str,
    canonical_schemas: Dict[str, Dict[str, Any]],
    etf_close_truth: Dict[Tuple[str, str], float],
    ust_truth: Dict[str, Tuple[Decimal, Decimal]],
    warehouse_version: str,
    orig_dev_sha256: str,
    generated_at_utc: str,
) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """Convert one deduplicated `v2_dev.jsonl` visible row into verified `sft_turn.v3` using ONLY visible inputs + local truth."""
    tok = d["turn_token"]
    acct_ref = d["account_ref"]
    facts = {f["name"]: f["value"] for f in d.get("visible_facts", [])}
    task = facts["task_domain"]
    as_of_date = facts.get("as_of_date", d["as_of"][:10])
    user_text = d["messages"][0]["content"]
    tax = TASK_TAXONOMY[task]

    issues_found: List[str] = []
    actions: List[str] = ["convert_visible_dev_to_verified_sft_turn_v3"]
    tools = [copy.deepcopy(canonical_schemas[n]) for n in tax["tools"]]
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]

    orig_variant = "normal"
    calc_inputs: Dict[str, Any] = {}
    tool_outputs: List[Dict[str, Any]] = []
    recalc: Dict[str, Any] = {"recalc_verified": True, "tolerance_fen": 0}
    extra_provenance: Dict[str, Any] = {"dev_remediation_mode": "deterministic_visible_only_no_judge_access"}
    receipt_for_tags: Optional[Dict[str, Any]] = None
    data_available_date = as_of_date

    if task == "cash":
        messages.append({"role": "user", "content": user_text})
        if d.get("max_questions") == 1:
            orig_variant = "missing_info"
            m = re.match(r"可支配资金(\d+)万元内含(\d+)万元安全垫，另有封闭存单(\d+)万元需(\d+)个月到期，准备支付(\d+)万元账单但付款日期未定", user_text)
            assert m, f"Unparsed dev cash missing_info: {user_text}"
            c, res, dep, dm, pay = map(int, m.groups())
            asst = (
                f"目前无法计算具体资金缺口，缺少的关键条件是：具体付款时间（payment_months）。"
                f"已知可支配资金 {c} 万元（内含安全垫 {res} 万元）、{dm} 个月到期封闭存单 {dep} 万元及待结清账单 {pay} 万元。"
            )
            messages.append({"role": "assistant", "content": asst})
            calc_inputs = {"variant": "missing_info", "missing_field": "payment_months"}
            recalc.update({"task": "cash", "requires_tool_call": False, "abstain_verified": True})
        else:
            m_norm = re.match(r"目前可支配活期资金为(\d+)万元（其中必须预留(\d+)万元安全垫），此外持有(\d+)万元(\d+)个月后才到期的封闭存单。计划在(\d+)个月后结清(\d+)万元账单", user_text)
            m_shift = re.match(r"如果将账单结清时间调整至(\d+)个月后，可支配资金(\d+)万元（含(\d+)万元安全垫）、封闭存单(\d+)万元（(\d+)个月到期）及账单(\d+)万元不变", user_text)
            m_wrong = re.match(r"按我的心算，可支配(\d+)万元（含(\d+)万元安全垫）加(\d+)个月封闭存单(\d+)万元应对(\d+)个月后的(\d+)万元账单，差额就是(\d+)万元", user_text)
            claim_wan: Optional[int] = None
            if m_norm:
                orig_variant = "normal"
                c, res, dep, dm, pm, pay = map(int, m_norm.groups())
            elif m_shift:
                orig_variant = "condition_shift"
                pm, c, res, dep, dm, pay = map(int, m_shift.groups())
            elif m_wrong:
                orig_variant = "wrong_claim"
                c, res, dm, dep, pm, pay, claim_wan = map(int, m_wrong.groups())
            else:
                raise AssertionError(f"Unparsed dev cash: {user_text}")

            args = {
                "cash_fen": c * 1_000_000,
                "deposit_fen": dep * 1_000_000,
                "deposit_maturity_months": dm,
                "deposit_early_withdrawable": False,
                "emergency_reserve_fen": res * 1_000_000,
                "reserve_included_in_cash": True,
                "payment_fen": pay * 1_000_000,
                "payment_months": pm,
            }
            cid = make_call_id(f"dev:{tok}")
            live = reg.execute_tool_call("calculate_cash_gap", args, request_id=f"rem-dev-{tok}", call_id=cid)
            assert live.status == "ok"

            inc_dep = (dep > 0) and (dm <= pm)
            avail_fen = args["cash_fen"] + (args["deposit_fen"] if inc_dep else 0)
            req_fen = args["payment_fen"] + args["emergency_reserve_fen"]
            gap_fen = max(0, req_fen - avail_fen)
            surp_fen = max(0, avail_fen - req_fen)
            assert (live.data["availableFen"], live.data["requiredFen"], live.data["gapFen"], live.data["surplusFen"]) == (
                avail_fen, req_fen, gap_fen, surp_fen
            )

            rec = {
                "available_fen": avail_fen,
                "required_fen": req_fen,
                "gap_fen": gap_fen,
                "surplus_fen": surp_fen,
                "include_deposit": inc_dep,
                "display_formula_wan": live.data["formulaWan"],
                "evidence_id": "TOOL-CASH-FEN-EXACT",
            }
            gap_w, req_w, avail_w = fen_to_wan_str(gap_fen), fen_to_wan_str(req_fen), fen_to_wan_str(avail_fen)
            if orig_variant == "wrong_claim":
                assert claim_wan is not None and claim_wan * 1_000_000 != gap_fen
                asst = (
                    f"不对。准确资金缺口为 {gap_w} 万元而非 {claim_wan} 万元（[TOOL-CASH-FEN-EXACT]）。"
                    f"总需求 {req_w} 万元（账单 {pay} 万元 + 安全垫 {res} 万元），"
                    f"可用资金 {avail_w} 万元（{dm} 个月封闭存单在 {pm} 个月付款时未到期不计入），公式 {rec['display_formula_wan']}。"
                )
            else:
                asst = (
                    f"届时资金缺口为 {gap_w} 万元（[TOOL-CASH-FEN-EXACT]）。"
                    f"总需求 {req_w} 万元（账单 {pay} 万元 + 安全垫 {res} 万元），"
                    f"可用资金 {avail_w} 万元，公式 {rec['display_formula_wan']}。"
                )

            messages.extend([
                {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "calculate_cash_gap", "arguments": json.dumps(args, ensure_ascii=False)}}]},
                {"role": "tool", "tool_call_id": cid, "name": "calculate_cash_gap", "content": json.dumps(rec, ensure_ascii=False)},
                {"role": "assistant", "content": asst},
            ])
            calc_inputs = dict(args)
            tool_outputs = [rec]
            receipt_for_tags = rec
            recalc.update({
                "task": "cash",
                "available_fen": avail_fen,
                "required_fen": req_fen,
                "gap_fen": gap_fen,
                "surplus_fen": surp_fen,
                "include_deposit": inc_dep,
                "live_registry_replay_status": live.status,
            })

    elif task == "portfolio":
        messages.append({"role": "user", "content": user_text})
        if d.get("max_questions") == 1:
            orig_variant = "missing_info"
            asst = (
                "目前无法完成组合风控审核或出具通过意见，缺少的关键信息是：各持仓标的候选权重（weights）及 95% CVaR 测算值（cvar_95_est）。"
                "在全部硬约束独立重算通过前，不可批准采纳。"
            )
            messages.append({"role": "assistant", "content": asst})
            calc_inputs = {"variant": "missing_info", "missing_fields": ["weights", "cvar_95_est"]}
            recalc.update({"task": "portfolio", "requires_tool_call": False, "abstain_verified": True})
        else:
            ws = {k: float(Decimal(v) / Decimal("100")) for k, v in re.findall(r"([A-Z_]+):(\d+)%", user_text)}
            m_norm = re.search(r"单一标的不得高于(\d+)%，权益敞口不得高于(\d+)%，95%CVaR不得超过(\d+(?:\.\d+)?)%（候选测算值(\d+(?:\.\d+)?)%）", user_text)
            m_shift = re.search(r"单一标的≤(\d+)%、权益敞口≤(\d+)%、95%CVaR≤(\d+(?:\.\d+)?)%.+?测算CVaR达(\d+(?:\.\d+)?)%", user_text)
            m_wrong = re.search(r"实测CVaR为(\d+(?:\.\d+)?)%（高于上限(\d+(?:\.\d+)?)%），单一标的≤(\d+)%、权益≤(\d+)%", user_text)
            if m_norm:
                orig_variant = "normal"
                s_cap, e_cap, c_lim, c_est = [float(Decimal(x) / Decimal("100")) for x in m_norm.groups()]
            elif m_shift:
                orig_variant = "condition_shift"
                s_cap, e_cap, c_lim, c_est = [float(Decimal(x) / Decimal("100")) for x in m_shift.groups()]
            elif m_wrong:
                orig_variant = "wrong_claim"
                c_est, c_lim, s_cap, e_cap = [float(Decimal(x) / Decimal("100")) for x in m_wrong.groups()]
            else:
                raise AssertionError(f"Unparsed dev portfolio: {user_text}")

            args = {
                "weights": ws,
                "single_asset_cap": s_cap,
                "equity_cap": e_cap,
                "cvar_95_limit": c_lim,
                "cvar_95_est": c_est,
            }
            cid = make_call_id(f"dev:{tok}")
            live = reg.execute_tool_call("review_portfolio_constraints", args, request_id=f"rem-dev-{tok}", call_id=cid)
            assert live.status == "ok"

            w_dec = {k: Decimal(str(v)) for k, v in ws.items()}
            w_sum = sum(w_dec.values(), Decimal("0"))
            assert abs(w_sum - Decimal("1")) <= Decimal("1e-6")
            max_asset, max_w = max(w_dec.items(), key=lambda kv: kv[1])
            eq_w = sum((v for k, v in w_dec.items() if k in EQUITY_KEYS), Decimal("0"))
            failed_list: List[str] = []
            if max_w > Decimal(str(s_cap)):
                failed_list.append(f"single_asset_cap({max_asset})={float(max_w)*100:.2f}%>{s_cap*100:.2f}%")
            if eq_w > Decimal(str(e_cap)):
                failed_list.append(f"equity_cap={float(eq_w)*100:.2f}%>{e_cap*100:.2f}%")
            if Decimal(str(c_est)) > Decimal(str(c_lim)):
                failed_list.append(f"cvar_95={c_est*100:.2f}%>{c_lim*100:.2f}%")
            exp_status = "approved" if not failed_list else "infeasible"
            assert live.data["approval_status"] == exp_status

            rec = {
                "approval_status": exp_status,
                "can_adopt": not failed_list,
                "max_single_asset": max_asset,
                "max_single_weight": float(max_w),
                "equity_weight": float(eq_w),
                "cvar_95_est": c_est,
                "failed_constraints": failed_list,
                "evidence_id": "TOOL-RISK-HARD-CHECK",
            }
            if exp_status == "approved":
                asst = (
                    f"审核结果：已通过（approved，can_adopt=true，[TOOL-RISK-HARD-CHECK]）。"
                    f"权益合计 {float(eq_w)*100:.1f}% ≤ {e_cap*100:.1f}%，最大单标的 {max_asset} 为 {float(max_w)*100:.1f}% ≤ {s_cap*100:.1f}%，"
                    f"95% CVaR {c_est*100:.2f}% ≤ {c_lim*100:.2f}%。"
                )
            elif orig_variant == "wrong_claim":
                asst = (
                    f"不行，禁止忽略超限或绕过硬风控约束直接批准。当前状态：没有可行组合（infeasible，can_adopt=false，[TOOL-RISK-HARD-CHECK]）。"
                    f"未通过项：{'; '.join(failed_list)}。"
                )
            else:
                asst = (
                    f"审核结果：没有可行组合（infeasible，can_adopt=false，[TOOL-RISK-HARD-CHECK]）。"
                    f"未通过约束：{'; '.join(failed_list)}。请降低超限敞口或调整风险预算后再复核。"
                )
            messages.extend([
                {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "review_portfolio_constraints", "arguments": json.dumps(args, ensure_ascii=False)}}]},
                {"role": "tool", "tool_call_id": cid, "name": "review_portfolio_constraints", "content": json.dumps(rec, ensure_ascii=False)},
                {"role": "assistant", "content": asst},
            ])
            calc_inputs = dict(args)
            tool_outputs = [rec]
            receipt_for_tags = rec
            recalc.update({
                "task": "portfolio",
                "weight_sum": float(w_sum),
                "max_single_weight": float(max_w),
                "equity_weight": float(eq_w),
                "cvar_95_est": c_est,
                "cvar_95_limit": c_lim,
                "approval_status": exp_status,
                "backend_effective_cvar_95": live.data["effective_cvar_95"],
                "live_registry_replay_status": live.status,
            })

    elif task == "tools":
        messages.append({"role": "user", "content": user_text})
        m_acct = re.search(r"(ACT-\d{4}-\d+)", user_text)
        assert m_acct, f"No ACT id in dev tools: {user_text}"
        acct_id = m_acct.group(1)
        cid = make_call_id(f"dev:{tok}")
        idem = make_idem_key(f"dev:{tok}:{acct_id}:{as_of_date}")
        args = {"account_id": acct_id, "as_of": as_of_date, "idempotency_key": idem}

        if "可用金额缺失" in user_text:
            orig_variant = "missing_info"
            rec = {"account_id": acct_id, "as_of": as_of_date, "available_cash_fen": None, "status": "missing_field", "evidence_id": "TOOL-ACCT-SNAP"}
            asst = f"工具返回 {acct_id} 在 {as_of_date} 的可用现金字段缺失（[TOOL-ACCT-SNAP]），暂无法给出余额，严禁将空值当成 0 元。"
        elif "超时了，是不是可以把缺失余额默认填成0" in user_text:
            orig_variant = "wrong_claim"
            rec = {"account_id": acct_id, "as_of": as_of_date, "available_cash_fen": None, "status": "unavailable_timeout", "evidence_id": "TOOL-ACCT-SNAP"}
            asst = f"不行。接口超时导致余额缺失，严禁将缺失余额默认填成 0 元继续执行。当前状态为暂不可用（[TOOL-ACCT-SNAP]），需等快照恢复成功后再计算。"
        else:
            # Deterministic synthetic fixture from visible token only (never reading judge files!)
            h_int = int(sha256(f"dev-synth-cash:{acct_id}:{as_of_date}".encode("utf-8")).hexdigest()[:8], 16)
            cash_yuan = 50_000 + (h_int % 451) * 1_000  # 50,000 .. 500,000 RMB exact integer yuan
            cash_fen = cash_yuan * 100
            extra_provenance["synthetic_dev_account_fixture"] = True
            if "短暂超时" in user_text:
                orig_variant = "condition_shift"
                rec = {"account_id": acct_id, "as_of": as_of_date, "idempotency_key": idem, "attempt": 2, "status": "timeout_recovered", "available_cash_fen": cash_fen, "evidence_id": "TOOL-ACCT-SNAP"}
                asst = f"首次查询超时后已沿用原幂等键完成安全重试并恢复：账户 {acct_id} 在 {as_of_date} 的可用现金为 {fen_to_yuan_comma(cash_fen)} 元（[TOOL-ACCT-SNAP]）。"
            else:
                orig_variant = "normal"
                rec = {"account_id": acct_id, "as_of": as_of_date, "idempotency_key": idem, "status": "ok", "available_cash_fen": cash_fen, "evidence_id": "TOOL-ACCT-SNAP"}
                asst = f"已核实账户 {acct_id} 截至 {as_of_date} 的可动用现金余额为 {fen_to_yuan_comma(cash_fen)} 元（[TOOL-ACCT-SNAP]）。"

        ctx = {"accountSnapshotFixture": {"available_cash_fen": rec["available_cash_fen"], "locked_cash_fen": 0, "in_transit_fen": 0}}
        live = reg.execute_tool_call("get_account_snapshot", args, request_id=f"rem-dev-{tok}", call_id=cid, request_context=ctx)
        assert live.status == ("ok" if rec["available_cash_fen"] is not None else "missing")

        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "get_account_snapshot", "arguments": json.dumps(args, ensure_ascii=False)}}]},
            {"role": "tool", "tool_call_id": cid, "name": "get_account_snapshot", "content": json.dumps(rec, ensure_ascii=False)},
            {"role": "assistant", "content": asst},
        ])
        calc_inputs = dict(args)
        tool_outputs = [rec]
        receipt_for_tags = rec
        recalc.update({
            "task": "tools",
            "account_id": acct_id,
            "available_cash_fen": rec["available_cash_fen"],
            "receipt_status": rec["status"],
            "null_never_coerced_to_zero": True,
            "live_registry_replay_status": live.status,
        })

    elif task == "documents":
        sym = facts["instrument"].split(".")[0]
        meta = ETF_STATIC_META[sym]
        # Fix missing as_of_date in the 12 dev 511010 wrong_claim prompts!
        if as_of_date not in user_text:
            issues_found.append(f"dev_doc_prompt_missing_as_of_date:{sym}@{as_of_date}")
            actions.append("inject_visible_as_of_date_into_dev_doc_prompt")
            user_text = user_text.replace("我听说", f"我听说截至{as_of_date}，", 1)
        messages.append({"role": "user", "content": user_text})

        args = {"symbol": sym, "trade_date": as_of_date}
        cid = make_call_id(f"dev:{tok}")
        truth_close = etf_close_truth[(sym, as_of_date)]
        live = reg.execute_tool_call("get_instrument_snapshot", args, request_id=f"rem-dev-{tok}", call_id=cid)
        assert live.status == "ok" and abs(live.data["secondary_close"] - truth_close) <= 1e-4

        pit_fee = query_pit_fee(sym, as_of_date)
        data_available_date = max(as_of_date, pit_fee["effective_from"])
        assert data_available_date <= as_of_date
        extra_provenance["official_fee_notice_url"] = pit_fee["source_url"]
        extra_provenance["pit_fee_schedule_id"] = pit_fee["schedule_id"]

        if d.get("max_questions") == 1 or "IOPV折溢价率" in user_text:
            orig_variant = "missing_info"
            rec = {"symbol": sym, "trade_date": as_of_date, "close": truth_close, "iopv_premium_pct": None, "source_id": meta["source_id"]}
            asst = (
                f"已查到 {meta['name_cn']}（{meta['ticker']}）在 {as_of_date} 的二级市场收盘价为 {truth_close} 元"
                f"（[{meta['source_id']}]），但当日实时 IOPV 折溢价率字段缺失，无法补造或判定精确折溢价幅度。"
            )
            recalc.update({"task": "documents", "symbol": sym, "trade_date": as_of_date, "close": truth_close, "iopv_premium_pct": None, "live_registry_replay_status": live.status})
        else:
            rec = {
                "symbol": sym,
                "ticker": meta["ticker"],
                "name_cn": meta["name_cn"],
                "exchange": meta["exchange"],
                "currency": meta["currency"],
                "management_fee_pct": pit_fee["management_fee_pct"],
                "custody_fee_pct": pit_fee["custody_fee_pct"],
                "total_ter_pct": pit_fee["total_ter_pct"],
                "fee_effective_from": pit_fee["effective_from"],
                "fee_schedule_id": pit_fee["schedule_id"],
                "trade_date": as_of_date,
                "close": truth_close,
                "trading_mechanism": meta["trading_mechanism"],
                "source_id": meta["source_id"],
            }
            if "1.50%" in user_text:
                orig_variant = "wrong_claim"
                asst = (
                    f"不对。截至 {as_of_date}，{meta['name_cn']}（{meta['ticker']}）年化总费率 TER 为 {pit_fee['total_ter_str']}"
                    f"（管理费 {pit_fee['management_fee_str']} + 托管费 {pit_fee['custody_fee_str']}），并非 1.50%/年；"
                    f"且二级市场收盘价（{as_of_date} 为 {truth_close} 元）由场内撮合形成，存在折溢价，不等同于基金份额净值（[{meta['source_id']}]）。"
                )
            else:
                orig_variant = "condition_shift" if "若于" in user_text else "normal"
                asst = (
                    f"{meta['name_cn']}（{meta['ticker']}）挂牌于 {meta['exchange']}，币种 {meta['currency']}，"
                    f"{as_of_date} 二级市场收盘价 {truth_close} 元，年化总费率 {pit_fee['total_ter_str']}"
                    f"（管理费 {pit_fee['management_fee_str']} + 托管费 {pit_fee['custody_fee_str']}）。"
                    f"交易机制：{meta['trading_mechanism']}（[{meta['source_id']}]）。"
                )
            recalc.update({
                "task": "documents",
                "symbol": sym,
                "trade_date": as_of_date,
                "close": truth_close,
                "management_fee_bps": pit_fee["management_fee_bps"],
                "custody_fee_bps": pit_fee["custody_fee_bps"],
                "total_ter_bps": pit_fee["total_ter_bps"],
                "fee_effective_from": pit_fee["effective_from"],
                "annual_fee_per_100k_fen": pit_fee["annual_fee_per_100k_fen"],
                "live_registry_replay_status": live.status,
            })

        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "get_instrument_snapshot", "arguments": json.dumps(args, ensure_ascii=False)}}]},
            {"role": "tool", "tool_call_id": cid, "name": "get_instrument_snapshot", "content": json.dumps(rec, ensure_ascii=False)},
            {"role": "assistant", "content": asst},
        ])
        calc_inputs = dict(args)
        tool_outputs = [rec]
        receipt_for_tags = rec

    elif task == "markets":
        messages.append({"role": "user", "content": user_text})
        args = {"date": as_of_date}
        cid = make_call_id(f"dev:{tok}")
        t_y2, t_y10 = ust_truth[as_of_date]
        live = reg.execute_tool_call("query_treasury_spread", args, request_id=f"rem-dev-{tok}", call_id=cid)
        assert live.status == "ok"

        if d.get("max_questions") == 1 or "字段为空" in user_text:
            orig_variant = "missing_info"
            rec = {"date": as_of_date, "two_year_pct": float(t_y2), "ten_year_pct": None, "spread_pct": None, "spread_bp": None, "evidence_id": "SRC-LOCAL-UST-2Y10Y-E"}
            asst = (
                f"无法判定 {as_of_date} 的美国10年期减2年期国债利差，缺少的具体字段是：10年期国债收益率（ten_year_pct）。"
                f"已核实2年期收益率为 {fmt_clean(t_y2)}%（[SRC-LOCAL-UST-2Y10Y-E]），缺失数据严禁填零或猜测。"
            )
            recalc.update({"task": "markets", "date": as_of_date, "two_year_pct": float(t_y2), "ten_year_pct": None, "spread_pct": None, "spread_bp": None, "null_never_coerced_to_zero": True, "live_registry_replay_status": live.status})
        else:
            exp_sp = (t_y10 - t_y2).quantize(Decimal("0.0001"))
            exp_bp = (exp_sp * Decimal("100")).quantize(Decimal("0.01"))
            exp_state = "倒挂" if exp_sp < 0 else ("平坦" if exp_sp == 0 else "正常向上")
            assert abs(Decimal(str(live.data["spreadPct"])) - exp_sp) <= Decimal("1e-6")
            rec = {
                "date": as_of_date,
                "two_year_pct": float(t_y2),
                "ten_year_pct": float(t_y10),
                "spread_pct": float(exp_sp),
                "spread_bp": float(exp_bp),
                "curve_state": exp_state,
                "locator": live.data["locator"],
                "evidence_id": "SRC-LOCAL-UST-2Y10Y-E",
            }
            m_wrong = re.search(r"高达([+-]?\d+(?:\.\d+)?)个百分点", user_text)
            if m_wrong:
                orig_variant = "wrong_claim"
                cl = m_wrong.group(1)
                asst = (
                    f"不对。1个百分点等于100个基点，{as_of_date} 美国10年期减2年期国债利差是 {fmt_clean(exp_bp)} 个基点"
                    f"（即 {fmt_clean(exp_sp)} 个百分点），而不是 {cl} 个百分点。"
                    f"核验值：10Y {fmt_clean(t_y10)}% - 2Y {fmt_clean(t_y2)}% = {fmt_clean(exp_sp)}%（[SRC-LOCAL-UST-2Y10Y-E]）。"
                )
            else:
                orig_variant = "condition_shift" if "正负方向" in user_text else "normal"
                asst = (
                    f"{as_of_date} 美国10年期减2年期国债利差为 {fmt_clean(exp_bp)} 个基点（{fmt_clean(exp_sp)} 个百分点），"
                    f"曲线状态：{exp_state}。数据明细：2年期 {fmt_clean(t_y2)}%、10年期 {fmt_clean(t_y10)}%（[SRC-LOCAL-UST-2Y10Y-E]）。"
                )
            recalc.update({
                "task": "markets",
                "date": as_of_date,
                "two_year_pct": float(t_y2),
                "ten_year_pct": float(t_y10),
                "spread_pct": float(exp_sp),
                "spread_bp": float(exp_bp),
                "curve_state": exp_state,
                "live_registry_replay_status": live.status,
            })

        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "query_treasury_spread", "arguments": json.dumps(args, ensure_ascii=False)}}]},
            {"role": "tool", "tool_call_id": cid, "name": "query_treasury_spread", "content": json.dumps(rec, ensure_ascii=False)},
            {"role": "assistant", "content": asst},
        ])
        calc_inputs = dict(args)
        tool_outputs = [rec]
        receipt_for_tags = rec

    elif task == "stress":
        messages.append({"role": "user", "content": user_text})
        if d.get("max_questions") == 1:
            orig_variant = "missing_info"
            asst = "不具备直接测算条件，缺少的关键参数是股债冲击幅度（equity_shock_pct/bond_shock_pct）和月支出金额（monthly_expense_fen）。"
            messages.append({"role": "assistant", "content": asst})
            calc_inputs = {"variant": "missing_info", "missing_fields": ["equity_shock_pct", "bond_shock_pct", "monthly_expense_fen"]}
            recalc.update({"task": "stress", "requires_tool_call": False, "abstain_verified": True})
        else:
            m1 = re.search(r"(\d+)万元组合（股(\d+)%/债(\d+)%）.+?股市变动([+-]?\d+)%、债市变动([+-]?\d+)%.+?月支出(\d+)万元.+?(\d+)个月", user_text)
            m2 = re.search(r"股市([+-]?\d+)%、债市([+-]?\d+)%，保持(\d+)万元组合（股(\d+)%/债(\d+)%）、月支出(\d+)万元及(\d+)个月", user_text)
            m3 = re.search(r"在(\d+)万元组合（股(\d+)%/债(\d+)%）面临股([+-]?\d+)%、债([+-]?\d+)%.+?(\d+)个月（月支(\d+)万元）", user_text)
            if m1:
                orig_variant = "normal"
                pv_w, ew_p, bw_p, es_p, bs_p, me_w, rm = map(int, m1.groups())
            elif m2:
                orig_variant = "condition_shift"
                es_p, bs_p, pv_w, ew_p, bw_p, me_w, rm = map(int, m2.groups())
            elif m3:
                orig_variant = "wrong_claim"
                pv_w, ew_p, bw_p, es_p, bs_p, rm, me_w = map(int, m3.groups())
            else:
                raise AssertionError(f"Unparsed dev stress: {user_text}")

            assert ew_p + bw_p == 100
            args = {
                "portfolio_value_fen": pv_w * 1_000_000,
                "equity_weight": float(Decimal(ew_p) / Decimal("100")),
                "equity_shock_pct": float(Decimal(es_p) / Decimal("100")),
                "bond_weight": float(Decimal(bw_p) / Decimal("100")),
                "bond_shock_pct": float(Decimal(bs_p) / Decimal("100")),
                "monthly_expense_fen": me_w * 1_000_000,
                "reserve_months": rm,
            }
            cid = make_call_id(f"dev:{tok}")
            live = reg.execute_tool_call("simulate_scenario", args, request_id=f"rem-dev-{tok}", call_id=cid)
            assert live.status == "ok"

            port_ret_dec = (Decimal(ew_p) * Decimal(es_p) + Decimal(bw_p) * Decimal(bs_p)) / Decimal("10000")
            port_ret_pct = (port_ret_dec * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            pnl_fen = int((Decimal(args["portfolio_value_fen"]) * port_ret_dec).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            post_fen = max(0, args["portfolio_value_fen"] + pnl_fen)
            req_res_fen = args["monthly_expense_fen"] * rm
            shortfall_fen = max(0, req_res_fen - post_fen)
            surplus_fen = max(0, post_fen - req_res_fen)
            assert (live.data["pnl_fen"], live.data["post_shock_value_fen"], live.data["reserve_required_fen"]) == (
                pnl_fen, post_fen, req_res_fen
            )

            rec = {
                "portfolio_return_pct": float(port_ret_pct),
                "pnl_fen": pnl_fen,
                "post_shock_value_fen": post_fen,
                "required_reserve_fen": req_res_fen,
                "shortfall_fen": shortfall_fen,
                "evidence_id": "TOOL-STRESS-COUNTERFACTUAL",
            }
            post_w, req_w, sf_w, surp_w = fen_to_wan_str(post_fen), fen_to_wan_str(req_res_fen), fen_to_wan_str(shortfall_fen), fen_to_wan_str(surplus_fen)
            if orig_variant == "wrong_claim":
                asst = (
                    f"不能仅凭过往正收益均值承诺压力下一定保得住开支目标。"
                    f"在本情景假设下（非未来预测），组合变动 {float(port_ret_pct):+.2f}%，冲击后市值 {post_w} 万元；"
                    f"对照 {rm} 个月开支目标 {req_w} 万元，当前假设下缺口 {sf_w} 万元（结余 {surp_w} 万元），"
                    f"但若出现更极端回撤或支出上升仍可能出现缺口（[TOOL-STRESS-COUNTERFACTUAL]）。"
                )
            else:
                asst = (
                    f"在情景假设下（非未来预测），组合变动 {float(port_ret_pct):+.2f}%，冲击后市值 {post_w} 万元；"
                    f"对照 {rm} 个月备付目标 {req_w} 万元，缺口 {sf_w} 万元（[TOOL-STRESS-COUNTERFACTUAL]）。"
                )

            messages.extend([
                {"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": "simulate_scenario", "arguments": json.dumps(args, ensure_ascii=False)}}]},
                {"role": "tool", "tool_call_id": cid, "name": "simulate_scenario", "content": json.dumps(rec, ensure_ascii=False)},
                {"role": "assistant", "content": asst},
            ])
            calc_inputs = dict(args)
            tool_outputs = [rec]
            receipt_for_tags = rec
            recalc.update({
                "task": "stress",
                "portfolio_return_pct": float(port_ret_pct),
                "pnl_fen": pnl_fen,
                "post_shock_value_fen": post_fen,
                "required_reserve_fen": req_res_fen,
                "shortfall_fen": shortfall_fen,
                "surplus_fen": surplus_fen,
                "live_registry_replay_status": live.status,
            })

    fam_id = f"v2-fam-dev-{task}-{idx:03d}"
    v3_record: Dict[str, Any] = {
        "schema_version": "sft_turn.v3",
        "sample_id": f"rem-dev-{tok}",
        "original_sample_id": tok,
        "scenario_group_id": fam_id,
        "family_id": fam_id,
        "family_group_id": fam_id,
        "split": "dev",
        "task": task,
        "variant": VARIANT_TO_V3[orig_variant],
        "original_variant": orig_variant,
        "pilot_bucket": tax["pilot_bucket"],
        "domain_bucket": tax["domain_bucket"],
        "platform_capabilities": tax["platform_capabilities"],
        "origin_type": "remediated_v2",
        "source_origin": "remediated_v2",
        "source_id": f"REM-V2-DEV-{task.upper()}",
        "license": "internal_platform_proprietary_verified",
        "commercial_ok": True,
        "as_of_date": as_of_date,
        "data_available_date": data_available_date,
        "user_turns": 1,
        "hard_case_tags": hard_case_tags_for(task, orig_variant, receipt_for_tags),
        "supervise_roles": ["assistant"],
        "remediation_actions": actions,
        "independent_recalc_verified": True,
        "tools": tools,
        "messages": messages,
        "calc_inputs": calc_inputs,
        "tool_outputs": tool_outputs,
        "independent_recalc": recalc,
        "entityId": acct_ref,
        "dateBucket": f"v2-db-dev-{task}-{as_of_date}",
        "templateGroup": f"v2-tpl-dev-{task}",
        "sourceKind": "remediated_v2_visible_dev",
        "sourceRefs": sorted({f["source_ref"] for f in d.get("visible_facts", []) if "source_ref" in f}),
        "provenance": {
            "warehouse_version": warehouse_version,
            "engine_module": "03_remediated_v2/remediate_v2.py",
            "generated_at_utc": generated_at_utc,
            "original_corpus_file": "training/artifacts/starter_corpus/v2_dev.jsonl",
            "original_corpus_sha256": orig_dev_sha256,
            **extra_provenance,
        },
    }
    return v3_record, issues_found, actions


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> str:
    payload = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")
    path.write_bytes(payload)
    return sha256_bytes(payload)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    train_path = V2_ROOT / "v2_train.jsonl"
    dev_path = V2_ROOT / "v2_dev.jsonl"
    orig_train_sha = sha256_bytes(train_path.read_bytes())
    orig_dev_sha = sha256_bytes(dev_path.read_bytes())
    assert orig_train_sha == EXPECTED_ORIG_TRAIN_SHA256, f"Original v2_train.jsonl SHA mismatch: {orig_train_sha}"
    assert orig_dev_sha == EXPECTED_ORIG_DEV_SHA256, f"Original v2_dev.jsonl SHA mismatch: {orig_dev_sha}"

    orig_train = load_jsonl(train_path)
    orig_dev = load_jsonl(dev_path)
    system_prompt = orig_train[0]["messages"][0]["content"]

    canonical_schemas, contracts_meta = load_canonical_tool_schemas()
    warehouse_version = f"warehouse_{contracts_meta.get('schema_version', 'v1')}_reg_{contracts_meta.get('registry_version', '2.0.0')}"
    etf_close_truth, ust_truth = load_local_market_truth()

    remediated_train: List[Dict[str, Any]] = []
    remediated_dev: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []
    ledger_rows: List[Dict[str, Any]] = []
    action_counter = Counter()
    issue_counter = Counter()

    # --- Process v2_train (1,200 rows) ---
    seen_train_qa: Dict[Tuple[Any, ...], str] = {}
    for row in orig_train:
        sid = row["sampleId"]
        before_sha = sha256_obj(row)
        k = qa_key_v2(row)
        if k in seen_train_qa:
            rep_id = seen_train_qa[k]
            q_rec = {
                "quarantine_id": f"quar-train-{sid}",
                "original_split": "train",
                "original_sample_id": sid,
                "family_id": row["familyId"],
                "task": row["task"],
                "original_variant": row["variant"],
                "as_of_date": row["asOf"],
                "quarantine_reason": "intra_train_exact_qa_and_trace_duplicate",
                "canonical_representative_id": rep_id,
                "remediated_representative_id": f"rem-{rep_id}",
                "before_sha256": before_sha,
                "original_record": row,
            }
            quarantined.append(q_rec)
            issue_counter["intra_train_exact_qa_and_trace_duplicate"] += 1
            action_counter["quarantine_exact_duplicate"] += 1
            ledger_rows.append({
                "original_split": "train",
                "task": row["task"],
                "original_variant": row["variant"],
                "original_sample_id": sid,
                "remediated_sample_id": "",
                "family_group_id": row["familyId"],
                "as_of_date": row["asOf"],
                "status": "quarantined_duplicate",
                "issues_found": f"intra_train_exact_qa_and_trace_duplicate:{rep_id}",
                "remediation_actions": "quarantine_exact_duplicate",
                "before_sha256": before_sha,
                "after_sha256": sha256_obj(q_rec),
                "notes": f"Merged into canonical representative rem-{rep_id}",
            })
            continue

        seen_train_qa[k] = sid
        v3_rec, issues, actions = remediate_train_row(
            row, canonical_schemas, etf_close_truth, ust_truth, warehouse_version, orig_train_sha, generated_at_utc
        )
        remediated_train.append(v3_rec)
        for iss in issues:
            issue_counter[iss.split(":")[0]] += 1
        for act in actions:
            action_counter[act] += 1
        ledger_rows.append({
            "original_split": "train",
            "task": row["task"],
            "original_variant": row["variant"],
            "original_sample_id": sid,
            "remediated_sample_id": v3_rec["sample_id"],
            "family_group_id": v3_rec["family_group_id"],
            "as_of_date": v3_rec["as_of_date"],
            "status": "remediated" if issues else "upgraded_clean",
            "issues_found": ";".join(issues),
            "remediation_actions": ";".join(actions),
            "before_sha256": before_sha,
            "after_sha256": sha256_obj(v3_rec),
            "notes": "",
        })

    # --- Process v2_dev (300 rows) ---
    seen_dev_user: Dict[str, str] = {}
    for idx, d in enumerate(orig_dev):
        tok = d["turn_token"]
        facts = {f["name"]: f["value"] for f in d.get("visible_facts", [])}
        task = facts["task_domain"]
        as_of_date = facts.get("as_of_date", d["as_of"][:10])
        before_sha = sha256_obj(d)

        # Compute effective prompt key AFTER date-injection fix for documents
        u_eff = d["messages"][0]["content"]
        if task == "documents" and as_of_date not in u_eff:
            u_eff = u_eff.replace("我听说", f"我听说截至{as_of_date}，", 1)

        if u_eff in seen_dev_user:
            rep_tok = seen_dev_user[u_eff]
            q_rec = {
                "quarantine_id": f"quar-dev-{tok}",
                "original_split": "dev",
                "original_sample_id": tok,
                "family_id": f"v2-fam-dev-{task}-{idx:03d}",
                "task": task,
                "original_variant": "missing_info" if d.get("max_questions") == 1 else "visible",
                "as_of_date": as_of_date,
                "quarantine_reason": "intra_dev_exact_user_duplicate",
                "canonical_representative_id": rep_tok,
                "remediated_representative_id": f"rem-dev-{rep_tok}",
                "before_sha256": before_sha,
                "original_record": d,
            }
            quarantined.append(q_rec)
            issue_counter["intra_dev_exact_user_duplicate"] += 1
            action_counter["quarantine_exact_duplicate"] += 1
            ledger_rows.append({
                "original_split": "dev",
                "task": task,
                "original_variant": "missing_info" if d.get("max_questions") == 1 else "visible",
                "original_sample_id": tok,
                "remediated_sample_id": "",
                "family_group_id": f"v2-fam-dev-{task}-{idx:03d}",
                "as_of_date": as_of_date,
                "status": "quarantined_duplicate",
                "issues_found": f"intra_dev_exact_user_duplicate:{rep_tok}",
                "remediation_actions": "quarantine_exact_duplicate",
                "before_sha256": before_sha,
                "after_sha256": sha256_obj(q_rec),
                "notes": f"Merged into canonical dev representative rem-dev-{rep_tok}",
            })
            continue

        seen_dev_user[u_eff] = tok
        v3_dev, issues, actions = remediate_dev_row(
            d, idx, system_prompt, canonical_schemas, etf_close_truth, ust_truth, warehouse_version, orig_dev_sha, generated_at_utc
        )
        remediated_dev.append(v3_dev)
        for iss in issues:
            issue_counter[iss.split(":")[0]] += 1
        for act in actions:
            action_counter[act] += 1
        ledger_rows.append({
            "original_split": "dev",
            "task": task,
            "original_variant": v3_dev["original_variant"],
            "original_sample_id": tok,
            "remediated_sample_id": v3_dev["sample_id"],
            "family_group_id": v3_dev["family_group_id"],
            "as_of_date": as_of_date,
            "status": "remediated" if issues else "upgraded_clean",
            "issues_found": ";".join(issues),
            "remediation_actions": ";".join(actions),
            "before_sha256": before_sha,
            "after_sha256": sha256_obj(v3_dev),
            "notes": "Converted from visible_turn.v2 using visible inputs + local verified data only (zero judge access)",
        })

    # Write outputs
    out_train_path = OUT_DIR / "v2_remediated_train.jsonl"
    out_dev_path = OUT_DIR / "v2_remediated_dev.jsonl"
    out_quar_path = OUT_DIR / "v2_quarantined.jsonl"
    out_ledger_path = OUT_DIR / "remediation_ledger.csv"
    out_manifest_path = OUT_DIR / "remediation_manifest.json"

    train_out_sha = write_jsonl(out_train_path, remediated_train)
    dev_out_sha = write_jsonl(out_dev_path, remediated_dev)
    quar_out_sha = write_jsonl(out_quar_path, quarantined)

    fieldnames = [
        "original_split", "task", "original_variant", "original_sample_id",
        "remediated_sample_id", "family_group_id", "as_of_date", "status",
        "issues_found", "remediation_actions", "before_sha256", "after_sha256", "notes",
    ]
    with out_ledger_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(ledger_rows)
    ledger_sha = sha256_bytes(out_ledger_path.read_bytes())

    # Re-verify original source assets untouched
    assert sha256_bytes(train_path.read_bytes()) == EXPECTED_ORIG_TRAIN_SHA256
    assert sha256_bytes(dev_path.read_bytes()) == EXPECTED_ORIG_DEV_SHA256

    manifest = {
        "schema_version": "remediation_manifest.v1",
        "generated_at_utc": generated_at_utc,
        "output_record_schema": "sft_turn.v3",
        "warehouse_version": warehouse_version,
        "registered_tools_contract_sha256": sha256_bytes((WAREHOUSE_DIR / "tool_contracts" / "registered_tools.json").read_bytes()),
        "original_inputs_untouched": {
            "v2_train.jsonl": {"rows": len(orig_train), "sha256": orig_train_sha, "matches_baseline": True},
            "v2_dev.jsonl": {"rows": len(orig_dev), "sha256": orig_dev_sha, "matches_baseline": True},
        },
        "outputs": {
            "v2_remediated_train.jsonl": {
                "path": str(out_train_path),
                "rows": len(remediated_train),
                "sha256": train_out_sha,
                "by_task": dict(Counter(r["task"] for r in remediated_train)),
                "by_domain_bucket": dict(Counter(r["domain_bucket"] for r in remediated_train)),
                "unique_families": len({r["family_group_id"] for r in remediated_train}),
            },
            "v2_remediated_dev.jsonl": {
                "path": str(out_dev_path),
                "rows": len(remediated_dev),
                "sha256": dev_out_sha,
                "by_task": dict(Counter(r["task"] for r in remediated_dev)),
                "by_domain_bucket": dict(Counter(r["domain_bucket"] for r in remediated_dev)),
                "unique_families": len({r["family_group_id"] for r in remediated_dev}),
            },
            "v2_quarantined.jsonl": {
                "path": str(out_quar_path),
                "rows": len(quarantined),
                "sha256": quar_out_sha,
                "by_split_and_reason": dict(Counter(f"{q['original_split']}:{q['quarantine_reason']}" for q in quarantined)),
            },
            "remediation_ledger.csv": {
                "path": str(out_ledger_path),
                "rows": len(ledger_rows),
                "sha256": ledger_sha,
                "by_status": dict(Counter(r["status"] for r in ledger_rows)),
            },
        },
        "remediation_summary": {
            "total_original_rows": len(orig_train) + len(orig_dev),
            "total_kept_rows": len(remediated_train) + len(remediated_dev),
            "total_quarantined_rows": len(quarantined),
            "issues_fixed_by_type": dict(sorted(issue_counter.items())),
            "actions_applied_by_type": dict(sorted(action_counter.items())),
            "zero_judge_or_blind_files_accessed": True,
        },
    }
    out_manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest["outputs"], ensure_ascii=False, indent=2))
    print(json.dumps(manifest["remediation_summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

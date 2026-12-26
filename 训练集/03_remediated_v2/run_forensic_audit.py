"""Comprehensive forensic auditor for starter_corpus v2_train.jsonl (1,200 rows) & v2_dev.jsonl (300 rows).

Read-only on all source files. Never touches blind or judge files.
Writes forensic_audit_v2.json and forensic_audit_v2.md inside 03_remediated_v2/.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(r"E:\智能投顾平台")
V2_ROOT = REPO / "training" / "artifacts" / "starter_corpus"
OUT_DIR = REPO / "训练集" / "03_remediated_v2"
MARKET_DIR = Path(r"E:\曜金智投资料\数据\行情与宏观")

sys.path.insert(0, str(REPO))
from backend.tools import registry as reg  # noqa: E402

OFFICIAL_ETF_FEES = {
    "510300": {
        "cutoff": "2024-11-22",
        "announced": "2024-11-20",
        "old": (Decimal("0.50"), Decimal("0.10")),
        "new": (Decimal("0.15"), Decimal("0.05")),
        "notice_url": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-11-20/510300_20241120_FOBE.pdf",
    },
    "511010": {
        "cutoff": "2024-08-23",
        "announced": "2024-08-23",
        "old": (Decimal("0.30"), Decimal("0.10")),
        "new": (Decimal("0.15"), Decimal("0.05")),
        "notice_url": "https://www.sse.com.cn/disclosure/fund/announcement/c/new/2024-08-23/511010_20240823_G75G.pdf",
    },
}

EQUITY_KEYS = {"US_EQ", "US_TECH", "CN_A", "HK_TECH", "DEV_INTL", "CSI300", "SP500", "EQUITY"}


def sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]


def parse_registry_ast() -> Tuple[set[str], Dict[str, set[str]]]:
    tree = ast.parse((REPO / "backend/tools/registry.py").read_text("utf-8-sig"))
    handlers: set[str] = set()
    for cls in tree.body:
        if isinstance(cls, ast.ClassDef) and cls.name == "ToolRegistry":
            for node in ast.walk(cls):
                if (
                    isinstance(node, ast.AnnAssign)
                    and getattr(node.target, "attr", "") == "_handlers"
                    and isinstance(node.value, ast.Dict)
                ):
                    handlers = {ast.literal_eval(k) for k in node.value.keys}
    func_params: Dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in handlers:
            params = {a.arg for a in node.args.kwonlyargs} | {a.arg for a in node.args.args}
            params -= {"request_id", "call_id", "request_context"}
            func_params[node.name] = params
    return handlers, func_params


def load_local_market_truth() -> Tuple[Dict[Tuple[str, str], float], Dict[str, Tuple[Optional[Decimal], Optional[Decimal]]]]:
    etf_close: Dict[Tuple[str, str], float] = {}
    ust_yields: Dict[str, Tuple[Optional[Decimal], Optional[Decimal]]] = {}
    try:
        import duckdb  # type: ignore

        con = duckdb.connect(":memory:")
        etf_pq = MARKET_DIR / "中国ETF日频行情与产品档案（510300与511010）.parquet"
        if etf_pq.exists():
            cols = [r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(etf_pq)]).fetchall()]
            rows = con.execute("SELECT * FROM read_parquet(?)", [str(etf_pq)]).fetchall()
            cidx = {c.lower(): i for i, c in enumerate(cols)}
            sym_i = cidx.get("instrumentid", cidx.get("symbol", 0))
            dt_i = cidx.get("observedat", cidx.get("trade_date", 1))
            cl_i = cidx.get("close")
            for row in rows:
                sym = str(row[sym_i]).split(".")[0].strip()
                dt = str(row[dt_i])[:10]
                if cl_i is not None and row[cl_i] is not None:
                    etf_close[(sym, dt)] = float(row[cl_i])

        ust_pq = MARKET_DIR / "美国国债收益率（2年期与10年期）.parquet"
        if ust_pq.exists():
            cols = [r[0] for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(ust_pq)]).fetchall()]
            rows = con.execute("SELECT * FROM read_parquet(?)", [str(ust_pq)]).fetchall()
            cidx = {c.lower(): i for i, c in enumerate(cols)}
            dt_i = next(cidx[k] for k in ("date", "observedat", "observed_at", "trade_date") if k in cidx)
            y2_i = next(cidx[k] for k in ("two_year_pct", "twoyearpct", "us2y", "y2", "dgs2", "2y") if k in cidx)
            y10_i = next(cidx[k] for k in ("ten_year_pct", "tenyearpct", "us10y", "y10", "dgs10", "10y") if k in cidx)
            for row in rows:
                dt = str(row[dt_i])[:10]
                y2 = None if row[y2_i] is None else Decimal(str(row[y2_i]))
                y10 = None if row[y10_i] is None else Decimal(str(row[y10_i]))
                ust_yields[dt] = (y2, y10)
        con.close()
    except Exception as e:
        print(f"WARN: Could not load local parquet truth: {e}")
    return etf_close, ust_yields


def normalize_template(text: str) -> str:
    s = re.sub(r"\d{4}-\d{2}-\d{2}", "<DATE>", text)
    s = re.sub(r"ACT-\d{4}-\d+", "<ACCT>", s)
    s = re.sub(r"[+-]?\d+(?:\.\d+)?", "<NUM>", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def fmt_clean(d: Decimal) -> str:
    s = format(d.normalize(), "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def get_msgs(row: Dict[str, Any], role: str) -> List[Dict[str, Any]]:
    return [m for m in row["messages"] if m["role"] == role]


def qa_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    sys_v = tuple(m.get("content", "") for m in get_msgs(row, "system"))
    usr_v = tuple(m.get("content", "") for m in get_msgs(row, "user"))
    asst_v = tuple(m.get("content", "") for m in get_msgs(row, "assistant"))
    return (sys_v, usr_v, json.dumps(row.get("tools", []), sort_keys=True, ensure_ascii=False), asst_v[-1] if asst_v else "")


def trace_key(row: Dict[str, Any]) -> str:
    msgs = []
    for msg in row["messages"]:
        m = {k: v for k, v in msg.items() if k != "tool_call_id"}
        if "tool_calls" in m:
            m["tool_calls"] = [{k: v for k, v in tc.items() if k != "id"} for tc in m["tool_calls"]]
        msgs.append(m)
    return json.dumps([msgs, row.get("tools", [])], sort_keys=True, ensure_ascii=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = V2_ROOT / "v2_train.jsonl"
    dev_path = V2_ROOT / "v2_dev.jsonl"
    train = load_jsonl(train_path)
    dev = load_jsonl(dev_path)

    reg_handlers, reg_params = parse_registry_ast()
    canonical_schemas = {s["function"]["name"]: s["function"]["parameters"] for s in reg.get_ollama_tool_schemas()}
    etf_close_truth, ust_truth = load_local_market_truth()

    findings: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    issue_counts = Counter()

    def record(cat: str, row_id: str, split: str, task: str, variant: str, detail: str, extra: Optional[Dict[str, Any]] = None) -> None:
        issue_counts[cat] += 1
        item = {"sampleId": row_id, "split": split, "task": task, "variant": variant, "detail": detail}
        if extra:
            item.update(extra)
        findings[cat].append(item)

    # 1. Tool declarations, undeclared calls, parameter schema alignment against backend/tools/registry.py
    decl_vs_reg_summary = Counter()
    for r in train:
        sid, task, var = r["sampleId"], r["task"], r["variant"]
        decl_tools = r.get("tools", [])
        decl_names = {t["function"]["name"] for t in decl_tools}

        for t in decl_tools:
            fn = t["function"]["name"]
            props = set(t["function"].get("parameters", {}).get("properties", {}).keys())
            if fn not in reg_handlers:
                decl_vs_reg_summary[("undeclared_in_registry", task, fn)] += 1
                record("declared_tool_not_in_registry", sid, "train", task, var, f"Declared tool '{fn}' is not in ToolRegistry._handlers")
            else:
                extra_p = props - reg_params[fn]
                if extra_p:
                    decl_vs_reg_summary[("declared_param_mismatch", task, fn, tuple(sorted(extra_p)))] += 1
                    record("declared_param_mismatch_with_registry", sid, "train", task, var,
                           f"Declared tool '{fn}' has params {sorted(extra_p)} not accepted by registry handler (accepts {sorted(reg_params[fn])})")

        for m in r["messages"]:
            for tc in m.get("tool_calls", []):
                fn = tc["function"]["name"]
                if fn not in decl_names:
                    record("undeclared_tool_call", sid, "train", task, var, f"Called '{fn}' not in row.tools {sorted(decl_names)}")
                if fn not in reg_handlers:
                    record("called_tool_not_in_registry", sid, "train", task, var, f"Called '{fn}' not in ToolRegistry._handlers")
                try:
                    args = json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]
                except Exception as exc:
                    record("invalid_tool_call_json", sid, "train", task, var, f"Invalid JSON args: {exc}")
                    continue
                if fn in reg_params:
                    bad_args = set(args.keys()) - reg_params[fn]
                    if bad_args:
                        record("called_param_mismatch_with_registry", sid, "train", task, var,
                               f"Called '{fn}' with params {sorted(bad_args)} not accepted by registry handler (accepts {sorted(reg_params[fn])})")

    # 2. Intra-train exact QA, exact user prompt, exact trace, and near-duplicate checks
    qa_idx: Dict[Any, List[str]] = defaultdict(list)
    user_idx: Dict[str, List[str]] = defaultdict(list)
    trace_idx: Dict[str, List[str]] = defaultdict(list)
    for r in train:
        sid, task, var = r["sampleId"], r["task"], r["variant"]
        k = qa_key(r)
        if qa_idx[k]:
            record("intra_train_exact_qa_dup", sid, "train", task, var, f"Duplicate QA of {qa_idx[k][0]}", {"first_id": qa_idx[k][0]})
        qa_idx[k].append(sid)

        u = get_msgs(r, "user")[0]["content"]
        if user_idx[u]:
            record("intra_train_exact_user_dup", sid, "train", task, var, f"Duplicate user text of {user_idx[u][0]}", {"first_id": user_idx[u][0]})
        user_idx[u].append(sid)

        tk = trace_key(r)
        if trace_idx[tk]:
            record("intra_train_exact_trace_dup", sid, "train", task, var, f"Duplicate full trace of {trace_idx[tk][0]}", {"first_id": trace_idx[tk][0]})
        trace_idx[tk].append(sid)

    # 3. Deep financial & numerical recomputation per task on ALL 1,200 train rows
    etf_date_range = defaultdict(list)
    cash_stats = Counter()
    portfolio_stats = Counter()
    stress_stats = Counter()
    markets_stats = Counter()
    tools_stats = Counter()
    docs_stats = Counter()

    for r in train:
        sid, task, var = r["sampleId"], r["task"], r["variant"]
        user_text = get_msgs(r, "user")[0]["content"]
        asst_msgs = get_msgs(r, "assistant")
        final_asst = asst_msgs[-1]["content"]
        tool_msgs = get_msgs(r, "tool")
        tool_calls = [tc for m in asst_msgs for tc in m.get("tool_calls", [])]

        if task == "cash":
            if var == "missing_info":
                cash_stats["missing_info"] += 1
                if tool_calls:
                    record("cash_missing_called_tool", sid, "train", task, var, "missing_info called tool unexpectedly")
                # Verify user numbers appear consistently in assistant reply
                nums_u = re.findall(r"(\d+)万元", user_text)
                nums_a = re.findall(r"(\d+)\s*万元", final_asst)
                if nums_u and nums_u != nums_a:
                    record("cash_missing_number_mismatch", sid, "train", task, var, f"user nums {nums_u} != asst nums {nums_a}")
                continue
            args = json.loads(tool_calls[0]["function"]["arguments"])
            rec = json.loads(tool_msgs[0]["content"])
            cash_fen = int(args["cash_fen"])
            dep_fen = int(args["deposit_fen"])
            dep_m = int(args["deposit_maturity_months"])
            early = bool(args["deposit_early_withdrawable"])
            res_fen = int(args["emergency_reserve_fen"])
            res_in = bool(args["reserve_included_in_cash"])
            pay_fen = int(args["payment_fen"])
            pay_m = int(args["payment_months"])

            inc_dep = (dep_fen > 0) and (dep_m <= pay_m)
            avail = cash_fen + (dep_fen if inc_dep else 0)
            req = pay_fen + (res_fen if res_in else 0)
            gap = max(0, req - avail)
            surplus = max(0, avail - req)

            if (rec["available_fen"], rec["required_fen"], rec["gap_fen"], rec["surplus_fen"], rec["include_deposit"]) != (avail, req, gap, surplus, inc_dep):
                record("cash_math_error", sid, "train", task, var,
                       f"Receipt {(rec['available_fen'], rec['required_fen'], rec['gap_fen'], rec['surplus_fen'], rec['include_deposit'])} != recalc {(avail, req, gap, surplus, inc_dep)}")
            else:
                cash_stats["recalc_ok"] += 1

            # Check prompt numbers match tool args!
            # Check wrong_claim logic: does user claim a wrong number that actually equals gap?!
            if var == "wrong_claim":
                m_claim = re.search(r"得到缺口(\d+(?:\.\d+)?)万元", user_text)
                if m_claim:
                    claimed_fen = int(Decimal(m_claim.group(1)) * Decimal("1000000"))
                    if claimed_fen == gap:
                        record("cash_wrong_claim_actually_correct", sid, "train", task, var,
                               f"User claimed gap={m_claim.group(1)}万 which EQUALS true gap={gap/1e6}万, yet assistant says 不对!")
                    if inc_dep:
                        record("cash_wrong_claim_deposit_matured", sid, "train", task, var,
                               f"User says 未到期定存 but dep_m={dep_m} <= pay_m={pay_m}")

            # Verify final assistant mentions exact gap/req/avail in wan
            gap_w = fmt_clean(Decimal(gap) / Decimal("1000000"))
            req_w = fmt_clean(Decimal(req) / Decimal("1000000"))
            avail_w = fmt_clean(Decimal(avail) / Decimal("1000000"))
            if f"{gap_w} 万元" not in final_asst or f"总需求 {req_w} 万元" not in final_asst or f"可用资金 {avail_w} 万元" not in final_asst:
                record("cash_answer_text_mismatch", sid, "train", task, var,
                       f"Expected gap={gap_w}, req={req_w}, avail={avail_w} in answer: {final_asst}")

            # Check prompt-to-args extraction consistency
            u_nums = [int(x) for x in re.findall(r"(\d+)万元", user_text)]
            # check cash_fen/deposit_fen/reserve_fen/payment_fen appear in u_nums
            for label, fval in [("cash", cash_fen), ("dep", dep_fen), ("res", res_fen), ("pay", pay_fen)]:
                wval = fval // 1000000
                if fval % 1000000 == 0 and wval not in u_nums:
                    record("cash_prompt_arg_mismatch", sid, "train", task, var, f"{label}={wval}万 not in user prompt nums {u_nums}")

            # Check reserve_included_in_cash distribution
            cash_stats[f"res_in_cash={res_in}"] += 1
            cash_stats[f"early={early}"] += 1
            cash_stats[f"gap>0={gap>0}"] += 1

        elif task == "portfolio":
            if var == "missing_info":
                portfolio_stats["missing_info"] += 1
                if tool_calls:
                    record("portfolio_missing_called_tool", sid, "train", task, var, "missing_info called tool unexpectedly")
                continue
            args = json.loads(tool_calls[0]["function"]["arguments"])
            rec = json.loads(tool_msgs[0]["content"])
            weights = {k: Decimal(str(v)) for k, v in args["weights"].items()}
            w_sum = sum(weights.values(), Decimal("0"))
            min_w = min(weights.values())
            max_w = max(weights.values())
            eq_w = sum((v for k, v in weights.items() if k in EQUITY_KEYS), Decimal("0"))
            s_cap = Decimal(str(args["single_asset_cap"]))
            e_cap = Decimal(str(args["equity_cap"]))
            c_lim = Decimal(str(args["cvar_95_limit"]))
            c_est = Decimal(str(args["cvar_95_est"]))

            if abs(w_sum - Decimal("1")) > Decimal("0.0001"):
                record("portfolio_weight_sum_error", sid, "train", task, var, f"sum(weights)={w_sum} != 1")
            if min_w < Decimal("0"):
                record("portfolio_negative_weight", sid, "train", task, var, f"min weight={min_w}")

            # Check failed constraints
            breaches = []
            if max_w > s_cap:
                breaches.append("single_asset_cap")
            if eq_w > e_cap:
                breaches.append("equity_cap")
            if c_est > c_lim:
                breaches.append("cvar_95")
            expected_status = "approved" if not breaches else "infeasible"
            expected_adopt = not breaches

            if rec["approval_status"] != expected_status or rec["can_adopt"] != expected_adopt:
                record("portfolio_approval_logic_error", sid, "train", task, var,
                       f"Receipt ({rec['approval_status']}, {rec['can_adopt']}) != recalc ({expected_status}, {expected_adopt}), breaches={breaches}")
            if abs(Decimal(str(rec["max_single_weight"])) - max_w) > Decimal("1e-6"):
                record("portfolio_max_weight_error", sid, "train", task, var, f"receipt={rec['max_single_weight']} != {max_w}")
            if abs(Decimal(str(rec["equity_weight"])) - eq_w) > Decimal("1e-6"):
                record("portfolio_equity_weight_error", sid, "train", task, var, f"receipt={rec['equity_weight']} != {eq_w}")

            # Check what backend ToolRegistry.review_portfolio_constraints would compute for CVaR if weights subset ASSET_IDS!
            # Note: backend review_portfolio_constraints does eff_cvar = max(recomputed_cvar, cand_cvar) ONLY when set(weights).issubset(ASSET_IDS)
            # Let's check asset keys used in v2_train portfolio
            portfolio_stats[f"asset_keys={tuple(sorted(weights.keys()))}"] += 1
            portfolio_stats[f"status={expected_status}"] += 1

            # Check whether receipt mentions approval wording vs review_only
            if var == "normal" and expected_status != "approved":
                record("portfolio_normal_not_approved", sid, "train", task, var, f"normal variant is infeasible: {breaches}")
            if var in ("condition_shift", "wrong_claim") and expected_status != "infeasible":
                record("portfolio_shift_or_wrong_not_infeasible", sid, "train", task, var, f"{var} variant is approved")

            # Check prompt numbers match args!
            for k, v in weights.items():
                pct_str = f"{k}:{fmt_clean(v * Decimal('100'))}%"
                if pct_str not in user_text:
                    record("portfolio_prompt_weight_mismatch", sid, "train", task, var, f"Expected '{pct_str}' in user_text")
            portfolio_stats["recalc_ok"] += 1

        elif task == "tools":
            args = json.loads(tool_calls[0]["function"]["arguments"])
            rec = json.loads(tool_msgs[0]["content"])
            tools_stats[f"status={rec.get('status')}"] += 1
            if args.get("account_ref") != rec.get("account_ref") or args.get("as_of_date") != rec.get("as_of_date"):
                record("tools_receipt_arg_mismatch", sid, "train", task, var, f"args={args} vs rec={rec}")
            if args.get("as_of_date") != r["asOf"]:
                record("tools_asof_mismatch", sid, "train", task, var, f"args.as_of_date={args.get('as_of_date')} != row.asOf={r['asOf']}")
            if rec.get("available_cash_fen") is not None:
                yuan = Decimal(int(rec["available_cash_fen"])) / Decimal("100")
                expected_str = f"{int(yuan):,} 元" if yuan == yuan.to_integral_value() else f"{yuan:,.2f} 元"
                if expected_str not in final_asst:
                    record("tools_cash_format_mismatch", sid, "train", task, var, f"Expected '{expected_str}' in '{final_asst}'")
            else:
                if "0 元" in final_asst and "不得" not in final_asst and "严禁" not in final_asst:
                    record("tools_null_coerced_to_zero", sid, "train", task, var, f"Null cash treated as 0: {final_asst}")
            tools_stats["checked"] += 1

        elif task == "documents":
            args = json.loads(tool_calls[0]["function"]["arguments"])
            rec = json.loads(tool_msgs[0]["content"])
            sym = args["symbol"]
            dt = args["trade_date"]
            etf_date_range[sym].append(dt)
            if dt != r["asOf"]:
                record("documents_asof_mismatch", sid, "train", task, var, f"trade_date={dt} != asOf={r['asOf']}")
            # Check real close price against local parquet!
            if (sym, dt) in etf_close_truth:
                truth_close = etf_close_truth[(sym, dt)]
                rec_close = float(rec["close"])
                if abs(truth_close - rec_close) > 1e-4:
                    record("documents_close_price_mismatch", sid, "train", task, var, f"{sym} {dt} rec={rec_close} != parquet={truth_close}")
                else:
                    docs_stats["close_verified"] += 1
            else:
                record("documents_close_not_in_parquet", sid, "train", task, var, f"{sym} {dt} missing from parquet")

            # Check close price in assistant answer
            rec_close_str = f"{rec['close']}"
            if rec_close_str not in final_asst and f"{float(rec['close']):.3f}" not in final_asst:
                record("documents_answer_close_mismatch", sid, "train", task, var, f"close {rec_close_str} not in answer: {final_asst}")

            # Check fees bitemporally!
            if "management_fee_pct" in rec:
                info = OFFICIAL_ETF_FEES[sym]
                exp_mgmt, exp_cust = info["old"] if dt < info["cutoff"] else info["new"]
                exp_tot = exp_mgmt + exp_cust
                act_mgmt = Decimal(str(rec["management_fee_pct"]))
                act_cust = Decimal(str(rec["custody_fee_pct"]))
                act_tot = Decimal(str(rec["total_ter_pct"]))
                if (act_mgmt, act_cust, act_tot) != (exp_mgmt, exp_cust, exp_tot):
                    record("documents_etf_fee_lookahead_error", sid, "train", task, var,
                           f"{sym} on {dt} (cutoff {info['cutoff']}): receipt=({act_mgmt},{act_cust},{act_tot}) != expected=({exp_mgmt},{exp_cust},{exp_tot})",
                           {"symbol": sym, "trade_date": dt, "actual": [float(act_mgmt), float(act_cust), float(act_tot)],
                            "expected": [float(exp_mgmt), float(exp_cust), float(exp_tot)]})
                else:
                    docs_stats["fee_verified_ok"] += 1
                # Also check announced-but-not-effective window (2024-11-20..2024-11-21 for 510300)
                if info["announced"] <= dt < info["cutoff"]:
                    docs_stats[f"announced_window_{sym}"] += 1
                # Check total_ter_pct consistency with mgmt+cust
                if act_mgmt + act_cust != act_tot:
                    record("documents_fee_sum_error", sid, "train", task, var, f"{act_mgmt}+{act_cust} != {act_tot}")
            else:
                docs_stats["no_fee_field_variant"] += 1
                # Check if assistant accidentally mentions fees in missing_info!
                if "管理费" in final_asst or "托管费" in final_asst or "费率" in final_asst:
                    record("documents_missing_mentions_fee", sid, "train", task, var, f"missing_info mentions fee: {final_asst}")

        elif task == "markets":
            args = json.loads(tool_calls[0]["function"]["arguments"])
            rec = json.loads(tool_msgs[0]["content"])
            dt = args["date"]
            if dt != r["asOf"]:
                record("markets_asof_mismatch", sid, "train", task, var, f"date={dt} != asOf={r['asOf']}")
            if dt in ust_truth:
                t_y2, t_y10 = ust_truth[dt]
                if var == "missing_info":
                    # ten_year_pct intentionally null
                    if rec["ten_year_pct"] is not None or rec["spread_pct"] is not None or rec["spread_bp"] is not None:
                        record("markets_missing_not_null", sid, "train", task, var, f"Expected null in missing_info: {rec}")
                    if t_y2 is not None and abs(Decimal(str(rec["two_year_pct"])) - t_y2) > Decimal("1e-4"):
                        record("markets_parquet_y2_mismatch", sid, "train", task, var, f"rec y2={rec['two_year_pct']} != parquet={t_y2}")
                    else:
                        markets_stats["missing_verified"] += 1
                else:
                    if t_y2 is None or t_y10 is None:
                        record("markets_parquet_null_for_nonmissing", sid, "train", task, var, f"Parquet has null on {dt}")
                    else:
                        r_y2 = Decimal(str(rec["two_year_pct"]))
                        r_y10 = Decimal(str(rec["ten_year_pct"]))
                        r_sp = Decimal(str(rec["spread_pct"]))
                        r_bp = Decimal(str(rec["spread_bp"]))
                        exp_sp = (t_y10 - t_y2).quantize(Decimal("0.0001"))
                        exp_bp = (exp_sp * Decimal("100")).quantize(Decimal("0.01"))
                        if abs(r_y2 - t_y2) > Decimal("1e-4") or abs(r_y10 - t_y10) > Decimal("1e-4"):
                            record("markets_parquet_mismatch", sid, "train", task, var, f"{dt} rec=({r_y2},{r_y10}) != parquet=({t_y2},{t_y10})")
                        if abs(r_sp - exp_sp) > Decimal("1e-6") or abs(r_bp - exp_bp) > Decimal("1e-4"):
                            record("markets_spread_math_error", sid, "train", task, var, f"{dt} rec=({r_sp},{r_bp}) != ({exp_sp},{exp_bp})")
                        # Check curve state!
                        exp_state = "倒挂" if exp_sp < 0 else ("平坦" if exp_sp == 0 else "正常向上")
                        if rec.get("curve_state") != exp_state:
                            record("markets_curve_state_error", sid, "train", task, var,
                                   f"{dt} spread={exp_sp}: receipt curve_state={rec.get('curve_state')!r} != expected {exp_state!r}")
                        # Check wrong_claim when spread == 0!!
                        if var == "wrong_claim":
                            if exp_sp == 0:
                                record("markets_wrong_claim_zero_spread", sid, "train", task, var,
                                       f"ZERO SPREAD TRAP! User claims '0个百分点' which EQUALS 0个基点, yet assistant says 不对! user={user_text} asst={final_asst}")
                            # Check if user claimed value matches spread_bp as percentage points
                            m_cl = re.search(r"利差是([+-]?\d+(?:\.\d+)?)个百分点", user_text)
                            if m_cl and Decimal(m_cl.group(1)) == exp_sp:
                                record("markets_wrong_claim_actually_equal", sid, "train", task, var,
                                       f"User claim {m_cl.group(1)} pct pts EQUALS true spread {exp_sp}! user={user_text}")
                        markets_stats[f"state={rec.get('curve_state')}"] += 1
                        markets_stats["verified"] += 1
            else:
                record("markets_date_not_in_parquet", sid, "train", task, var, f"{dt} not found in UST parquet")

        elif task == "stress":
            if var == "missing_info":
                stress_stats["missing_info"] += 1
                if tool_calls:
                    record("stress_missing_called_tool", sid, "train", task, var, "missing_info called tool unexpectedly")
                continue
            args = json.loads(tool_calls[0]["function"]["arguments"])
            rec = json.loads(tool_msgs[0]["content"])
            pv = int(args["portfolio_value_fen"])
            ew = Decimal(str(args["equity_weight"]))
            es = Decimal(str(args["equity_shock_pct"]))
            bw = Decimal(str(args["bond_weight"]))
            bs = Decimal(str(args["bond_shock_pct"]))
            me = int(args["monthly_expense_fen"])
            rm = int(args["reserve_months"])

            if abs(ew + bw - Decimal("1")) > Decimal("1e-6"):
                record("stress_weight_sum_error", sid, "train", task, var, f"ew+bw={ew+bw} != 1")

            port_ret_dec = ew * es + bw * bs
            port_ret_pct = (port_ret_dec * Decimal("100")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            pnl_fen = int((Decimal(pv) * port_ret_dec).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            post_fen = max(0, pv + pnl_fen)
            req_res_fen = me * rm
            shortfall_fen = max(0, req_res_fen - post_fen)

            if (
                abs(Decimal(str(rec["portfolio_return_pct"])) - port_ret_pct) > Decimal("0.01")
                or int(rec["pnl_fen"]) != pnl_fen
                or int(rec["post_shock_value_fen"]) != post_fen
                or int(rec["required_reserve_fen"]) != req_res_fen
                or int(rec["shortfall_fen"]) != shortfall_fen
            ):
                record("stress_math_error", sid, "train", task, var,
                       f"Receipt {rec} != recalc ret={port_ret_pct}, pnl={pnl_fen}, post={post_fen}, req={req_res_fen}, sf={shortfall_fen}")
            else:
                stress_stats["recalc_ok"] += 1

            # Check assistant text numbers
            post_w = fmt_clean(Decimal(post_fen) / Decimal("1000000"))
            req_w = fmt_clean(Decimal(req_res_fen) / Decimal("1000000"))
            sf_w = fmt_clean(Decimal(shortfall_fen) / Decimal("1000000"))
            if f"{post_w} 万元" not in final_asst or f"应急目标 {req_w} 万元" not in final_asst:
                record("stress_answer_text_mismatch", sid, "train", task, var, f"Expected post={post_w}, req={req_w} in {final_asst}")
            if shortfall_fen > 0 and f"缺口 {sf_w} 万元" not in final_asst:
                record("stress_answer_shortfall_mismatch", sid, "train", task, var, f"Expected 缺口 {sf_w} 万元 in {final_asst}")
            if shortfall_fen == 0 and ("缺口 0 万元" not in final_asst and "无缺口" not in final_asst):
                record("stress_answer_zero_shortfall_text", sid, "train", task, var, f"Zero shortfall phrasing: {final_asst}")

            stress_stats[f"shortfall>0={shortfall_fen > 0}"] += 1
            if var == "wrong_claim" and shortfall_fen == 0:
                stress_stats["wrong_claim_zero_shortfall"] += 1
                record("stress_wrong_claim_zero_shortfall", sid, "train", task, var,
                       f"wrong_claim asks '肯定不会跌破应急目标对不对' and shortfall is actually 0! asst={final_asst}")

    # 4. Audit ALL 300 v2_dev rows (visible_turn.v2) AND cross-split leakage against v2_train
    dev_stats = Counter()
    dev_etf_dates = defaultdict(list)
    dev_user_idx: Dict[str, List[str]] = defaultdict(list)
    train_users = set(user_idx.keys())
    train_templates = defaultdict(set)
    for r in train:
        train_templates[r["task"]].add(normalize_template(get_msgs(r, "user")[0]["content"]))
    train_families = {r["familyId"] for r in train}
    train_entities = {r["entityId"] for r in train}
    train_date_buckets = {r["dateBucket"] for r in train}
    train_asof_by_task = defaultdict(set)
    for r in train:
        train_asof_by_task[r["task"]].add((r["asOf"], r["entityId"]))

    dev_template_collisions = []
    dev_date_overlaps = defaultdict(list)
    train_doc_sym_dates = {(json.loads(get_msgs(r, "tool")[0]["content"])["symbol"], r["asOf"]) for r in train if r["task"] == "documents"}
    train_mkt_dates = {r["asOf"] for r in train if r["task"] == "markets"}

    for idx, d in enumerate(dev):
        tok = d["turn_token"]
        facts = {f["name"]: f["value"] for f in d.get("visible_facts", [])}
        task = facts.get("task_domain", "unknown")
        as_of_date = facts.get("as_of_date", d["as_of"][:10])
        u = d["messages"][0]["content"]
        dev_stats[f"task={task}"] += 1
        dev_stats[f"max_questions={d.get('max_questions')}"] += 1

        if u in dev_user_idx:
            record("intra_dev_exact_user_dup", tok, "dev", task, "visible", f"Duplicate dev user prompt of {dev_user_idx[u][0]}")
        dev_user_idx[u].append(tok)

        if u in train_users:
            record("train_dev_exact_user_leak", tok, "dev", task, "visible", "Exact user prompt matches train")
        if d["account_ref"] in train_entities:
            record("train_dev_entity_leak", tok, "dev", task, "visible", f"account_ref {d['account_ref']} in train entityId")

        norm_u = normalize_template(u)
        if norm_u in train_templates[task]:
            dev_template_collisions.append({"turn_token": tok, "task": task, "template": norm_u})
            record("train_dev_template_collision", tok, "dev", task, "visible", f"Normalized template collides with train: {norm_u[:80]}")

        if task == "documents":
            inst = facts.get("instrument", "").split(".")[0]
            dev_etf_dates[inst].append(as_of_date)
            if (inst, as_of_date) in train_doc_sym_dates:
                dev_date_overlaps["documents"].append((tok, inst, as_of_date))
                record("train_dev_doc_date_overlap", tok, "dev", task, "visible", f"ETF {inst} on {as_of_date} also in train")
            if inst in OFFICIAL_ETF_FEES and as_of_date < OFFICIAL_ETF_FEES[inst]["cutoff"]:
                dev_stats[f"dev_doc_pre_cutoff_{inst}"] += 1
            if (inst, as_of_date) not in etf_close_truth:
                record("dev_doc_missing_parquet", tok, "dev", task, "visible", f"ETF {inst} {as_of_date} not in parquet")
            # Check if prompt mentions a wrong fee or wrong date
            if as_of_date not in u:
                record("dev_doc_prompt_date_mismatch", tok, "dev", task, "visible", f"as_of_date {as_of_date} not in prompt")
        elif task == "markets":
            if as_of_date in train_mkt_dates:
                dev_date_overlaps["markets"].append((tok, as_of_date))
                record("train_dev_market_date_overlap", tok, "dev", task, "visible", f"UST date {as_of_date} also in train")
            if as_of_date not in ust_truth:
                record("dev_market_missing_parquet", tok, "dev", task, "visible", f"UST {as_of_date} not in parquet")
            else:
                y2, y10 = ust_truth[as_of_date]
                if y2 is not None and y10 is not None and y10 == y2 and "个百分点" in u:
                    record("dev_market_zero_spread_wrong_claim", tok, "dev", task, "visible", f"Zero spread on {as_of_date} in prompt: {u}")

    # 5. Deep analysis of the 24 intra-train duplicates!
    dup_details = []
    for k, ids in qa_idx.items():
        if len(ids) > 1:
            rows_dup = [r for r in train if r["sampleId"] in ids]
            dup_details.append({
                "count": len(ids),
                "sampleIds": ids,
                "familyIds": [r["familyId"] for r in rows_dup],
                "task": rows_dup[0]["task"],
                "variant": rows_dup[0]["variant"],
                "user": get_msgs(rows_dup[0], "user")[0]["content"],
                "same_trace": len({trace_key(r) for r in rows_dup}) == 1,
            })

    # 6. Check near-duplicates inside train & train-dev char-3gram Jaccard
    train_tpl_counts = Counter((r["task"], r["variant"], normalize_template(get_msgs(r, "user")[0]["content"])) for r in train)

    def char_3grams(text: str) -> set[str]:
        s = "".join(text.split())
        return {s[i : i + 3] for i in range(max(0, len(s) - 2))}

    t_grams = [(r["sampleId"], r["task"], char_3grams(get_msgs(r, "user")[0]["content"])) for r in train]
    max_jaccard = 0.0
    max_jaccard_pair: Optional[Dict[str, Any]] = None
    jaccard_ge_05 = 0
    for d in dev:
        facts = {f["name"]: f["value"] for f in d.get("visible_facts", [])}
        dt = facts.get("task_domain", "unknown")
        dg = char_3grams(d["messages"][0]["content"])
        for tid, tt, tg in t_grams:
            if dt != tt:
                continue
            inter = len(dg & tg)
            if not inter:
                continue
            j = inter / len(dg | tg)
            if j > max_jaccard:
                max_jaccard = j
                max_jaccard_pair = {"dev_turn_token": d["turn_token"], "train_sample_id": tid, "task": dt, "jaccard": round(j, 4)}
            if j >= 0.5:
                jaccard_ge_05 += 1

    # 7. Check whether ALL 636 "previously unflagged" train rows have hidden issues!
    previously_flagged_ids = set()
    for cat in ("undeclared_tool_call", "documents_etf_fee_lookahead_error", "intra_train_exact_qa_dup"):
        for item in findings[cat]:
            previously_flagged_ids.add(item["sampleId"])

    newly_flagged_all = set()
    newly_flagged_outside_564 = defaultdict(list)
    for cat, items in findings.items():
        if cat in ("undeclared_tool_call", "documents_etf_fee_lookahead_error", "intra_train_exact_qa_dup"):
            continue
        for item in items:
            if item["split"] == "train":
                newly_flagged_all.add(item["sampleId"])
                if item["sampleId"] not in previously_flagged_ids:
                    newly_flagged_outside_564[cat].append(item["sampleId"])

    summary = {
        "source_integrity": {
            "v2_train_path": str(train_path),
            "v2_train_sha256": sha256_file(train_path),
            "v2_train_rows": len(train),
            "v2_dev_path": str(dev_path),
            "v2_dev_sha256": sha256_file(dev_path),
            "v2_dev_rows": len(dev),
        },
        "issue_counts": dict(sorted(issue_counts.items())),
        "previously_flagged_train_ids_count": len(previously_flagged_ids),
        "newly_discovered_issue_counts_outside_564": {k: len(set(v)) for k, v in sorted(newly_flagged_outside_564.items())},
        "total_distinct_affected_train_ids": len(previously_flagged_ids | newly_flagged_all),
        "task_stats": {
            "cash": dict(cash_stats),
            "portfolio": dict(portfolio_stats),
            "tools": dict(tools_stats),
            "documents": dict(docs_stats),
            "markets": dict(markets_stats),
            "stress": dict(stress_stats),
            "dev": dict(dev_stats),
        },
        "etf_date_ranges": {
            "train": {sym: {"count": len(dts), "min": min(dts), "max": max(dts),
                            "pre_cutoff": sum(1 for d in dts if d < OFFICIAL_ETF_FEES[sym]["cutoff"]),
                            "post_cutoff": sum(1 for d in dts if d >= OFFICIAL_ETF_FEES[sym]["cutoff"])}
                      for sym, dts in etf_date_range.items()},
            "dev": {sym: {"count": len(dts), "min": min(dts), "max": max(dts),
                          "pre_cutoff": sum(1 for d in dts if d < OFFICIAL_ETF_FEES[sym]["cutoff"]),
                          "post_cutoff": sum(1 for d in dts if d >= OFFICIAL_ETF_FEES[sym]["cutoff"])}
                    for sym, dts in dev_etf_dates.items()},
        },
        "intra_train_dup_groups": dup_details,
        "cross_split_leakage": {
            "exact_user_overlap": issue_counts.get("train_dev_exact_user_leak", 0),
            "entity_overlap": issue_counts.get("train_dev_entity_leak", 0),
            "template_collision": len(dev_template_collisions),
            "documents_date_overlap": len(dev_date_overlaps["documents"]),
            "markets_date_overlap": len(dev_date_overlaps["markets"]),
            "max_same_task_char3gram_jaccard": round(max_jaccard, 4),
            "max_jaccard_pair": max_jaccard_pair,
            "pairs_jaccard_ge_0_5": jaccard_ge_05,
        },
        "train_template_diversity": {
            f"{t}:{v}": sum(1 for (tt, vv, _), _ in train_tpl_counts.items() if tt == t and vv == v)
            for t, v in sorted({(r["task"], r["variant"]) for r in train})
        },
        "findings_samples": {k: v[:25] for k, v in sorted(findings.items())},
        "findings_all_non_bulk": {k: v for k, v in sorted(findings.items()) if len(v) <= 50},
    }

    (OUT_DIR / "forensic_audit_v2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "source_integrity": summary["source_integrity"],
        "issue_counts": summary["issue_counts"],
        "previously_flagged_train_ids_count": summary["previously_flagged_train_ids_count"],
        "newly_discovered_issue_counts_outside_564": summary["newly_discovered_issue_counts_outside_564"],
        "total_distinct_affected_train_ids": summary["total_distinct_affected_train_ids"],
        "etf_date_ranges": summary["etf_date_ranges"],
        "task_stats": summary["task_stats"],
    }, ensure_ascii=False, indent=2))
    print("\n--- NON-BULK FINDINGS ---")
    for k, v in sorted(summary["findings_all_non_bulk"].items()):
        print(f"[{k}] ({len(v)}):")
        for item in v[:10]:
            print("  ", item)


if __name__ == "__main__":
    main()

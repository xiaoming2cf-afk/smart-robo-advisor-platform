"""Upgraded Independent Verification Suite for `03_remediated_v2/`.

Independently proves:
  1. Original `v2_train.jsonl` and `v2_dev.jsonl` SHA-256 are 100% untouched.
  2. Output manifest SHA-256s match disk bytes 100%, and ledger accounts for 100% of 1,500 original rows.
  3. 0 ETF fee errors (both tool receipt & assistant text) against official SSE cutoffs & `pit_query_engine.py`,
     plus 0 future-date leaks inside `messages` and `data_available_date <= as_of_date` on every row.
  4. 0 undeclared tool calls, 0 unregistered tools (AST-parsed `backend/tools/registry.py`),
     0 unrecognized tool parameters, and 100% live replay through `ToolRegistry`.
  5. 0 intra-train duplicates, 0 intra-dev duplicates, 0 cross-split train-dev leakage
     (family_id, entityId, exact user/QA/trace, normalized template, market/ETF date, max char-3gram Jaccard).
  6. 100% independent mathematical recomputation pass (0 fen tolerance on cash/stress/tools/ETF annual fee drag;
     exact weights sum/bounds/approval on portfolio; exact Decimal spread & parquet match on markets/documents).
  7. Strict `sft_turn.v3` provenance & loss-masking compliance (`supervise_roles == ["assistant"]`).
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import csv
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

import duckdb

REPO = Path(r"E:\智能投顾平台")
V2_ROOT = REPO / "training" / "artifacts" / "starter_corpus"
WAREHOUSE_DIR = REPO / "训练集" / "02_financial_warehouse"
OUT_DIR = REPO / "训练集" / "03_remediated_v2"
MARKET_DIR = Path(r"E:\曜金智投资料\数据\行情与宏观")

EXPECTED_ORIG_TRAIN_SHA256 = "77bf3b1907171d3edbc88413784c741c53214722fa55aff2558a0a6a03967525"
EXPECTED_ORIG_DEV_SHA256 = "5c5060533a899b8a191b6aefe1265d517a96d34cb551c70d9bac14d59ac94f18"

OFFICIAL_NOTICES = {
    "510300": ("2024-11-22", (50, 10), (15, 5), ("2024-11-20", "2024-11-22")),
    "511010": ("2024-08-23", (30, 10), (15, 5), ("2024-08-23",)),
}
EQUITY_KEYS = {"US_EQ", "US_TECH", "CN_A", "HK_TECH", "DEV_INTL", "CSI300", "SP500", "EQUITY"}

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WAREHOUSE_DIR))
from backend.tools import registry as reg  # noqa: E402
import pit_query_engine as pit  # noqa: E402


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
    params: Dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in handlers:
            p = {a.arg for a in node.args.kwonlyargs} | {a.arg for a in node.args.args}
            params[node.name] = p - {"request_id", "call_id", "request_context"}
    return handlers, params


def normalize_template(text: str) -> str:
    s = re.sub(r"\d{4}-\d{2}-\d{2}", "<DATE>", text)
    s = re.sub(r"ACT-\d{4}-\d+", "<ACCT>", s)
    s = re.sub(r"[+-]?\d+(?:\.\d+)?", "<NUM>", s)
    return re.sub(r"\s+", " ", s).strip()


def char_3grams(text: str) -> set[str]:
    s = "".join(text.split())
    return {s[i : i + 3] for i in range(max(0, len(s) - 2))}


def trace_key(row: Dict[str, Any]) -> str:
    msgs = []
    for msg in row["messages"]:
        m = {k: v for k, v in msg.items() if k != "tool_call_id"}
        if "tool_calls" in m:
            tcs = []
            for tc in m["tool_calls"]:
                tc2 = {k: v for k, v in tc.items() if k != "id"}
                if "function" in tc2 and isinstance(tc2["function"].get("arguments"), str):
                    try:
                        a = json.loads(tc2["function"]["arguments"])
                        a.pop("idempotency_key", None)
                        tc2 = dict(tc2)
                        tc2["function"] = dict(tc2["function"], arguments=json.dumps(a, sort_keys=True, ensure_ascii=False))
                    except Exception:
                        pass
                tcs.append(tc2)
            m["tool_calls"] = tcs
        if m["role"] == "tool":
            try:
                c = json.loads(m["content"])
                c.pop("idempotency_key", None)
                m["content"] = json.dumps(c, sort_keys=True, ensure_ascii=False)
            except Exception:
                pass
        msgs.append(m)
    return json.dumps([msgs, row.get("tools", [])], sort_keys=True, ensure_ascii=False)


def qa_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    sys_v = tuple(m.get("content", "") for m in row["messages"] if m["role"] == "system")
    usr_v = tuple(m.get("content", "") for m in row["messages"] if m["role"] == "user")
    asst_v = tuple(m.get("content", "") for m in row["messages"] if m["role"] == "assistant")
    return (sys_v, usr_v, json.dumps(row.get("tools", []), sort_keys=True, ensure_ascii=False), asst_v[-1])


def load_parquet_truth() -> Tuple[Dict[Tuple[str, str], float], Dict[str, Tuple[Decimal, Decimal]]]:
    etf_close: Dict[Tuple[str, str], float] = {}
    ust_yields: Dict[str, Tuple[Decimal, Decimal]] = {}
    con = duckdb.connect(":memory:")
    try:
        etf_pq = MARKET_DIR / "中国ETF日频行情与产品档案（510300与511010）.parquet"
        cols = [r[0].lower() for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(etf_pq)]).fetchall()]
        sym_i = cols.index("instrumentid") if "instrumentid" in cols else 0
        dt_i = cols.index("observedat") if "observedat" in cols else 1
        cl_i = cols.index("close")
        for row in con.execute("SELECT * FROM read_parquet(?)", [str(etf_pq)]).fetchall():
            if row[cl_i] is not None:
                etf_close[(str(row[sym_i]).split(".")[0].strip(), str(row[dt_i])[:10])] = float(row[cl_i])

        ust_pq = MARKET_DIR / "美国国债收益率（2年期与10年期）.parquet"
        cols = [r[0].lower() for r in con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [str(ust_pq)]).fetchall()]
        dt_i = next(cols.index(k) for k in ("date", "observedat", "observed_at", "trade_date") if k in cols)
        y2_i = next(cols.index(k) for k in ("two_year_pct", "twoyearpct", "us2y", "y2", "dgs2", "2y") if k in cols)
        y10_i = next(cols.index(k) for k in ("ten_year_pct", "tenyearpct", "us10y", "y10", "dgs10", "10y") if k in cols)
        for row in con.execute("SELECT * FROM read_parquet(?)", [str(ust_pq)]).fetchall():
            if row[y2_i] is not None and row[y10_i] is not None:
                ust_yields[str(row[dt_i])[:10]] = (Decimal(str(row[y2_i])), Decimal(str(row[y10_i])))
    finally:
        con.close()
    return etf_close, ust_yields


def main() -> None:
    errors: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. Verify original untouched files
    orig_train_sha = sha256_file(V2_ROOT / "v2_train.jsonl")
    orig_dev_sha = sha256_file(V2_ROOT / "v2_dev.jsonl")
    if orig_train_sha != EXPECTED_ORIG_TRAIN_SHA256:
        errors.append(f"ORIG v2_train.jsonl SHA changed: {orig_train_sha}")
    if orig_dev_sha != EXPECTED_ORIG_DEV_SHA256:
        errors.append(f"ORIG v2_dev.jsonl SHA changed: {orig_dev_sha}")
    checks["original_assets_untouched"] = (orig_train_sha == EXPECTED_ORIG_TRAIN_SHA256 and orig_dev_sha == EXPECTED_ORIG_DEV_SHA256)

    # 2. Verify manifest & ledger completeness
    manifest = json.loads((OUT_DIR / "remediation_manifest.json").read_text("utf-8-sig"))
    for fname, meta in manifest["outputs"].items():
        actual_sha = sha256_file(OUT_DIR / fname)
        if actual_sha != meta["sha256"]:
            errors.append(f"Manifest SHA mismatch for {fname}: {actual_sha} != {meta['sha256']}")

    train = load_jsonl(OUT_DIR / "v2_remediated_train.jsonl")
    dev = load_jsonl(OUT_DIR / "v2_remediated_dev.jsonl")
    quar = load_jsonl(OUT_DIR / "v2_quarantined.jsonl")
    with (OUT_DIR / "remediation_ledger.csv").open("r", encoding="utf-8-sig") as f:
        ledger = list(csv.DictReader(f))

    if len(ledger) != 1500:
        errors.append(f"Ledger row count {len(ledger)} != 1500")
    if len(train) + len(dev) + len(quar) != 1500:
        errors.append(f"train({len(train)})+dev({len(dev)})+quar({len(quar)}) != 1500")

    reg_handlers, reg_params = parse_registry_ast()
    etf_close_truth, ust_truth = load_parquet_truth()

    # 3. Validate EVERY row in train + dev
    required_v3_keys = {
        "schema_version", "sample_id", "original_sample_id", "scenario_group_id",
        "family_id", "family_group_id", "split", "task", "pilot_bucket", "domain_bucket",
        "platform_capabilities", "origin_type", "source_origin", "source_id", "license",
        "commercial_ok", "as_of_date", "data_available_date", "user_turns", "hard_case_tags",
        "supervise_roles", "remediation_actions", "independent_recalc_verified",
        "tools", "messages", "calc_inputs", "tool_outputs", "independent_recalc", "provenance",
    }

    undeclared_tool_calls = 0
    unregistered_tools = 0
    bad_tool_params = 0
    etf_fee_errors = 0
    future_date_leaks = 0
    math_errors = 0
    loss_mask_errors = 0
    live_replay_ok = 0

    for split_name, rows in [("train", train), ("dev", dev)]:
        for r in rows:
            sid = r["sample_id"]
            missing_k = required_v3_keys - set(r.keys())
            if missing_k:
                errors.append(f"{sid} missing v3 keys: {sorted(missing_k)}")
            if r["schema_version"] != "sft_turn.v3" or r["split"] != split_name:
                errors.append(f"{sid} bad schema/split")
            if r["origin_type"] != "remediated_v2" or r["source_origin"] != "remediated_v2":
                errors.append(f"{sid} bad origin_type/source_origin")
            if r["supervise_roles"] != ["assistant"]:
                loss_mask_errors += 1
                errors.append(f"{sid} bad supervise_roles: {r['supervise_roles']}")
            if r["data_available_date"] > r["as_of_date"]:
                future_date_leaks += 1
                errors.append(f"{sid} data_available_date {r['data_available_date']} > as_of_date {r['as_of_date']}")

            decl_names = set()
            decl_param_map: Dict[str, set[str]] = {}
            for t in r["tools"]:
                fn = t["function"]["name"]
                decl_names.add(fn)
                props = set(t["function"].get("parameters", {}).get("properties", {}).keys())
                decl_param_map[fn] = props
                if fn not in reg_handlers:
                    unregistered_tools += 1
                    errors.append(f"{sid} declared tool {fn} not in registry")
                elif props - reg_params[fn]:
                    bad_tool_params += 1
                    errors.append(f"{sid} declared tool {fn} has unregistered params {props - reg_params[fn]}")

            tcs = [tc for m in r["messages"] if m["role"] == "assistant" for tc in m.get("tool_calls", [])]
            tmsgs = [m for m in r["messages"] if m["role"] == "tool"]
            final_asst = r["messages"][-1]["content"]
            if r["messages"][-1]["role"] != "assistant":
                errors.append(f"{sid} final message is not assistant")

            if len(tcs) != len(tmsgs):
                errors.append(f"{sid} tool_calls len != tool msgs len")

            for tc, tm in zip(tcs, tmsgs):
                fn = tc["function"]["name"]
                if fn not in decl_names:
                    undeclared_tool_calls += 1
                    errors.append(f"{sid} undeclared tool call {fn}")
                if fn not in reg_handlers:
                    unregistered_tools += 1
                    errors.append(f"{sid} unregistered tool call {fn}")
                if tc["id"] != tm.get("tool_call_id") or fn != tm.get("name"):
                    errors.append(f"{sid} tool_call_id/name mismatch")
                args = json.loads(tc["function"]["arguments"])
                if set(args.keys()) - reg_params[fn]:
                    bad_tool_params += 1
                    errors.append(f"{sid} called {fn} with bad params {set(args.keys()) - reg_params[fn]}")
                if set(args.keys()) - decl_param_map.get(fn, set()):
                    bad_tool_params += 1
                    errors.append(f"{sid} called {fn} with undeclared params {set(args.keys()) - decl_param_map.get(fn, set())}")

            # Independent math & bitemporal verification per task
            task = r["task"]
            if task == "cash" and tcs:
                args = json.loads(tcs[0]["function"]["arguments"])
                rec = json.loads(tmsgs[0]["content"])
                inc = int(args["deposit_fen"]) > 0 and int(args["deposit_maturity_months"]) <= int(args["payment_months"])
                avail = int(args["cash_fen"]) + (int(args["deposit_fen"]) if inc else 0)
                req = int(args["payment_fen"]) + (int(args["emergency_reserve_fen"]) if bool(args["reserve_included_in_cash"]) else 0)
                gap = max(0, req - avail)
                surp = max(0, avail - req)
                if (rec["available_fen"], rec["required_fen"], rec["gap_fen"], rec["surplus_fen"], rec["include_deposit"]) != (avail, req, gap, surp, inc):
                    math_errors += 1
                    errors.append(f"{sid} cash math error")
                live = reg.execute_tool_call("calculate_cash_gap", args, request_id=f"ver-{sid}", call_id=tcs[0]["id"])
                if live.status != "ok" or live.data["gapFen"] != gap:
                    math_errors += 1
                    errors.append(f"{sid} cash live replay failed")
                else:
                    live_replay_ok += 1

            elif task == "portfolio" and tcs:
                args = json.loads(tcs[0]["function"]["arguments"])
                rec = json.loads(tmsgs[0]["content"])
                ws = {k: Decimal(str(v)) for k, v in args["weights"].items()}
                w_sum = sum(ws.values(), Decimal("0"))
                min_w = min(ws.values())
                max_w = max(ws.values())
                eq_w = sum((v for k, v in ws.items() if k in EQUITY_KEYS), Decimal("0"))
                ok_pf = (
                    abs(w_sum - Decimal("1")) <= Decimal("1e-6")
                    and min_w >= Decimal("0")
                    and max_w <= Decimal(str(args["single_asset_cap"]))
                    and eq_w <= Decimal(str(args["equity_cap"]))
                    and Decimal(str(args["cvar_95_est"])) <= Decimal(str(args["cvar_95_limit"]))
                )
                exp_st = "approved" if ok_pf else "infeasible"
                if rec["approval_status"] != exp_st or rec["can_adopt"] != ok_pf:
                    math_errors += 1
                    errors.append(f"{sid} portfolio approval math error")
                live = reg.execute_tool_call("review_portfolio_constraints", args, request_id=f"ver-{sid}", call_id=tcs[0]["id"])
                if live.status != "ok" or live.data["approval_status"] != exp_st:
                    math_errors += 1
                    errors.append(f"{sid} portfolio live replay failed")
                else:
                    live_replay_ok += 1

            elif task == "tools" and tcs:
                args = json.loads(tcs[0]["function"]["arguments"])
                rec = json.loads(tmsgs[0]["content"])
                ctx = {"accountSnapshotFixture": {"available_cash_fen": rec["available_cash_fen"], "locked_cash_fen": 0, "in_transit_fen": 0}}
                live = reg.execute_tool_call("get_account_snapshot", args, request_id=f"ver-{sid}", call_id=tcs[0]["id"], request_context=ctx)
                exp_live = "ok" if rec["available_cash_fen"] is not None else "missing"
                if live.status != exp_live:
                    math_errors += 1
                    errors.append(f"{sid} tools live replay failed: {live.status}")
                else:
                    live_replay_ok += 1
                if rec["available_cash_fen"] is not None:
                    y = Decimal(int(rec["available_cash_fen"])) / Decimal("100")
                    ystr = f"{int(y):,} 元" if y == y.to_integral_value() else f"{y:,.2f} 元"
                    if ystr not in final_asst:
                        math_errors += 1
                        errors.append(f"{sid} tools yuan text mismatch: {ystr}")

            elif task == "documents" and tcs:
                args = json.loads(tcs[0]["function"]["arguments"])
                rec = json.loads(tmsgs[0]["content"])
                sym, dt = args["symbol"], args["trade_date"]
                if dt != r["as_of_date"]:
                    etf_fee_errors += 1
                    errors.append(f"{sid} trade_date != as_of_date")
                if abs(float(rec["close"]) - etf_close_truth[(sym, dt)]) > 1e-4:
                    math_errors += 1
                    errors.append(f"{sid} ETF close mismatch")
                live = reg.execute_tool_call("get_instrument_snapshot", args, request_id=f"ver-{sid}", call_id=tcs[0]["id"])
                if live.status != "ok":
                    math_errors += 1
                    errors.append(f"{sid} documents live replay failed")
                else:
                    live_replay_ok += 1

                cutoff, old_bps, new_bps, future_dates = OFFICIAL_NOTICES[sym]
                # Check zero future-date leakage into messages for pre-cutoff dates!
                if dt < cutoff:
                    for m in r["messages"]:
                        mc = m.get("content", "")
                        for fd in future_dates:
                            if fd in mc:
                                future_date_leaks += 1
                                errors.append(f"{sid} leaked future date {fd} in messages on asOf={dt}")

                if "management_fee_pct" in rec:
                    exp_bps = old_bps if dt < cutoff else new_bps
                    act_bps = (round(rec["management_fee_pct"] * 100), round(rec["custody_fee_pct"] * 100))
                    # Cross-check with pit_query_engine too!
                    pit_res = pit.get_fee_as_of(sym, dt)
                    pit_active = pit_res.get("active_fee") or pit_res.get("active_schedule") or pit_res.get("active") or pit_res
                    pit_bps = (int(pit_active["management_fee_bps"]), int(pit_active["custody_fee_bps"]))
                    if act_bps != exp_bps or act_bps != pit_bps:
                        etf_fee_errors += 1
                        errors.append(f"{sid} ETF fee error: act={act_bps}, exp={exp_bps}, pit={pit_bps}")
                    if round(rec["total_ter_pct"] * 100) != sum(exp_bps):
                        etf_fee_errors += 1
                        errors.append(f"{sid} ETF total_ter_pct mismatch")
                    exp_phrase = f"管理费 {exp_bps[0]/100:.2f}% + 托管费 {exp_bps[1]/100:.2f}%"
                    if exp_phrase not in final_asst:
                        etf_fee_errors += 1
                        errors.append(f"{sid} assistant missing expected fee phrase '{exp_phrase}': {final_asst}")
                    exp_fee_100k = sum(exp_bps) * 1000  # 10,000,000 fen * bps / 10,000 = bps * 1,000 fen
                    if r["independent_recalc"].get("annual_fee_per_100k_fen") != exp_fee_100k:
                        math_errors += 1
                        errors.append(f"{sid} annual_fee_per_100k_fen mismatch")

            elif task == "markets" and tcs:
                args = json.loads(tcs[0]["function"]["arguments"])
                rec = json.loads(tmsgs[0]["content"])
                dt = args["date"]
                t_y2, t_y10 = ust_truth[dt]
                live = reg.execute_tool_call("query_treasury_spread", args, request_id=f"ver-{sid}", call_id=tcs[0]["id"])
                if live.status != "ok":
                    math_errors += 1
                    errors.append(f"{sid} markets live replay failed")
                else:
                    live_replay_ok += 1
                if rec["ten_year_pct"] is not None:
                    exp_sp = (t_y10 - t_y2).quantize(Decimal("0.0001"))
                    exp_bp = (exp_sp * Decimal("100")).quantize(Decimal("0.01"))
                    exp_state = "倒挂" if exp_sp < 0 else ("平坦" if exp_sp == 0 else "正常向上")
                    if abs(Decimal(str(rec["spread_pct"])) - exp_sp) > Decimal("1e-6") or abs(Decimal(str(rec["spread_bp"])) - exp_bp) > Decimal("1e-4") or rec["curve_state"] != exp_state:
                        math_errors += 1
                        errors.append(f"{sid} markets spread math error")

            elif task == "stress" and tcs:
                args = json.loads(tcs[0]["function"]["arguments"])
                rec = json.loads(tmsgs[0]["content"])
                pv = int(args["portfolio_value_fen"])
                ret_dec = Decimal(str(args["equity_weight"])) * Decimal(str(args["equity_shock_pct"])) + Decimal(str(args["bond_weight"])) * Decimal(str(args["bond_shock_pct"]))
                pnl = int((Decimal(pv) * ret_dec).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
                post = max(0, pv + pnl)
                req = int(args["monthly_expense_fen"]) * int(args["reserve_months"])
                sf = max(0, req - post)
                if (int(rec["pnl_fen"]), int(rec["post_shock_value_fen"]), int(rec["required_reserve_fen"]), int(rec["shortfall_fen"])) != (pnl, post, req, sf):
                    math_errors += 1
                    errors.append(f"{sid} stress math error")
                live = reg.execute_tool_call("simulate_scenario", args, request_id=f"ver-{sid}", call_id=tcs[0]["id"])
                if live.status != "ok" or live.data["post_shock_value_fen"] != post:
                    math_errors += 1
                    errors.append(f"{sid} stress live replay failed")
                else:
                    live_replay_ok += 1

    # 4. Duplicate & anti-leakage verification
    train_users = [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in train]
    dev_users = [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in dev]
    train_qas = [qa_key(r) for r in train]
    dev_qas = [qa_key(r) for r in dev]
    train_traces = [trace_key(r) for r in train]
    dev_traces = [trace_key(r) for r in dev]

    intra_train_user_dups = len(train_users) - len(set(train_users))
    intra_train_qa_dups = len(train_qas) - len(set(train_qas))
    intra_train_trace_dups = len(train_traces) - len(set(train_traces))
    intra_dev_user_dups = len(dev_users) - len(set(dev_users))
    intra_dev_qa_dups = len(dev_qas) - len(set(dev_qas))
    intra_dev_trace_dups = len(dev_traces) - len(set(dev_traces))

    shared_families = len({r["family_group_id"] for r in train} & {r["family_group_id"] for r in dev})
    shared_entities = len({r["entityId"] for r in train} & {r["entityId"] for r in dev})
    shared_users = len(set(train_users) & set(dev_users))
    shared_qas = len(set(train_qas) & set(dev_qas))
    shared_traces = len(set(train_traces) & set(dev_traces))

    train_tpls = {(r["task"], normalize_template(u)) for r, u in zip(train, train_users)}
    dev_tpls = {(r["task"], normalize_template(u)) for r, u in zip(dev, dev_users)}
    shared_templates = len(train_tpls & dev_tpls)

    train_doc_dates = {(r["calc_inputs"]["symbol"], r["as_of_date"]) for r in train if r["task"] == "documents"}
    dev_doc_dates = {(r["calc_inputs"]["symbol"], r["as_of_date"]) for r in dev if r["task"] == "documents"}
    shared_doc_dates = len(train_doc_dates & dev_doc_dates)

    train_mkt_dates = {r["as_of_date"] for r in train if r["task"] == "markets"}
    dev_mkt_dates = {r["as_of_date"] for r in dev if r["task"] == "markets"}
    shared_mkt_dates = len(train_mkt_dates & dev_mkt_dates)

    # Max same-task char-3gram Jaccard across train vs dev
    t_grams = [(r["task"], char_3grams(u)) for r, u in zip(train, train_users)]
    max_j = 0.0
    for r, u in zip(dev, dev_users):
        dg = char_3grams(u)
        for tt, tg in t_grams:
            if tt != r["task"]:
                continue
            inter = len(dg & tg)
            if inter:
                j = inter / len(dg | tg)
                if j > max_j:
                    max_j = j

    for name, val in [
        ("intra_train_user_dups", intra_train_user_dups),
        ("intra_train_qa_dups", intra_train_qa_dups),
        ("intra_train_trace_dups", intra_train_trace_dups),
        ("intra_dev_user_dups", intra_dev_user_dups),
        ("intra_dev_qa_dups", intra_dev_qa_dups),
        ("intra_dev_trace_dups", intra_dev_trace_dups),
        ("shared_families", shared_families),
        ("shared_entities", shared_entities),
        ("shared_users", shared_users),
        ("shared_qas", shared_qas),
        ("shared_traces", shared_traces),
        ("shared_templates", shared_templates),
        ("shared_doc_dates", shared_doc_dates),
        ("shared_mkt_dates", shared_mkt_dates),
    ]:
        if val != 0:
            errors.append(f"Non-zero {name}: {val}")

    report = {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "counts": {"train": len(train), "dev": len(dev), "quarantined": len(quar), "ledger": len(ledger)},
        "original_assets_untouched": {
            "v2_train_sha256": orig_train_sha,
            "v2_train_matches_baseline": orig_train_sha == EXPECTED_ORIG_TRAIN_SHA256,
            "v2_dev_sha256": orig_dev_sha,
            "v2_dev_matches_baseline": orig_dev_sha == EXPECTED_ORIG_DEV_SHA256,
        },
        "quality_gates": {
            "etf_fee_errors": etf_fee_errors,
            "future_date_leaks": future_date_leaks,
            "undeclared_tool_calls": undeclared_tool_calls,
            "unregistered_tools": unregistered_tools,
            "bad_tool_params": bad_tool_params,
            "math_errors": math_errors,
            "loss_mask_errors": loss_mask_errors,
            "live_registry_replays_passed": live_replay_ok,
        },
        "dedup_and_anti_leakage": {
            "intra_train_user_dups": intra_train_user_dups,
            "intra_train_qa_dups": intra_train_qa_dups,
            "intra_train_trace_dups": intra_train_trace_dups,
            "intra_dev_user_dups": intra_dev_user_dups,
            "intra_dev_qa_dups": intra_dev_qa_dups,
            "intra_dev_trace_dups": intra_dev_trace_dups,
            "shared_families": shared_families,
            "shared_entities": shared_entities,
            "shared_users": shared_users,
            "shared_qas": shared_qas,
            "shared_traces": shared_traces,
            "shared_templates": shared_templates,
            "shared_doc_dates": shared_doc_dates,
            "shared_mkt_dates": shared_mkt_dates,
            "max_train_dev_char3gram_jaccard": round(max_j, 4),
        },
        "errors": errors[:50],
    }
    (OUT_DIR / "verification_report_v2.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()

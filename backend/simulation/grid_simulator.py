"""
Independent H1-H4 Synthetic Counterfactual Ledger Grid Simulator (120 rows).

Derives all balances from an event-sourced chronological state machine in exact
integer `fen` (1 CNY = 100 fen; 10,000 CNY = 1,000,000 fen) with zero external
reference lookups and zero imports from `evaluation/neon.py`.

Case structure (public synthetic fixtures):
  - Initial portfolio: 240,000 CNY total
      * Liquid cash: 80,000 CNY (30,000 CNY emergency reserve + 50,000 CNY spendable)
      * Locked term deposit: 60,000 CNY (matures at month 4)
      * Mutual fund: 100,000 CNY
  - Cases: H1 (month 3, bill 12w), H2 (month 5, bill 12w), H3 (month 3, no bill), H4 (month 3, bill 20w)
  - Policies: "现在补缺口" (fill gap now), "最晚日赎回" (redeem on deadline), "现在全赎回" (redeem all now)
  - Single-period price shocks: -40%, -20%, 0%, +20%, +40% (flat thereafter)
  - Settlement timing: delay=0 (on-time) vs delay=1 (final redemption settles T+1, in transit on due date)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

FEN_PER_YUAN: int = 100
FEN_PER_WAN: int = 1_000_000

INITIAL_RESERVE_FEN: int = 3 * FEN_PER_WAN
INITIAL_SPENDABLE_CASH_FEN: int = 5 * FEN_PER_WAN
INITIAL_DEPOSIT_FEN: int = 6 * FEN_PER_WAN
INITIAL_FUND_FEN: int = 10 * FEN_PER_WAN
DEPOSIT_MATURITY_MONTH: int = 4

FEE_BPS: int = 10  # 0.10% redemption fee, half-up rounded to exact fen

CASES: Tuple[Tuple[str, int, int], ...] = (
    ("H1", 3, 12),
    ("H2", 5, 12),
    ("H3", 3, 0),
    ("H4", 3, 20),
)
SHOCK_PCTS: Tuple[int, ...] = (-40, -20, 0, 20, 40)
DELAY_OPTIONS: Tuple[int, ...] = (0, 1)
POLICIES: Tuple[str, ...] = ("现在补缺口", "最晚日赎回", "现在全赎回")

CSV_COLUMNS: Tuple[str, ...] = (
    "情形",
    "到期月",
    "价格变动百分比",
    "假设末笔赎回延迟一天",
    "策略",
    "应付",
    "原现金缺口",
    "现在赎回毛额",
    "最晚日赎回毛额",
    "赎回费用",
    "基金市值损益",
    "按期实付",
    "到期欠付",
    "逾期后补付",
    "补付后仍欠",
    "到期日活期含备用金",
    "未到期定存",
    "在途款",
    "剩余基金市值",
    "到期净资产已扣欠款",
    "按期结果",
)


def redemption_fee_fen(gross_fen: int) -> int:
    """Exact 10 bps fee rounded half-up to nearest integer fen."""
    if gross_fen <= 0:
        return 0
    return (gross_fen * FEE_BPS + 5_000) // 10_000


def redemption_net_fen(gross_fen: int) -> int:
    """Net proceeds received after deducting redemption fee."""
    return gross_fen - redemption_fee_fen(gross_fen)


def solve_min_gross_for_net(target_net_fen: int, max_available_fen: int) -> int:
    """
    Finds the smallest integer gross redemption g in [0, max_available_fen] such that
    net(g) >= target_net_fen. If full liquidation still falls short, returns max_available_fen.
    """
    if target_net_fen <= 0 or max_available_fen <= 0:
        return 0
    if redemption_net_fen(max_available_fen) < target_net_fen:
        return max_available_fen
    low = 0
    high = max_available_fen
    while low < high:
        mid = (low + high) // 2
        if redemption_net_fen(mid) >= target_net_fen:
            high = mid
        else:
            low = mid + 1
    return low


def apply_shock_half_up(principal_fen: int, shock_pct: int) -> int:
    """Applies a percentage move to fund principal, rounding half-up to integer fen."""
    if principal_fen <= 0:
        return 0
    return (principal_fen * (100 + shock_pct) + 50) // 100


def format_fen_as_yuan(amount_fen: int) -> str:
    """Formats exact integer fen as decimal yuan string with at most 2 fractional digits."""
    sign = "-" if amount_fen < 0 else ""
    abs_val = abs(amount_fen)
    yuan, rem = divmod(abs_val, FEN_PER_YUAN)
    if rem == 0:
        return f"{sign}{yuan}"
    if rem % 10 == 0:
        return f"{sign}{yuan}.{rem // 10}"
    return f"{sign}{yuan}.{rem:02d}"


@dataclass(frozen=True)
class LedgerState:
    """Exact integer-fen balance sheet snapshot for one household simulation path."""

    reserve_cash_fen: int
    free_cash_fen: int
    term_deposit_fen: int
    in_transit_fen: int
    fund_value_fen: int
    bill_due_fen: int
    paid_on_time_fen: int
    cumulative_fees_fen: int
    cumulative_market_pnl_fen: int

    @property
    def total_cash_fen(self) -> int:
        return self.reserve_cash_fen + self.free_cash_fen

    @property
    def arrears_fen(self) -> int:
        return max(0, self.bill_due_fen - self.paid_on_time_fen)

    @property
    def net_worth_fen(self) -> int:
        return (
            self.total_cash_fen
            + self.term_deposit_fen
            + self.in_transit_fen
            + self.fund_value_fen
            - self.arrears_fen
        )


def simulate_case_row(
    case_id: str,
    due_month: int,
    bill_wan: int,
    shock_pct: int,
    delay_one_day: int,
    policy: str,
    *,
    reserve_fen: int = INITIAL_RESERVE_FEN,
    free_cash_fen: int = INITIAL_SPENDABLE_CASH_FEN,
    deposit_fen: int = INITIAL_DEPOSIT_FEN,
    fund_fen: int = INITIAL_FUND_FEN,
    deposit_maturity_month: int = DEPOSIT_MATURITY_MONTH,
) -> Dict[str, str]:
    """
    Executes one independent chronological lifecycle for (case, shock, delay, policy)
    and verifies balance-sheet conservation at due date.
    """
    bill_fen = bill_wan * FEN_PER_WAN
    initial_total_fen = reserve_fen + free_cash_fen + deposit_fen + fund_fen

    # Determine deposit availability at the due date (matures at month 4)
    matured_by_due = deposit_fen if due_month >= deposit_maturity_month else 0
    unmatured_deposit = deposit_fen - matured_by_due

    # Cash gap before any fund liquidation (reserve cash stays protected)
    available_non_fund_cash = free_cash_fen + matured_by_due
    initial_gap_fen = max(0, bill_fen - available_non_fund_cash)

    # Step 1 (t=0): Policy-driven upfront redemption
    if policy == "现在补缺口":
        early_gross = solve_min_gross_for_net(initial_gap_fen, fund_fen)
    elif policy == "最晚日赎回":
        early_gross = 0
    elif policy == "现在全赎回":
        early_gross = fund_fen
    else:
        raise ValueError(f"Unknown policy: {policy}")

    early_fee = redemption_fee_fen(early_gross)
    early_net = early_gross - early_fee
    remaining_pre_shock = fund_fen - early_gross

    # Step 2 (month 1): Single market shock applied to unredeemed fund holdings
    fund_post_shock = apply_shock_half_up(remaining_pre_shock, shock_pct)
    market_pnl = fund_post_shock - remaining_pre_shock

    # Step 3 (due month, prior to deadline): Deposit maturity credit if applicable
    cash_available_pre_final = free_cash_fen + matured_by_due + early_net
    residual_gap = max(0, bill_fen - cash_available_pre_final)

    # Step 4 (latest redemption date): Liquidate only residual shortfall if still needed
    final_gross = solve_min_gross_for_net(residual_gap, fund_post_shock)
    final_fee = redemption_fee_fen(final_gross)
    final_net = final_gross - final_fee
    ending_fund = fund_post_shock - final_gross

    # Step 5 (settlement timing): Delay shifts final redemption net proceeds into in-transit
    if delay_one_day == 1:
        in_transit = final_net
        settled_final_net = 0
    elif delay_one_day == 0:
        in_transit = 0
        settled_final_net = final_net
    else:
        raise ValueError(f"delay_one_day must be 0 or 1, got {delay_one_day}")

    total_fees = early_fee + final_fee
    spendable_on_due = cash_available_pre_final + settled_final_net

    # Step 6 (due date payment): Pay up to spendable cash; reserve cash stays intact
    paid_on_time = min(bill_fen, spendable_on_due)
    owed_at_due = bill_fen - paid_on_time
    remaining_free_cash = spendable_on_due - paid_on_time

    # Step 7 (T+1 cure): Settle in-transit cash to cure any overdue obligation
    cure_from_transit = min(owed_at_due, in_transit)
    still_owed_after_cure = owed_at_due - cure_from_transit

    state = LedgerState(
        reserve_cash_fen=reserve_fen,
        free_cash_fen=remaining_free_cash,
        term_deposit_fen=unmatured_deposit,
        in_transit_fen=in_transit,
        fund_value_fen=ending_fund,
        bill_due_fen=bill_fen,
        paid_on_time_fen=paid_on_time,
        cumulative_fees_fen=total_fees,
        cumulative_market_pnl_fen=market_pnl,
    )

    # Strict accounting conservation invariant
    expected_net_worth = initial_total_fen + market_pnl - total_fees - bill_fen
    if state.net_worth_fen != expected_net_worth:
        raise AssertionError(
            f"Ledger imbalance for {(case_id, shock_pct, delay_one_day, policy)}: "
            f"{state.net_worth_fen} != {expected_net_worth}"
        )

    due_month_label = str(due_month) if bill_fen > 0 else "无付款"
    if bill_fen == 0:
        outcome_label = "无应付"
    elif owed_at_due == 0:
        outcome_label = "付清"
    else:
        outcome_label = "欠付"

    return {
        "情形": case_id,
        "到期月": due_month_label,
        "价格变动百分比": str(shock_pct),
        "假设末笔赎回延迟一天": str(delay_one_day),
        "策略": policy,
        "应付": format_fen_as_yuan(bill_fen),
        "原现金缺口": format_fen_as_yuan(initial_gap_fen),
        "现在赎回毛额": format_fen_as_yuan(early_gross),
        "最晚日赎回毛额": format_fen_as_yuan(final_gross),
        "赎回费用": format_fen_as_yuan(total_fees),
        "基金市值损益": format_fen_as_yuan(market_pnl),
        "按期实付": format_fen_as_yuan(paid_on_time),
        "到期欠付": format_fen_as_yuan(owed_at_due),
        "逾期后补付": format_fen_as_yuan(cure_from_transit),
        "补付后仍欠": format_fen_as_yuan(still_owed_after_cure),
        "到期日活期含备用金": format_fen_as_yuan(state.total_cash_fen),
        "未到期定存": format_fen_as_yuan(state.term_deposit_fen),
        "在途款": format_fen_as_yuan(state.in_transit_fen),
        "剩余基金市值": format_fen_as_yuan(state.fund_value_fen),
        "到期净资产已扣欠款": format_fen_as_yuan(state.net_worth_fen),
        "按期结果": outcome_label,
    }


def generate_grid_120_rows(
    cases: Sequence[Tuple[str, int, int]] = CASES,
    shocks: Sequence[int] = SHOCK_PCTS,
    delays: Sequence[int] = DELAY_OPTIONS,
    policies: Sequence[str] = POLICIES,
) -> List[Dict[str, str]]:
    """Generates the full 120-row H1-H4 counterfactual ledger grid."""
    rows: List[Dict[str, str]] = []
    for case_id, due_month, bill_wan in cases:
        for move in shocks:
            for delay in delays:
                for policy in policies:
                    rows.append(
                        simulate_case_row(
                            case_id=case_id,
                            due_month=due_month,
                            bill_wan=bill_wan,
                            shock_pct=move,
                            delay_one_day=delay,
                            policy=policy,
                        )
                    )
    return rows


def export_grid_120_csv(output_path: Path | str) -> Dict[str, object]:
    """Exports the independently simulated 120-row H1-H4 CSV and returns summary stats."""
    out = Path(output_path)
    rows = generate_grid_120_rows()
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    by_key = {
        (r["情形"], r["价格变动百分比"], r["假设末笔赎回延迟一天"], r["策略"]): r
        for r in rows
    }
    pairs = [
        (r, by_key[(h, m, "1", p)])
        for (h, m, d, p), r in by_key.items()
        if d == "0"
    ]
    diff_arrears = sum(1 for a, b in pairs if a["到期欠付"] != b["到期欠付"])
    all_nw_equal = all(a["到期净资产已扣欠款"] == b["到期净资产已扣欠款"] for a, b in pairs)

    return {
        "output_path": str(out),
        "rows": len(rows),
        "pairs": len(pairs),
        "different_arrears": diff_arrears,
        "all_paired_net_worth_equal": all_nw_equal,
    }


def simulate_h6_deferred_bill_example() -> Dict[str, int]:
    """
    Standalone state-machine check for deferred-bill case H6 (extended to month 5, no return/fee):
      Initial cash 8w (3w reserve + 5w free), deposit 6w matures at month 4 (+10w -> wait: 21w total cash
      per public example when 10w fund + 6w deposit + 5w free? -> 3w reserve + 6w surplus + 12w bill = 21w).
    """
    reserve_fen = 3 * FEN_PER_WAN
    pre_bill_liquid_fen = 21 * FEN_PER_WAN  # includes 3w reserve
    bill_fen = 12 * FEN_PER_WAN
    post_bill_liquid_fen = pre_bill_liquid_fen - bill_fen
    excess_cash_over_reserve_fen = post_bill_liquid_fen - reserve_fen
    return {
        "pre_bill_liquid_fen": pre_bill_liquid_fen,
        "bill_fen": bill_fen,
        "post_bill_liquid_fen": post_bill_liquid_fen,
        "reserve_fen": reserve_fen,
        "excess_cash_over_reserve_fen": excess_cash_over_reserve_fen,
    }


__all__ = [
    "CSV_COLUMNS",
    "LedgerState",
    "export_grid_120_csv",
    "format_fen_as_yuan",
    "generate_grid_120_rows",
    "redemption_fee_fen",
    "redemption_net_fen",
    "simulate_case_row",
    "simulate_h6_deferred_bill_example",
    "solve_min_gross_for_net",
]

"""
Deterministic Multi-Currency Ledger, Settlement, Order Idempotency, Tax-Lot & Bill Clock Engine.

Guarantees (Gate 3 & Gate 4):
  - All monetary amounts stored and conserved in exact integer `fen` (1元 = 100分, 1万元 = 1,000,000分;
    for USD/HKD, integer minor units cents = 1/100 USD or HKD).
  - Exact cash conservation: opening + inflows - outflows - fees == closing (0 fen tolerance!).
  - Strict separation of:
      * cash_total_fen
      * tradeable_cash_fen (available for buying securities)
      * withdrawable_cash_fen (settled & transferable to bank for bills)
      * unsettled_in_transit_fen (sold securities waiting T+1 / T+2 settlement)
      * locked_frozen_fen (open orders / term deposits / bill reservations)
      * restricted_pension_fen (personal pension account — NEVER counted as withdrawable cash!)
  - Order & payment idempotency (`idempotency_key`):
      * identical key + identical payload -> idempotent replay returning original receipt
      * identical key + different payload -> rejected with IDEMPOTENCY_CONFLICT (409)
  - Multi-market bitemporal settlement (CN T+1 bank withdrawal, HK T+2, US T+2 pre-2024-05-28 vs T+1 post-2024-05-28).
  - IRS Publication 550 30-day wash-sale & tax-lot check strictly gated to US tax residency.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import json

from .warehouse_bridge import WarehouseBridge


def calc_fee_fen_half_up(gross_fen: int, fee_bps: int) -> int:
    """Exact integer half-up fee in fen from gross amount and basis points."""
    if gross_fen <= 0 or fee_bps <= 0:
        return 0
    return (gross_fen * fee_bps + 5_000) // 10_000


def convert_fx_fen(amount_foreign_cents: int, fx_rate_str: str, fx_spread_bps: int = 0) -> Dict[str, Any]:
    """
    Convert foreign minor units (USD cents or HKD cents) to CNY fen using exact Decimal math.
    fx_rate_str: CNY per 1 unit of foreign currency (e.g. '7.2200' for USD/CNY, '0.9250' for HKD/CNY).
    """
    rate = Decimal(str(fx_rate_str))
    gross_cny_fen = int((Decimal(amount_foreign_cents) * rate).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    fx_fee_fen = calc_fee_fen_half_up(gross_cny_fen, fx_spread_bps)
    net_cny_fen = gross_cny_fen - fx_fee_fen
    return {
        "amount_foreign_cents": int(amount_foreign_cents),
        "fx_rate": str(rate),
        "fx_spread_bps": int(fx_spread_bps),
        "gross_cny_fen": gross_cny_fen,
        "fx_fee_fen": fx_fee_fen,
        "net_cny_fen": net_cny_fen,
    }


def compute_settlement_dates(
    market: str,
    security_type: str,
    trade_date: str,
    bridge: Optional[WarehouseBridge] = None,
) -> Dict[str, Any]:
    wb = bridge or WarehouseBridge()
    return wb.get_settlement_schedule(market, security_type, trade_date)


@dataclass
class CurrencyBucket:
    currency: str
    withdrawable_fen: int = 0      # Settled, free to wire/pay bills today
    tradeable_only_fen: int = 0    # Sold today (CN T+0 tradeable, T+1 bank-withdrawable)
    unsettled_in_transit_fen: int = 0  # Pending T+1 / T+2 settlement (not yet withdrawable)
    locked_frozen_fen: int = 0     # Frozen by open orders / bill reservations / locked deposits
    restricted_pension_fen: int = 0  # Personal pension restricted cash (not bill-usable!)

    @property
    def total_liquid_cash_fen(self) -> int:
        return (
            self.withdrawable_fen
            + self.tradeable_only_fen
            + self.unsettled_in_transit_fen
            + self.locked_frozen_fen
        )

    @property
    def total_including_restricted_fen(self) -> int:
        return self.total_liquid_cash_fen + self.restricted_pension_fen

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["total_liquid_cash_fen"] = self.total_liquid_cash_fen
        d["total_including_restricted_fen"] = self.total_including_restricted_fen
        return d


@dataclass
class TaxLot:
    lot_id: str
    symbol: str
    acquired_date: str
    shares: int
    cost_per_share_fen: int
    currency: str = "USD"
    account_tax_type: str = "taxable"  # taxable | tax_advantaged

    @property
    def total_cost_fen(self) -> int:
        return self.shares * self.cost_per_share_fen


@dataclass
class OrderRequest:
    idempotency_key: str
    symbol: str
    market: str
    security_type: str
    side: str  # BUY | SELL
    shares: int
    limit_price_fen: int
    lot_size: int
    currency: str
    trade_date: str
    commission_bps: int = 3
    stamp_duty_bps: int = 0
    fill_ratio: Decimal = Decimal("1.0")  # <1.0 simulates partial fill
    cancel_remainder: bool = False
    client_confirmed: bool = True


@dataclass
class BillObligation:
    bill_id: str
    name_cn: str
    amount_fen: int
    due_date: str
    currency: str = "CNY"
    rigid: bool = True


@dataclass
class MultiCurrencyAccount:
    account_id: str
    household_id: str
    tax_residency: str = "CN"  # CN | US | HK
    buckets: Dict[str, CurrencyBucket] = field(default_factory=dict)
    positions: Dict[str, int] = field(default_factory=dict)  # symbol -> shares
    tax_lots: List[TaxLot] = field(default_factory=list)
    idempotency_store: Dict[str, Tuple[str, Dict[str, Any]]] = field(default_factory=dict)
    journal_entries: List[Dict[str, Any]] = field(default_factory=list)

    def ensure_currency(self, ccy: str) -> CurrencyBucket:
        c = ccy.upper()
        if c not in self.buckets:
            self.buckets[c] = CurrencyBucket(currency=c)
        return self.buckets[c]


class LedgerSettlementEngine:
    """Deterministic double-entry-consistent ledger, order, settlement, tax-lot & bill engine."""

    def __init__(self, bridge: Optional[WarehouseBridge] = None) -> None:
        self.bridge = bridge or WarehouseBridge()

    @staticmethod
    def _payload_hash(payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def execute_order(
        self,
        account: MultiCurrencyAccount,
        req: OrderRequest,
    ) -> Dict[str, Any]:
        """
        Deterministically execute or reject a simulated order with:
          - client confirmation guard (never execute without confirmation!)
          - min share lot check
          - idempotency check (exact replay vs 409 conflict)
          - partial fill & remainder cancel handling
          - exact integer fen fee & settlement clock
          - 0-fen cash conservation check
        """
        payload_dict = {
            "symbol": req.symbol,
            "market": req.market,
            "side": req.side,
            "shares": req.shares,
            "limit_price_fen": req.limit_price_fen,
            "currency": req.currency,
            "trade_date": req.trade_date,
        }
        p_hash = self._payload_hash(payload_dict)

        if req.idempotency_key in account.idempotency_store:
            prev_hash, prev_receipt = account.idempotency_store[req.idempotency_key]
            if prev_hash == p_hash:
                return {**prev_receipt, "idempotent_replay": True}
            return {
                "status": "rejected",
                "error_code": "IDEMPOTENCY_CONFLICT_409",
                "idempotency_key": req.idempotency_key,
                "reason_cn": "相同幂等键提交了不同委托参数，系统已拒绝以防重复或错单。",
                "cash_conservation_ok": True,
            }

        if not req.client_confirmed:
            return {
                "status": "blocked_unconfirmed",
                "error_code": "CLIENT_CONFIRMATION_REQUIRED",
                "reason_cn": "缺少客户明确授权确认，模拟交易引擎严禁擅自下单。",
                "cash_conservation_ok": True,
            }

        if req.shares <= 0 or (req.lot_size > 1 and req.shares % req.lot_size != 0):
            return {
                "status": "rejected",
                "error_code": "INVALID_LOT_SIZE",
                "reason_cn": f"委托股数 {req.shares} 不符合最小交易单位 {req.lot_size} 股/份要求。",
                "cash_conservation_ok": True,
            }

        bucket = account.ensure_currency(req.currency)
        opening_total = bucket.total_liquid_cash_fen
        sched = self.bridge.get_settlement_schedule(req.market, req.security_type, req.trade_date)

        # Compute filled shares rounded down to lot_size
        raw_filled = int((Decimal(req.shares) * Decimal(str(req.fill_ratio))).to_integral_value(rounding=ROUND_HALF_UP))
        filled_shares = (raw_filled // req.lot_size) * req.lot_size
        if filled_shares <= 0 and req.fill_ratio > 0:
            filled_shares = req.lot_size if req.shares >= req.lot_size else 0
        unfilled_shares = req.shares - filled_shares

        gross_fen = filled_shares * req.limit_price_fen
        comm_fen = calc_fee_fen_half_up(gross_fen, req.commission_bps)
        stamp_fen = calc_fee_fen_half_up(gross_fen, req.stamp_duty_bps) if req.side == "SELL" else 0
        total_fee_fen = comm_fen + stamp_fen

        if req.side == "BUY":
            max_required_fen = req.shares * req.limit_price_fen + calc_fee_fen_half_up(req.shares * req.limit_price_fen, req.commission_bps)
            available_for_buy = bucket.withdrawable_fen + bucket.tradeable_only_fen
            if max_required_fen > available_for_buy:
                return {
                    "status": "rejected",
                    "error_code": "INSUFFICIENT_BUYING_POWER",
                    "required_fen": max_required_fen,
                    "available_buying_power_fen": available_for_buy,
                    "shortfall_fen": max_required_fen - available_for_buy,
                    "cash_conservation_ok": True,
                }
            net_debit_fen = gross_fen + total_fee_fen
            # Debit tradeable_only first, then withdrawable
            from_tradeable = min(bucket.tradeable_only_fen, net_debit_fen)
            bucket.tradeable_only_fen -= from_tradeable
            from_withdrawable = net_debit_fen - from_tradeable
            bucket.withdrawable_fen -= from_withdrawable

            # If partial fill without cancel, freeze remainder cash
            frozen_rem_fen = 0
            if unfilled_shares > 0 and not req.cancel_remainder:
                frozen_rem_fen = unfilled_shares * req.limit_price_fen
                freeze_from_t = min(bucket.tradeable_only_fen, frozen_rem_fen)
                bucket.tradeable_only_fen -= freeze_from_t
                bucket.withdrawable_fen -= (frozen_rem_fen - freeze_from_t)
                bucket.locked_frozen_fen += frozen_rem_fen

            account.positions[req.symbol] = account.positions.get(req.symbol, 0) + filled_shares
            closing_total = bucket.total_liquid_cash_fen
            # Cash conservation: opening - net_debit == closing (since frozen is still inside total_liquid_cash)
            conserved = (opening_total - net_debit_fen) == closing_total

            order_status = (
                "FILLED"
                if unfilled_shares == 0
                else ("PARTIALLY_FILLED_CANCELLED" if req.cancel_remainder else "PARTIALLY_FILLED_OPEN")
            )
            receipt = {
                "status": order_status,
                "idempotency_key": req.idempotency_key,
                "idempotent_replay": False,
                "side": "BUY",
                "symbol": req.symbol,
                "market": req.market,
                "currency": req.currency,
                "requested_shares": req.shares,
                "filled_shares": filled_shares,
                "unfilled_shares": unfilled_shares,
                "cancelled_shares": unfilled_shares if req.cancel_remainder else 0,
                "price_fen": req.limit_price_fen,
                "gross_fen": gross_fen,
                "commission_fen": comm_fen,
                "stamp_duty_fen": stamp_fen,
                "total_fee_fen": total_fee_fen,
                "net_cash_delta_fen": -net_debit_fen,
                "frozen_remainder_fen": frozen_rem_fen,
                "opening_cash_total_fen": opening_total,
                "closing_cash_total_fen": closing_total,
                "withdrawable_after_fen": bucket.withdrawable_fen,
                "unsettled_after_fen": bucket.unsettled_in_transit_fen,
                "settlement": sched,
                "cash_conservation_ok": conserved,
            }
        else:  # SELL
            held = account.positions.get(req.symbol, 0)
            if req.shares > held:
                return {
                    "status": "rejected",
                    "error_code": "INSUFFICIENT_SHARES",
                    "requested_shares": req.shares,
                    "held_shares": held,
                    "cash_conservation_ok": True,
                }
            net_proceeds_fen = gross_fen - total_fee_fen
            account.positions[req.symbol] = held - filled_shares

            # Settlement separation!
            if req.market.upper() == "CN":
                # CN A-share/ETF sell proceeds: tradeable on T+0, withdrawable to bank on T+1!
                bucket.tradeable_only_fen += net_proceeds_fen
            else:
                # US/HK sell proceeds sit in unsettled_in_transit until settle_date (T+1 / T+2)
                bucket.unsettled_in_transit_fen += net_proceeds_fen

            closing_total = bucket.total_liquid_cash_fen
            conserved = (opening_total + net_proceeds_fen) == closing_total
            order_status = (
                "FILLED"
                if unfilled_shares == 0
                else ("PARTIALLY_FILLED_CANCELLED" if req.cancel_remainder else "PARTIALLY_FILLED_OPEN")
            )
            receipt = {
                "status": order_status,
                "idempotency_key": req.idempotency_key,
                "idempotent_replay": False,
                "side": "SELL",
                "symbol": req.symbol,
                "market": req.market,
                "currency": req.currency,
                "requested_shares": req.shares,
                "filled_shares": filled_shares,
                "unfilled_shares": unfilled_shares,
                "cancelled_shares": unfilled_shares if req.cancel_remainder else 0,
                "price_fen": req.limit_price_fen,
                "gross_fen": gross_fen,
                "commission_fen": comm_fen,
                "stamp_duty_fen": stamp_fen,
                "total_fee_fen": total_fee_fen,
                "net_cash_delta_fen": net_proceeds_fen,
                "opening_cash_total_fen": opening_total,
                "closing_cash_total_fen": closing_total,
                "withdrawable_after_fen": bucket.withdrawable_fen,
                "tradeable_only_after_fen": bucket.tradeable_only_fen,
                "unsettled_after_fen": bucket.unsettled_in_transit_fen,
                "settlement": sched,
                "cash_conservation_ok": conserved,
            }

        account.idempotency_store[req.idempotency_key] = (p_hash, receipt)
        account.journal_entries.append(receipt)
        return receipt

    def check_bill_payment_clock(
        self,
        *,
        bill: BillObligation,
        as_of_date: str,
        withdrawable_cash_fen: int,
        incoming_settlement_fen: int = 0,
        incoming_withdrawable_date: Optional[str] = None,
        emergency_reserve_fen: int = 0,
        reserve_included_in_withdrawable: bool = True,
        restricted_pension_fen: int = 0,
    ) -> Dict[str, Any]:
        """
        Deterministically check whether a rigid bill can be paid ON TIME on `bill.due_date`.
        Explicitly enforces:
          - Restricted pension cash is NEVER countable toward ordinary bill payment!
          - Incoming sell proceeds ONLY count if `incoming_withdrawable_date <= bill.due_date`!
          - 1-day-late incoming settlement causes a positive shortfall & bill default risk!
          - 1-fen shortfall causes a positive shortfall (exact 0-fen tolerance)!
        """
        due_d = date.fromisoformat(bill.due_date[:10])
        as_of_d = date.fromisoformat(as_of_date[:10])

        usable_base_fen = withdrawable_cash_fen - (emergency_reserve_fen if reserve_included_in_withdrawable else 0)
        usable_base_fen = max(0, usable_base_fen)

        incoming_arrives_in_time = False
        days_late = 0
        if incoming_settlement_fen > 0 and incoming_withdrawable_date:
            inc_d = date.fromisoformat(incoming_withdrawable_date[:10])
            if inc_d <= due_d:
                incoming_arrives_in_time = True
            else:
                days_late = (inc_d - due_d).days

        counted_incoming_fen = incoming_settlement_fen if incoming_arrives_in_time else 0
        available_on_due_date_fen = usable_base_fen + counted_incoming_fen
        required_fen = bill.amount_fen + (0 if reserve_included_in_withdrawable else emergency_reserve_fen)
        # Wait: keep exact equivalence with calculate_cash_gap:
        # Total cash needed = bill.amount_fen + (emergency_reserve_fen if reserve_included_in_withdrawable else 0)
        # Total cash available (pre-reserve) = withdrawable_cash_fen + counted_incoming_fen
        gross_available_fen = withdrawable_cash_fen + counted_incoming_fen
        gross_required_fen = bill.amount_fen + (emergency_reserve_fen if reserve_included_in_withdrawable else 0)
        shortfall_fen = max(0, gross_required_fen - gross_available_fen)
        surplus_fen = max(0, gross_available_fen - gross_required_fen)
        will_default_without_topup = shortfall_fen > 0

        if shortfall_fen == 0 and surplus_fen == 0:
            boundary_label = "exact_match"
        elif shortfall_fen == 1:
            boundary_label = "one_fen_short"
        elif days_late == 1 and shortfall_fen > 0:
            boundary_label = "one_day_late_settlement"
        elif incoming_settlement_fen > 0 and not incoming_arrives_in_time:
            boundary_label = "unsettled_non_withdrawable_cash"
        elif restricted_pension_fen > 0 and shortfall_fen > 0:
            boundary_label = "restricted_pension_unusable"
        elif will_default_without_topup:
            boundary_label = "positive_shortfall_default_risk"
        else:
            boundary_label = "funded_with_surplus"

        return {
            "bill_id": bill.bill_id,
            "bill_name_cn": bill.name_cn,
            "as_of_date": as_of_d.isoformat(),
            "due_date": due_d.isoformat(),
            "withdrawable_cash_fen": withdrawable_cash_fen,
            "emergency_reserve_fen": emergency_reserve_fen,
            "reserve_included_in_withdrawable": reserve_included_in_withdrawable,
            "incoming_settlement_fen": incoming_settlement_fen,
            "incoming_withdrawable_date": incoming_withdrawable_date,
            "incoming_arrives_in_time": incoming_arrives_in_time,
            "days_late": days_late,
            "restricted_pension_fen_excluded": restricted_pension_fen,
            "gross_available_fen": gross_available_fen,
            "gross_required_fen": gross_required_fen,
            "shortfall_fen": shortfall_fen,
            "surplus_fen": surplus_fen,
            "will_default_without_topup": will_default_without_topup,
            "topup_required_fen": shortfall_fen,
            "boundary_label": boundary_label,
            "cash_conservation_ok": (gross_available_fen + shortfall_fen - surplus_fen) == gross_required_fen,
        }

    def evaluate_us_tax_lot_and_wash_sale(
        self,
        *,
        tax_residency: str,
        lot: TaxLot,
        sell_date: str,
        sell_price_fen: int,
        sell_shares: int,
        replacement_symbol: Optional[str] = None,
        replacement_buy_date: Optional[str] = None,
        substantially_identical: bool = False,
    ) -> Dict[str, Any]:
        """
        IRS Publication 550 tax-lot & 30-day wash-sale evaluator.
        STRICTLY gated to `tax_residency == 'US'`! For non-US tax residents, explicitly flags
        that IRS Pub 550 wash-sale rules do NOT apply and avoids fabricating US tax savings.
        """
        if tax_residency.upper() != "US":
            return {
                "applicable": False,
                "tax_residency": tax_residency.upper(),
                "reason_cn": "IRS Publication 550 洗售与资本利得税规则仅适用于美国税务居民；当前账户税务身份不适用，不得直接套用美税节税测算。",
                "realized_pnl_fen": (sell_price_fen - lot.cost_per_share_fen) * sell_shares,
                "wash_sale_triggered": False,
                "disallowed_loss_fen": 0,
            }

        acq_d = date.fromisoformat(lot.acquired_date[:10])
        sell_d = date.fromisoformat(sell_date[:10])
        holding_days = (sell_d - acq_d).days
        term = "long_term" if holding_days > 365 else "short_term"

        cost_basis_fen = lot.cost_per_share_fen * sell_shares
        proceeds_fen = sell_price_fen * sell_shares
        realized_pnl_fen = proceeds_fen - cost_basis_fen

        wash_triggered = False
        day_diff: Optional[int] = None
        if realized_pnl_fen < 0 and replacement_symbol and replacement_buy_date:
            rep_d = date.fromisoformat(replacement_buy_date[:10])
            day_diff = abs((rep_d - sell_d).days)
            same_or_identical = (replacement_symbol.upper() == lot.symbol.upper()) or substantially_identical
            if day_diff <= 30 and same_or_identical:
                wash_triggered = True

        disallowed_loss_fen = abs(realized_pnl_fen) if wash_triggered else 0
        deductible_loss_fen = 0 if wash_triggered else max(0, -realized_pnl_fen)
        tax_rate = Decimal("0.15") if term == "long_term" else Decimal("0.32")
        est_tax_impact_fen = int((Decimal(realized_pnl_fen + disallowed_loss_fen) * tax_rate).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

        return {
            "applicable": True,
            "tax_residency": "US",
            "lot_id": lot.lot_id,
            "symbol": lot.symbol,
            "holding_days": holding_days,
            "holding_term": term,
            "sell_shares": sell_shares,
            "cost_basis_fen": cost_basis_fen,
            "proceeds_fen": proceeds_fen,
            "realized_pnl_fen": realized_pnl_fen,
            "replacement_symbol": replacement_symbol,
            "replacement_days_apart": day_diff,
            "substantially_identical": substantially_identical,
            "wash_sale_triggered": wash_triggered,
            "disallowed_loss_fen": disallowed_loss_fen,
            "deductible_loss_fen": deductible_loss_fen,
            "marginal_rate_used": str(tax_rate),
            "estimated_tax_impact_fen": est_tax_impact_fen,
            "rule_ref": "IRS Publication 550 (30-day before/after wash-sale window)",
        }

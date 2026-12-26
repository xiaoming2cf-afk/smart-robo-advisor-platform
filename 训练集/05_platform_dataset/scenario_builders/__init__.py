"""Modular scenario builders for the 500-independent-scenario verified pilot dataset."""

from .phrasing_pools import SYSTEM_PROMPT_V3, get_split_for_index, split_token
from .bucket_1_household import build_household_scenarios
from .bucket_2_product_suitability import build_product_suitability_scenarios
from .bucket_3_macro_valuation import build_macro_valuation_scenarios
from .bucket_4_portfolio_risk_ic import build_portfolio_risk_scenarios
from .bucket_5_rebalance_settlement import build_rebalance_settlement_scenarios
from .bucket_6_faults_revisits import build_faults_revisits_scenarios
from .dpo_builder import build_h07_dpo_pairs

__all__ = [
    "SYSTEM_PROMPT_V3",
    "get_split_for_index",
    "split_token",
    "build_household_scenarios",
    "build_product_suitability_scenarios",
    "build_macro_valuation_scenarios",
    "build_portfolio_risk_scenarios",
    "build_rebalance_settlement_scenarios",
    "build_faults_revisits_scenarios",
    "build_h07_dpo_pairs",
]

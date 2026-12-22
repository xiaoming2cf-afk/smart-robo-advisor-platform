"""Aurelia SimLab — Markov Regime-Switching, GARCH(1,1), Fat-Tail & Closed-Loop Simulation Engine."""

from .market_sim import REGIMES, simulate_market_path
from .closed_loop import run_closed_loop_simulation

__all__ = ["REGIMES", "simulate_market_path", "run_closed_loop_simulation"]

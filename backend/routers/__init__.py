"""FastAPI sub-routers for Aurelia Wealth enterprise modules."""

from .enterprise import router as enterprise_router
from .ledger_v2 import router as ledger_v2_router
from .platform_v2 import router as platform_v2_router

__all__ = ["enterprise_router", "ledger_v2_router", "platform_v2_router"]

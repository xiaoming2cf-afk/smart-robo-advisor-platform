"""FastAPI sub-routers for Aurelia Wealth enterprise modules."""

from .enterprise import router as enterprise_router

__all__ = ["enterprise_router"]

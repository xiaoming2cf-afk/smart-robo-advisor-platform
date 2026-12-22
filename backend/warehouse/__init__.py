"""Aurelia Wealth · 曜金智投 — DuckDB + Parquet Financial Data Warehouse."""

from .duckdb_store import (
    DEFAULT_PARQUET_DIR,
    FinancialDataWarehouse,
    get_default_warehouse,
    get_return_matrix_df,
    get_warehouse_summary,
    query_asset_history,
    query_macro_latest,
    verify_source_traceability,
)

__all__ = [
    "DEFAULT_PARQUET_DIR",
    "FinancialDataWarehouse",
    "get_default_warehouse",
    "get_warehouse_summary",
    "query_asset_history",
    "query_macro_latest",
    "get_return_matrix_df",
    "verify_source_traceability",
]

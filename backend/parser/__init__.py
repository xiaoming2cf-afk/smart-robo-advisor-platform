"""Aurelia Wealth · 曜金智投 — PyMuPDF + OCR Financial Report Parser & Accounting Validator."""

from .report_parser import (
    SAMPLE_REPORTS,
    CustomCallableOCRAdapter,
    FinancialReportParser,
    OCRAdapter,
    PaddleOCRAdapter,
    RapidOCRAdapter,
    generate_sample_pdf_bytes,
    get_default_parser,
    list_sample_reports,
    parse_financial_text,
    parse_pdf_bytes,
    parse_pdf_file,
    parse_sample_report,
    validate_accounting_identities,
)

__all__ = [
    "SAMPLE_REPORTS",
    "OCRAdapter",
    "RapidOCRAdapter",
    "PaddleOCRAdapter",
    "CustomCallableOCRAdapter",
    "FinancialReportParser",
    "get_default_parser",
    "list_sample_reports",
    "parse_sample_report",
    "parse_financial_text",
    "parse_pdf_bytes",
    "parse_pdf_file",
    "generate_sample_pdf_bytes",
    "validate_accounting_identities",
]

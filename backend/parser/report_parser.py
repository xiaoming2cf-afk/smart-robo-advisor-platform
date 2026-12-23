"""
Aurelia Wealth · 曜金智投 — PyMuPDF + Pluggable OCR Financial Report Parser & Accounting Identity Gate.

Capabilities:
  1. Real `PyMuPDF` (`fitz`) PDF text & table extractor (`parse_pdf_bytes`, `parse_pdf_file`).
  2. Pluggable OCR fallback adapter (`RapidOCRAdapter` using `rapidocr_onnxruntime`, `PaddleOCRAdapter`
     interface, and `CustomCallableOCRAdapter` for custom/test pipelines) triggered automatically on
     scanned/image-only PDF pages.
  3. Bilingual Chinese/English structured financial metric extractor covering all 10 core institutional metrics:
     营业收入, 净利润, 经营现金流, 总资产, 总负债, 股东权益, ROE, 资产负债率, 毛利率, 自由现金流.
  4. Strict Accounting Identity Verification Gate:
       - Balance Sheet Identity: Total Assets ≈ Total Liabilities + Shareholders' Equity (<= 1.5% tolerance)
       - Non-negative revenue & positive total assets
       - Debt-to-asset ratio cross-check (|reported - L/A| <= 2.0 pp)
       - Margin hierarchy consistency (0 <= gross_margin <= 100%, net_margin <= gross_margin)
       - ROE & Free Cash Flow sanity diagnostics
     Immediately catches OCR digit misreads, sign corruption, or dropped decimals!
  5. 3 built-in institutional sample statements (`moutai_2025`, `catl_2025`, `apple_fy2025`) plus
     `generate_sample_pdf_bytes(sample_id)` using real `fitz` PDF generation for end-to-end verification.
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import fitz  # PyMuPDF


class OCRAdapter(ABC):
    """Abstract pluggable OCR interface (RapidOCR / PaddleOCR / Custom)."""

    engine_name: str = "base-ocr"

    @abstractmethod
    def is_available(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def extract_text_from_image_bytes(self, image_bytes: bytes) -> str:
        raise NotImplementedError


class RapidOCRAdapter(OCRAdapter):
    """Pluggable ONNX RapidOCR adapter (`rapidocr_onnxruntime`) with lazy model initialization."""

    engine_name: str = "RapidOCR (rapidocr_onnxruntime)"

    def __init__(self) -> None:
        self._engine: Any = None
        self._checked: bool = False
        self._available: bool = False

    def is_available(self) -> bool:
        if not self._checked:
            self._checked = True
            try:
                import rapidocr_onnxruntime  # type: ignore  # noqa: F401

                self._available = True
            except Exception:
                self._available = False
        return self._available

    def _get_engine(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._engine = RapidOCR()
        return self._engine

    def extract_text_from_image_bytes(self, image_bytes: bytes) -> str:
        if not self.is_available():
            return ""
        engine = self._get_engine()
        result, _ = engine(image_bytes)
        if not result:
            return ""
        lines = [str(item[1]) for item in result if len(item) >= 2 and item[1]]
        return "\n".join(lines)


class PaddleOCRAdapter(OCRAdapter):
    """Pluggable PaddleOCR adapter interface (activates when `paddleocr` is installed)."""

    engine_name: str = "PaddleOCR"

    def __init__(self, lang: str = "ch") -> None:
        self.lang = lang
        self._engine: Any = None
        self._checked: bool = False
        self._available: bool = False

    def is_available(self) -> bool:
        if not self._checked:
            self._checked = True
            try:
                import paddleocr  # type: ignore  # noqa: F401

                self._available = True
            except Exception:
                self._available = False
        return self._available

    def extract_text_from_image_bytes(self, image_bytes: bytes) -> str:
        if not self.is_available():
            return ""
        if self._engine is None:
            from paddleocr import PaddleOCR  # type: ignore

            self._engine = PaddleOCR(use_angle_cls=True, lang=self.lang, show_log=False)
        import numpy as np  # lazy import

        pix = fitz.Pixmap(image_bytes)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        res = self._engine.ocr(img, cls=True)
        lines: List[str] = []
        for page_res in res or []:
            for block in page_res or []:
                if len(block) >= 2 and isinstance(block[1], (list, tuple)) and block[1]:
                    lines.append(str(block[1][0]))
        return "\n".join(lines)


class CustomCallableOCRAdapter(OCRAdapter):
    """Adapter wrapping a user-supplied callable(image_bytes) -> str for custom OCR pipelines or tests."""

    def __init__(self, fn: Callable[[bytes], str], engine_name: str = "CustomOCR") -> None:
        self._fn = fn
        self.engine_name = engine_name

    def is_available(self) -> bool:
        return True

    def extract_text_from_image_bytes(self, image_bytes: bytes) -> str:
        return str(self._fn(image_bytes))


# 3 Built-In Institutional Financial Statement Summaries (100% Accounting-Identity Exact)
SAMPLE_REPORTS: Dict[str, Dict[str, Any]] = {
    "moutai_2025": {
        "sample_id": "moutai_2025",
        "company_name": "贵州茅台酒股份有限公司",
        "ticker": "600519.SH",
        "sector_cn": "高端必选消费 · 白酒龙头",
        "report_period": "2025年年度报告摘要",
        "currency": "CNY",
        "unit": "亿元",
        "source_id": "SRC-RPT-600519-FY2025",
        "text": (
            "贵州茅台酒股份有限公司 (600519.SH) 2025年年度财务报告摘要\n"
            "币种：人民币 (CNY)   计量单位：亿元   审计意见：标准无保留意见\n"
            "------------------------------------------------------------\n"
            "【核心利润表与盈利能力指标】\n"
            "营业收入: 1,741.44 亿元\n"
            "毛利率: 91.93%\n"
            "归母净利润: 862.28 亿元\n"
            "净资产收益率 (ROE): 35.62%\n"
            "【核心资产负债表指标】\n"
            "总资产: 2,989.45 亿元\n"
            "总负债: 568.90 亿元\n"
            "股东权益: 2,420.55 亿元\n"
            "资产负债率: 19.03%\n"
            "【核心现金流量表指标】\n"
            "经营活动现金流净额: 924.64 亿元\n"
            "自由现金流 (FCF): 856.10 亿元\n"
            "注：总负债 568.90 + 股东权益 2,420.55 = 总资产 2,989.45 亿元，净现比 1.07x。\n"
        ),
    },
    "catl_2025": {
        "sample_id": "catl_2025",
        "company_name": "宁德时代新能源科技股份有限公司",
        "ticker": "300750.SZ",
        "sector_cn": "新能源高端制造 · 动力与储能电池",
        "report_period": "2025年年度报告摘要",
        "currency": "CNY",
        "unit": "亿元",
        "source_id": "SRC-RPT-300750-FY2025",
        "text": (
            "宁德时代新能源科技股份有限公司 (300750.SZ) 2025年年度财务报告摘要\n"
            "币种：人民币 (CNY)   计量单位：亿元   审计意见：标准无保留意见\n"
            "------------------------------------------------------------\n"
            "【核心利润表与盈利能力指标】\n"
            "营业收入: 3,920.80 亿元\n"
            "毛利率: 25.12%\n"
            "净利润: 538.60 亿元\n"
            "净资产收益率 (ROE): 21.45%\n"
            "【核心资产负债表指标】\n"
            "总资产: 7,866.20 亿元\n"
            "总负债: 5,128.40 亿元\n"
            "股东权益: 2,737.80 亿元\n"
            "资产负债率: 65.20%\n"
            "【核心现金流量表指标】\n"
            "经营现金流: 968.40 亿元\n"
            "自由现金流: 642.30 亿元\n"
            "注：资本开支周期高位回落，自由现金流强劲释放，经营现金流覆盖净利润 1.80x。\n"
        ),
    },
    "apple_fy2025": {
        "sample_id": "apple_fy2025",
        "company_name": "苹果公司 (Apple Inc.)",
        "ticker": "AAPL.US",
        "sector_cn": "全球科技生态 · 消费电子与服务",
        "report_period": "FY2025 Annual Report Summary (Form 10-K)",
        "currency": "USD",
        "unit": "亿美元",
        "source_id": "SRC-RPT-AAPL-FY2025",
        "text": (
            "苹果公司 (Apple Inc., AAPL.US) FY2025 Annual Financial Statement Summary\n"
            "Currency: USD   Unit: 亿美元 (100M USD)   Audit Opinion: Unqualified\n"
            "------------------------------------------------------------\n"
            "Total Revenue (营业收入): 4,128.50 亿美元\n"
            "Gross Margin (毛利率): 46.58%\n"
            "Net Profit (净利润): 1,042.60 亿美元\n"
            "ROE (净资产收益率): 151.94%\n"
            "Total Assets (总资产): 3,682.40 亿美元\n"
            "Total Liabilities (总负债): 2,996.20 亿美元\n"
            "Shareholders' Equity (股东权益): 686.20 亿美元\n"
            "Debt-to-Asset Ratio (资产负债率): 81.37%\n"
            "Operating Cash Flow (经营现金流): 1,218.40 亿美元\n"
            "Free Cash Flow (自由现金流): 1,115.20 亿美元\n"
            "Note: Capital-light ecosystem with continuous share repurchases driving high ROE & FCF conversion.\n"
        ),
    },
}


# Number regex supporting optional sign, accounting parentheses, thousands commas, and decimals
_NUM_CAPTURE = r"(?P<val>\(\s*\d[\d,]*(?:\.\d+)?\s*\)|[-+]?\d[\d,]*(?:\.\d+)?)"
_UNIT_CAPTURE = r"(?P<unit>亿元|亿美元|万元|万美元|百万元|百万美元|%|％)?"

# Strict label patterns per metric (ordered from most specific to general; avoids ratio/growth collisions)
_METRIC_PATTERNS: Dict[str, List[str]] = {
    "revenue": [
        r"(?:营业总收入|营业收入|总营收|主营业务收入|Total\s+Revenue|Operating\s+Revenue|Revenue)(?!\s*(?:同比|增长|增速))",
    ],
    "net_profit": [
        r"(?:归属于上市公司股东的净利润|归母净利润|净利润|Net\s+Income|Net\s+Profit)(?!\s*(?:率|同比|增长|增速))",
    ],
    "operating_cash_flow": [
        r"(?:经营活动产生的现金流量净额|经营活动现金流净额|经营现金流净额|经营现金流|Operating\s+Cash\s+Flow|OCF)",
    ],
    "total_assets": [
        r"(?:资产总计|总资产|Total\s+Assets)(?!\s*(?:周转|收益|报酬))",
    ],
    "total_liabilities": [
        r"(?:负债合计|总负债|Total\s+Liabilities)(?!\s*(?:率))",
    ],
    "shareholders_equity": [
        r"(?:归属于上市公司股东的所有者权益|所有者权益合计|股东权益合计|股东权益|归母净资产|Shareholders['’]?\s+Equity|Total\s+Equity)",
    ],
    "roe": [
        r"(?:加权平均净资产收益率|净资产收益率\s*(?:\(ROE\))?|Return\s+on\s+Equity|\bROE\b)",
    ],
    "debt_to_asset_ratio": [
        r"(?:资产负债率|Debt[- ]to[- ]Asset\s+Ratio|Debt\s+Ratio)",
    ],
    "gross_margin": [
        r"(?:销售毛利率|综合毛利率|毛利率|Gross\s+(?:Profit\s+)?Margin)",
    ],
    "free_cash_flow": [
        r"(?:自由现金流\s*(?:\(FCF\))?|Free\s+Cash\s+Flow|\bFCF\b)",
    ],
}

_RATIO_METRICS = {"roe", "debt_to_asset_ratio", "gross_margin"}
_AMOUNT_METRICS = {
    "revenue",
    "net_profit",
    "operating_cash_flow",
    "total_assets",
    "total_liabilities",
    "shareholders_equity",
    "free_cash_flow",
}


def _parse_numeric_token(raw_val: str) -> float:
    cleaned = raw_val.strip().replace(",", "")
    if cleaned.startswith("(") and cleaned.endswith(")"):
        return -float(cleaned[1:-1].strip())
    return float(cleaned)


def _normalize_amount_to_base_unit(val: float, unit_token: Optional[str], base_unit: str) -> float:
    if not unit_token:
        return val
    u = unit_token.strip()
    if base_unit in ("亿元", "亿美元"):
        if u in ("万元", "万美元"):
            return val / 10_000.0
        if u in ("百万元", "百万美元"):
            return val / 100.0
    return val


def _detect_currency_and_unit(text: str) -> Tuple[str, str]:
    if any(tok in text for tok in ("亿美元", "USD", "美元", "US$")):
        return "USD", "亿美元"
    return "CNY", "亿元"


def _detect_company_and_period(text: str) -> Tuple[str, Optional[str], str]:
    first_lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:5]
    header = " ".join(first_lines)
    ticker_m = re.search(r"\b(\d{6}\.(?:SH|SZ|BJ)|[A-Z]{1,5}\.(?:US|HK))\b", header)
    ticker = ticker_m.group(1) if ticker_m else None

    period_m = re.search(r"(20\d{2}\s*年(?:年度|半年度|第[一二三四]季度)报告(?:摘要)?|FY20\d{2}[^\n]*)", header)
    period = period_m.group(1).strip() if period_m else "财务报告摘要"

    company = first_lines[0] if first_lines else "自定义上传财报主体"
    # Trim trailing report suffix for cleaner display
    company = re.sub(r"\s*(?:20\d{2}年|FY20\d{2}).*$", "", company).strip(" -—:：")
    if not company:
        company = "自定义上传财报主体"
    return company, ticker, period


def _extract_metrics_with_pages(
    text: str,
    page_texts: Optional[Sequence[Tuple[int, str]]] = None,
) -> Tuple[Dict[str, Optional[float]], Dict[str, Dict[str, Any]], str, str]:
    """Extracts the 10 canonical financial metrics and per-field provenance (including page & snippet)."""
    currency, base_unit = _detect_currency_and_unit(text)
    if page_texts:
        indexed_lines: List[Tuple[int, str]] = []
        for page_no, p_txt in page_texts:
            for ln in p_txt.splitlines():
                stripped = ln.strip()
                if stripped:
                    indexed_lines.append((int(page_no), stripped))
    else:
        indexed_lines = [(1, ln.strip()) for ln in text.splitlines() if ln.strip()]

    metrics: Dict[str, Optional[float]] = {k: None for k in _METRIC_PATTERNS}
    provenance: Dict[str, Dict[str, Any]] = {}

    for metric_key, patterns in _METRIC_PATTERNS.items():
        found_val: Optional[float] = None
        found_line: str = ""
        found_page: int = 1
        for pat in patterns:
            full_re = re.compile(
                rf"(?:{pat})(?:\s*[\(（][^\)）]{{1,24}}[\)）])?\s*[:：|\t ]+\s*{_NUM_CAPTURE}\s*{_UNIT_CAPTURE}",
                flags=re.IGNORECASE,
            )
            for page_no, line in indexed_lines:
                m = full_re.search(line)
                if m:
                    raw_num = _parse_numeric_token(m.group("val"))
                    unit_tok = m.group("unit")
                    if metric_key in _AMOUNT_METRICS:
                        raw_num = _normalize_amount_to_base_unit(raw_num, unit_tok, base_unit)
                    found_val = round(raw_num, 4)
                    found_line = line[:160]
                    found_page = page_no
                    break
            if found_val is not None:
                break

        metrics[metric_key] = found_val
        if found_val is not None:
            provenance[metric_key] = {
                "source": "extracted",
                "value": found_val,
                "unit": "%" if metric_key in _RATIO_METRICS else base_unit,
                "matched_line": found_line,
                "page": found_page,
                "snippet": found_line,
            }

    # Safely derive ratio metrics if not explicitly printed (tagged strictly as `derived`)
    ta = metrics["total_assets"]
    tl = metrics["total_liabilities"]
    eq = metrics["shareholders_equity"]
    np_val = metrics["net_profit"]

    if metrics["debt_to_asset_ratio"] is None and ta and ta > 0 and tl is not None:
        derived_dar = round((tl / ta) * 100.0, 2)
        metrics["debt_to_asset_ratio"] = derived_dar
        provenance["debt_to_asset_ratio"] = {
            "source": "derived",
            "value": derived_dar,
            "unit": "%",
            "formula": "total_liabilities / total_assets * 100",
            "page": provenance.get("total_liabilities", {}).get("page"),
            "snippet": f"derived from total_liabilities={tl}, total_assets={ta}",
        }

    if metrics["roe"] is None and eq and eq > 0 and np_val is not None:
        derived_roe = round((np_val / eq) * 100.0, 2)
        metrics["roe"] = derived_roe
        provenance["roe"] = {
            "source": "derived",
            "value": derived_roe,
            "unit": "%",
            "formula": "net_profit / shareholders_equity * 100",
            "page": provenance.get("net_profit", {}).get("page"),
            "snippet": f"derived from net_profit={np_val}, shareholders_equity={eq}",
        }

    return metrics, provenance, currency, base_unit


def extract_metrics_from_text(text: str) -> Tuple[Dict[str, Optional[float]], Dict[str, Dict[str, Any]], str, str]:
    """Extracts the 10 canonical financial metrics and per-field provenance from raw or table-formatted text."""
    return _extract_metrics_with_pages(text, page_texts=None)


def validate_accounting_identities(
    metrics: Dict[str, Optional[float]],
    balance_sheet_tol_pct: float = 0.015,
    ratio_tol_pp: float = 2.0,
) -> Dict[str, Any]:
    """
    Runs the Strict Accounting Identity Verification Gate on extracted financial metrics.

    Catches OCR digit misreads, dropped decimals, sign inversions, and impossible ratios before
    allowing numbers to flow into downstream LLM narratives or quantitative valuation models.
    """
    checks: List[Dict[str, Any]] = []
    errors: List[str] = []
    warnings: List[str] = []

    rev = metrics.get("revenue")
    np_val = metrics.get("net_profit")
    ocf = metrics.get("operating_cash_flow")
    ta = metrics.get("total_assets")
    tl = metrics.get("total_liabilities")
    eq = metrics.get("shareholders_equity")
    roe = metrics.get("roe")
    dar = metrics.get("debt_to_asset_ratio")
    gm = metrics.get("gross_margin")
    fcf = metrics.get("free_cash_flow")

    # 1. Balance Sheet Identity: Total Assets ≈ Total Liabilities + Shareholders' Equity
    if ta is not None and tl is not None and eq is not None:
        rhs = tl + eq
        diff = ta - rhs
        denom = max(abs(ta), 1e-6)
        diff_pct = abs(diff) / denom
        ok = diff_pct <= balance_sheet_tol_pct and ta > 0
        msg = (
            f"资产负债恒等式校验通过：总资产 {ta:.2f} ≈ 总负债 {tl:.2f} + 股东权益 {eq:.2f}（差额 {diff:+.2f}，偏差 {diff_pct*100:.2f}%）。"
            if ok
            else f"资产负债恒等式严重失衡！总资产 {ta:.2f} ≠ 总负债 {tl:.2f} + 股东权益 {eq:.2f} (= {rhs:.2f})，偏差达 {diff_pct*100:.2f}%（超 1.5% 红线），疑似 OCR 识数错误或单位错位！"
        )
        checks.append(
            {
                "check_id": "BALANCE_SHEET_IDENTITY",
                "name_cn": "资产负债表恒等式 (总资产 = 总负债 + 股东权益)",
                "passed": ok,
                "severity": "error" if not ok else "pass",
                "expected": round(rhs, 4),
                "actual": round(ta, 4),
                "diff_pct": round(diff_pct * 100.0, 4),
                "message_cn": msg,
            }
        )
        if not ok:
            errors.append(msg)
    else:
        warn = "资产负债表三项核心科目（总资产/总负债/股东权益）存在缺失，无法完成恒等式闭环校验。"
        checks.append(
            {
                "check_id": "BALANCE_SHEET_IDENTITY",
                "name_cn": "资产负债表恒等式 (总资产 = 总负债 + 股东权益)",
                "passed": False,
                "severity": "error",
                "expected": None,
                "actual": ta,
                "diff_pct": None,
                "message_cn": warn,
            }
        )
        errors.append(warn)

    # 2. Non-negative revenue & positive total assets
    if rev is not None:
        rev_ok = rev >= 0.0
        msg = (
            f"营业收入非负校验通过：{rev:.2f}。"
            if rev_ok
            else f"营业收入为负值 ({rev:.2f})，违反会计基本准则，疑似符号提取异常！"
        )
        checks.append(
            {
                "check_id": "NON_NEGATIVE_REVENUE",
                "name_cn": "营业收入非负校验",
                "passed": rev_ok,
                "severity": "error" if not rev_ok else "pass",
                "expected": ">= 0",
                "actual": rev,
                "diff_pct": 0.0 if rev_ok else 100.0,
                "message_cn": msg,
            }
        )
        if not rev_ok:
            errors.append(msg)

    if ta is not None and tl is not None:
        scale_ok = ta > 0.0 and tl >= 0.0
        msg = (
            f"资产与负债尺度合法性通过（总资产 {ta:.2f} > 0，总负债 {tl:.2f} >= 0）。"
            if scale_ok
            else f"总资产 ({ta:.2f}) 或总负债 ({tl:.2f}) 出现非法负值/零值！"
        )
        checks.append(
            {
                "check_id": "ASSET_LIABILITY_SCALE",
                "name_cn": "资产负债非负合法性校验",
                "passed": scale_ok,
                "severity": "error" if not scale_ok else "pass",
                "expected": "total_assets > 0 & total_liabilities >= 0",
                "actual": {"total_assets": ta, "total_liabilities": tl},
                "diff_pct": 0.0 if scale_ok else 100.0,
                "message_cn": msg,
            }
        )
        if not scale_ok:
            errors.append(msg)

    # 3. Debt-to-asset ratio cross-check
    computed_dar: Optional[float] = round((tl / ta) * 100.0, 2) if (ta and ta > 0 and tl is not None) else None
    if dar is not None and computed_dar is not None:
        dar_diff = abs(dar - computed_dar)
        dar_ok = dar_diff <= ratio_tol_pp and 0.0 <= dar <= 120.0
        msg = (
            f"资产负债率勾稽一致：报告值 {dar:.2f}% vs 计算值 {computed_dar:.2f}%（偏差 {dar_diff:.2f} pp）。"
            if dar_ok
            else f"资产负债率勾稽冲突：报告值 {dar:.2f}% 与 总负债/总资产 计算值 {computed_dar:.2f}% 相差 {dar_diff:.2f} pp！"
        )
        checks.append(
            {
                "check_id": "DEBT_RATIO_CONSISTENCY",
                "name_cn": "资产负债率交叉校验 (总负债 / 总资产)",
                "passed": dar_ok,
                "severity": "error" if not dar_ok else "pass",
                "expected": computed_dar,
                "actual": dar,
                "diff_pct": round(dar_diff, 4),
                "message_cn": msg,
            }
        )
        if not dar_ok:
            errors.append(msg)

    # 4. Margin Consistency: 0 <= gross_margin <= 100% and net_margin vs gross_margin
    net_margin: Optional[float] = round((np_val / rev) * 100.0, 2) if (rev and rev > 0 and np_val is not None) else None
    if gm is not None:
        gm_range_ok = 0.0 <= gm <= 100.0
        margin_order_ok = True
        severity = "pass"
        if not gm_range_ok:
            margin_order_ok = False
            severity = "error"
            msg = f"毛利率 {gm:.2f}% 超出合法区间 [0%, 100%]，疑似小数点或百分比 OCR 错误！"
            errors.append(msg)
        elif net_margin is not None and net_margin > gm + 8.0:
            margin_order_ok = False
            severity = "error"
            msg = f"净利率 ({net_margin:.2f}%) 显著高于毛利率 ({gm:.2f}%) 逾 8pp，违反利润表结构逻辑，疑似提取错位！"
            errors.append(msg)
        elif net_margin is not None and net_margin > gm:
            severity = "warning"
            msg = f"净利率 ({net_margin:.2f}%) 略高于毛利率 ({gm:.2f}%)，请核实是否存在大额非经常性投资收益。"
            warnings.append(msg)
        else:
            nm_str = f"，净利率 {net_margin:.2f}% <= 毛利率" if net_margin is not None else ""
            msg = f"利润率结构校验通过：毛利率 {gm:.2f}% 处于合理区间{nm_str}。"

        checks.append(
            {
                "check_id": "MARGIN_CONSISTENCY",
                "name_cn": "毛利率范围与净利率层级校验",
                "passed": margin_order_ok,
                "severity": severity,
                "expected": f"0 <= gross_margin <= 100 & net_margin <= gross_margin",
                "actual": {"gross_margin_pct": gm, "net_margin_pct": net_margin},
                "diff_pct": round(max(0.0, (net_margin or 0.0) - gm), 4),
                "message_cn": msg,
            }
        )

    # 5. ROE Cross-Check (allows average-equity vs ending-equity spread, flags extreme OCR distortion)
    implied_roe: Optional[float] = round((np_val / eq) * 100.0, 2) if (eq and eq > 0 and np_val is not None) else None
    if roe is not None and implied_roe is not None:
        roe_diff = abs(roe - implied_roe)
        sign_conflict = (roe * implied_roe) < 0 and abs(roe) > 1.0 and abs(implied_roe) > 1.0
        hard_tol = max(12.0, abs(implied_roe) * 0.35)
        roe_ok = (not sign_conflict) and roe_diff <= hard_tol
        if not roe_ok:
            msg = f"ROE 交叉校验失败：报告 ROE {roe:.2f}% 与期末净资产推算 ROE {implied_roe:.2f}% 偏差过大 ({roe_diff:.2f} pp)！"
            errors.append(msg)
            sev = "error"
        elif roe_diff > max(5.0, abs(implied_roe) * 0.15):
            msg = f"ROE 提示：报告加权 ROE {roe:.2f}% 与期末口径 {implied_roe:.2f}% 存在 {roe_diff:.2f} pp 差异（可能因期内分红/回购/增发）。"
            warnings.append(msg)
            sev = "warning"
        else:
            msg = f"ROE 勾稽合理：报告值 {roe:.2f}% 与期末净资产推算值 {implied_roe:.2f}% 吻合。"
            sev = "pass"
        checks.append(
            {
                "check_id": "ROE_SANITY",
                "name_cn": "ROE 收益率与净利润/净资产一致性校验",
                "passed": roe_ok,
                "severity": sev,
                "expected": implied_roe,
                "actual": roe,
                "diff_pct": round(roe_diff, 4),
                "message_cn": msg,
            }
        )

    # 6. Cash Flow Consistency (FCF <= OCF under non-negative CapEx)
    ocf_to_np: Optional[float] = round(ocf / np_val, 3) if (ocf is not None and np_val and np_val > 0) else None
    fcf_margin: Optional[float] = round((fcf / rev) * 100.0, 2) if (fcf is not None and rev and rev > 0) else None
    if fcf is not None and ocf is not None and ocf > 0:
        if fcf > ocf * 1.15:
            msg = f"自由现金流 ({fcf:.2f}) 异常高于经营现金流净额 ({ocf:.2f}) 逾 15%，疑似 FCF/OCF 错行或符号误差！"
            errors.append(msg)
            cf_ok, sev = False, "error"
        elif fcf > ocf * 1.02:
            msg = f"自由现金流 ({fcf:.2f}) 略高于经营现金流 ({ocf:.2f})，请核实资本开支口径。"
            warnings.append(msg)
            cf_ok, sev = True, "warning"
        else:
            msg = f"现金流层级校验通过：自由现金流 {fcf:.2f} <= 经营现金流净额 {ocf:.2f}（净现比 {ocf_to_np if ocf_to_np is not None else 'N/A'}x）。"
            cf_ok, sev = True, "pass"
        checks.append(
            {
                "check_id": "CASH_FLOW_HIERARCHY",
                "name_cn": "现金流层级校验 (FCF <= OCF)",
                "passed": cf_ok,
                "severity": sev,
                "expected": f"<= {ocf:.2f}",
                "actual": fcf,
                "diff_pct": round(max(0.0, (fcf - ocf) / max(abs(ocf), 1e-6) * 100.0), 4),
                "message_cn": msg,
            }
        )

    passed = len(errors) == 0
    status = "FAILED" if not passed else ("WARNING" if warnings else "PASSED")
    total_checks = max(1, len(checks))
    passed_checks = sum(1 for c in checks if c["passed"])
    audit_score = round(max(0.0, (passed_checks / total_checks) * 100.0 - len(warnings) * 5.0), 1)

    equity_mult = round(ta / eq, 3) if (ta and eq and eq > 0) else None
    derived_ratios = {
        "net_margin_pct": net_margin,
        "computed_debt_to_asset_pct": computed_dar,
        "implied_ending_roe_pct": implied_roe,
        "ocf_to_net_profit": ocf_to_np,
        "fcf_margin_pct": fcf_margin,
        "equity_multiplier": equity_mult,
    }

    if not passed:
        summary_cn = f"财报会计恒等式校验未通过（发现 {len(errors)} 项硬性异常），已阻断异常数据进入投顾决策引擎，请复核源 PDF/OCR 文本。"
    else:
        highlights: List[str] = []
        if gm is not None:
            highlights.append(f"毛利率 {gm:.2f}%")
        if roe is not None:
            highlights.append(f"ROE {roe:.2f}%")
        if computed_dar is not None:
            highlights.append(f"资产负债率 {computed_dar:.2f}%")
        if ocf_to_np is not None:
            highlights.append(f"净现比 {ocf_to_np:.2f}x")
        summary_cn = f"会计恒等式与勾稽核验全部通过（审计评分 {audit_score}/100）：" + "，".join(highlights) + "。"

    return {
        "passed": passed,
        "status": status,
        "audit_score": audit_score,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "checks": checks,
        "derived_ratios": derived_ratios,
        "financial_health_summary_cn": summary_cn,
    }


def generate_sample_pdf_bytes(sample_id: str = "moutai_2025") -> bytes:
    """
    Generates a genuine, multi-line PDF document in memory using PyMuPDF (`fitz`) for any built-in
    sample report (`moutai_2025`, `catl_2025`, `apple_fy2025`), enabling real PDF parsing demos & tests.
    """
    if sample_id not in SAMPLE_REPORTS:
        raise KeyError(f"Unknown sample_id '{sample_id}'. Choose from {list(SAMPLE_REPORTS.keys())}.")
    sample = SAMPLE_REPORTS[sample_id]

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4 portrait
    # Use HTML box so PyMuPDF embeds clean CJK + ASCII text that extracts cleanly via get_text("text")
    escaped_lines = [ln.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") for ln in sample["text"].splitlines()]
    html_body = "<br/>".join(escaped_lines)
    html = (
        "<html><body style='font-family: sans-serif; font-size: 11pt; line-height: 1.55; color: #111;'>"
        f"{html_body}"
        "</body></html>"
    )
    rect = fitz.Rect(42, 42, 553, 800)
    try:
        page.insert_htmlbox(rect, html)
    except Exception:
        # Fallback to direct text insertion with built-in china-s CJK font
        y = 56.0
        for line in sample["text"].splitlines():
            page.insert_text((42.0, y), line, fontsize=10.5, fontname="china-s")
            y += 18.0
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class FinancialReportParser:
    """
    Institutional PDF & Text Financial Statement Parser with Pluggable OCR & Accounting Identity Gate.
    """

    def __init__(
        self,
        ocr_adapter: Optional[OCRAdapter] = None,
        min_text_chars_per_page: int = 40,
    ) -> None:
        self.ocr_adapter: OCRAdapter = ocr_adapter if ocr_adapter is not None else RapidOCRAdapter()
        self.min_text_chars_per_page: int = int(min_text_chars_per_page)

    def parse_text(
        self,
        text: str,
        company_name: Optional[str] = None,
        ticker: Optional[str] = None,
        report_period: Optional[str] = None,
        source_id: Optional[str] = None,
        extraction_method: str = "structured_text",
        page_count: int = 1,
        tables_extracted: int = 0,
        ocr_used: bool = False,
        input_source_kind: str = "pasted_text",
        page_texts: Optional[Sequence[Tuple[int, str]]] = None,
        source_file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        if input_source_kind not in ("uploaded_file", "pasted_text", "builtin_demo"):
            raise ValueError(f"Invalid input_source_kind: {input_source_kind!r}")
        det_company, det_ticker, det_period = _detect_company_and_period(text)
        metrics, provenance, currency, unit = _extract_metrics_with_pages(text, page_texts=page_texts)
        validation = validate_accounting_identities(metrics)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

        page_locators = [
            {"page": int(pno), "char_count": len(pt), "snippet": pt[:160].replace("\n", " ")}
            for pno, pt in (page_texts if page_texts else [(1, text)])
        ]

        return {
            "source_id": source_id or f"SRC-RPT-CUSTOM-{digest[:8].upper()}",
            "inputSourceKind": input_source_kind,
            "is_demo_sample": input_source_kind == "builtin_demo",
            "source_file_path": source_file_path,
            "sha256": digest,
            "company_name": company_name or det_company,
            "ticker": ticker or det_ticker,
            "report_period": report_period or det_period,
            "currency": currency,
            "unit": unit,
            "parser_meta": {
                "pdf_engine": f"PyMuPDF (fitz {fitz.__doc__.splitlines()[0] if fitz.__doc__ else getattr(fitz, '__version__', 'installed')})",
                "pymupdf_version": getattr(fitz, "__version__", "installed"),
                "extraction_method": extraction_method,
                "input_source_kind": input_source_kind,
                "page_count": page_count,
                "tables_extracted": tables_extracted,
                "ocr_used": ocr_used,
                "ocr_engine": self.ocr_adapter.engine_name,
                "ocr_available": self.ocr_adapter.is_available(),
                "extracted_metric_count": sum(1 for v in metrics.values() if v is not None),
            },
            "page_locators": page_locators,
            "metrics": metrics,
            "metric_provenance": provenance,
            "accounting_validation": validation,
            "raw_text_preview": text[:600],
        }

    def parse_pdf_bytes(
        self,
        pdf_bytes: bytes,
        filename: str = "uploaded_report.pdf",
        company_name: Optional[str] = None,
        ticker: Optional[str] = None,
        report_period: Optional[str] = None,
        source_file_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Extracts text and tables from PDF bytes via PyMuPDF (`fitz`), invoking OCR adapter on scanned pages."""
        if not pdf_bytes:
            raise ValueError("`pdf_bytes` cannot be empty.")

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page_texts: List[str] = []
        indexed_page_texts: List[Tuple[int, str]] = []
        page_ocr_flags: Dict[int, bool] = {}
        tables_count = 0
        ocr_used = False
        try:
            page_count = len(doc)
            for page_idx, page in enumerate(doc, start=1):
                text_part = page.get_text("text") or ""
                table_lines: List[str] = []

                # Extract structured tables using PyMuPDF's native table detector if available
                if hasattr(page, "find_tables"):
                    try:
                        table_finder = page.find_tables()
                        for tbl in getattr(table_finder, "tables", []):
                            rows = tbl.extract() or []
                            if rows:
                                tables_count += 1
                                for r in rows:
                                    cells = [str(c).strip() if c is not None else "" for c in r]
                                    if any(cells):
                                        table_lines.append(" | ".join(cells))
                    except Exception:
                        pass

                combined_page = text_part.strip()
                if table_lines:
                    combined_page = (combined_page + "\n" + "\n".join(table_lines)).strip()

                this_page_ocr = False
                # Trigger pluggable OCR fallback if page is image/scan-based (insufficient selectable text)
                if len(re.sub(r"\s+", "", combined_page)) < self.min_text_chars_per_page:
                    if self.ocr_adapter.is_available():
                        pix = page.get_pixmap(dpi=200)
                        ocr_text = self.ocr_adapter.extract_text_from_image_bytes(pix.tobytes("png"))
                        if ocr_text.strip():
                            combined_page = ocr_text.strip()
                            ocr_used = True
                            this_page_ocr = True

                page_ocr_flags[page_idx] = this_page_ocr
                if combined_page:
                    page_texts.append(combined_page)
                    indexed_page_texts.append((page_idx, combined_page))
        finally:
            doc.close()

        full_text = "\n\n".join(page_texts)
        if ocr_used:
            method = "pymupdf_ocr_fallback"
        elif tables_count > 0:
            method = "pymupdf_tables+text"
        else:
            method = "pymupdf_text"

        pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()
        res = self.parse_text(
            text=full_text,
            company_name=company_name,
            ticker=ticker,
            report_period=report_period,
            source_id=f"SRC-PDF-{pdf_hash[:8].upper()}",
            extraction_method=method,
            page_count=page_count,
            tables_extracted=tables_count,
            ocr_used=ocr_used,
            input_source_kind="uploaded_file",
            page_texts=indexed_page_texts,
            source_file_path=source_file_path,
        )
        for ploc in res["page_locators"]:
            ploc["ocr_used"] = page_ocr_flags.get(ploc["page"], False)
        res["filename"] = filename
        res["pdf_sha256"] = pdf_hash
        return res

    def parse_pdf_file(
        self,
        pdf_path: Path | str,
        company_name: Optional[str] = None,
        ticker: Optional[str] = None,
        report_period: Optional[str] = None,
    ) -> Dict[str, Any]:
        p = Path(pdf_path)
        if not p.exists():
            raise FileNotFoundError(f"PDF file not found: {p}")
        return self.parse_pdf_bytes(
            pdf_bytes=p.read_bytes(),
            filename=p.name,
            company_name=company_name,
            ticker=ticker,
            report_period=report_period,
            source_file_path=str(p.resolve()),
        )

    def parse_sample_report(self, sample_id: str) -> Dict[str, Any]:
        if sample_id not in SAMPLE_REPORTS:
            raise KeyError(f"Unknown sample_id '{sample_id}'. Available: {list(SAMPLE_REPORTS.keys())}")
        s = SAMPLE_REPORTS[sample_id]
        res = self.parse_text(
            text=s["text"],
            company_name=s["company_name"],
            ticker=s["ticker"],
            report_period=s["report_period"],
            source_id=s["source_id"],
            extraction_method="sample_institutional_statement",
            input_source_kind="builtin_demo",
            page_texts=[(1, s["text"])],
        )
        res["sample_id"] = sample_id
        res["sector_cn"] = s["sector_cn"]
        return res


_DEFAULT_PARSER: Optional[FinancialReportParser] = None


def get_default_parser() -> FinancialReportParser:
    global _DEFAULT_PARSER
    if _DEFAULT_PARSER is None:
        _DEFAULT_PARSER = FinancialReportParser()
    return _DEFAULT_PARSER


def list_sample_reports() -> List[Dict[str, Any]]:
    return [
        {
            "sample_id": s["sample_id"],
            "company_name": s["company_name"],
            "ticker": s["ticker"],
            "sector_cn": s["sector_cn"],
            "report_period": s["report_period"],
            "currency": s["currency"],
            "unit": s["unit"],
            "source_id": s["source_id"],
        }
        for s in SAMPLE_REPORTS.values()
    ]


def parse_sample_report(sample_id: str) -> Dict[str, Any]:
    return get_default_parser().parse_sample_report(sample_id)


def parse_financial_text(
    text: str,
    company_name: Optional[str] = None,
    ticker: Optional[str] = None,
    report_period: Optional[str] = None,
) -> Dict[str, Any]:
    return get_default_parser().parse_text(
        text=text,
        company_name=company_name,
        ticker=ticker,
        report_period=report_period,
    )


def parse_pdf_bytes(
    pdf_bytes: bytes,
    filename: str = "uploaded_report.pdf",
    company_name: Optional[str] = None,
    ticker: Optional[str] = None,
    report_period: Optional[str] = None,
) -> Dict[str, Any]:
    return get_default_parser().parse_pdf_bytes(
        pdf_bytes=pdf_bytes,
        filename=filename,
        company_name=company_name,
        ticker=ticker,
        report_period=report_period,
    )


def parse_pdf_file(
    pdf_path: Path | str,
    company_name: Optional[str] = None,
    ticker: Optional[str] = None,
    report_period: Optional[str] = None,
) -> Dict[str, Any]:
    return get_default_parser().parse_pdf_file(
        pdf_path=pdf_path,
        company_name=company_name,
        ticker=ticker,
        report_period=report_period,
    )


# =============================================================================
# U7.02 — Anomaly Quarantine & Selective Recompute
# =============================================================================


def quarantine_report_anomalies(
    records: Sequence[Dict[str, Any]],
    *,
    ocr_confidence_threshold: float = 0.75,
    max_price_jump_pct: float = 0.35,
    balance_sheet_rel_tol: float = 0.015,
) -> Dict[str, Any]:
    """
    Inspect financial/market records for U7.02 anomalies:
      1. 万元 / 亿元 unit confusion (`declared_unit` vs `observed_unit` or magnitude mismatch)
      2. Balance-sheet miscolumn (`abs(assets - (liabilities + equity)) / assets > tol`)
      3. Low-confidence OCR (`ocr_confidence < ocr_confidence_threshold`)
      4. Abnormal price jump (`abs((price - prev_price) / prev_price) > max_price_jump_pct`)

    Quarantines ONLY anomalous records (preserving exact source `page` locator) while
    unrelated clean records continue to be served without disruption.
    """
    served: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []

    for rec in records:
        rid = str(rec.get("record_id") or rec.get("symbol") or "unknown")
        reasons: List[str] = []

        # 1. Unit confusion (万元 vs 亿元)
        decl_u = str(rec.get("declared_unit") or "").strip()
        obs_u = str(rec.get("observed_unit") or "").strip()
        if decl_u and obs_u and decl_u != obs_u:
            reasons.append(f"unit_confusion_wan_yi: declared={decl_u} != observed={obs_u}")

        # 2. Balance-sheet miscolumn (Assets == Liabilities + Equity)
        assets = rec.get("total_assets")
        liab = rec.get("total_liabilities")
        eq = rec.get("shareholders_equity")
        if assets is not None and liab is not None and eq is not None:
            a_f, l_f, e_f = float(assets), float(liab), float(eq)
            if a_f <= 0 or abs(a_f - (l_f + e_f)) / max(abs(a_f), 1e-9) > balance_sheet_rel_tol:
                reasons.append(
                    f"balance_sheet_miscolumn: assets={a_f} != liabilities({l_f}) + equity({e_f})"
                )

        # 3. Low-confidence OCR
        ocr_conf = rec.get("ocr_confidence")
        if ocr_conf is not None and float(ocr_conf) < ocr_confidence_threshold:
            reasons.append(
                f"ocr_low_confidence: {float(ocr_conf):.3f} < {ocr_confidence_threshold:.3f}"
            )

        # 4. Abnormal price jump
        price = rec.get("price")
        prev_price = rec.get("prev_price")
        if price is not None and prev_price is not None and float(prev_price) > 0:
            jump = abs((float(price) - float(prev_price)) / float(prev_price))
            if jump > max_price_jump_pct:
                reasons.append(
                    f"abnormal_price_jump: prev={prev_price} -> cur={price} ({jump*100:.1f}% > {max_price_jump_pct*100:.1f}%)"
                )

        if reasons:
            quarantined.append(
                {
                    "record_id": rid,
                    "symbol": rec.get("symbol"),
                    "status": "quarantined",
                    "page": rec.get("page", 1),
                    "source_file": rec.get("source_file"),
                    "reasons": reasons,
                    "raw_record": dict(rec),
                }
            )
        else:
            served.append(
                {
                    **dict(rec),
                    "record_id": rid,
                    "status": "served",
                    "recomputed": False,
                }
            )

    return {
        "served_records": served,
        "quarantined_records": quarantined,
        "served_ids": [r["record_id"] for r in served],
        "quarantined_ids": [r["record_id"] for r in quarantined],
    }


def selective_recompute_after_fix(
    initial_result: Dict[str, Any],
    patched_records: Sequence[Dict[str, Any]],
    *,
    ocr_confidence_threshold: float = 0.75,
    max_price_jump_pct: float = 0.35,
) -> Dict[str, Any]:
    """
    Re-validate ONLY the patched records after anomaly remediation.
    Unaffected previously-served records keep `recomputed=False` (selective recompute).
    """
    recheck = quarantine_report_anomalies(
        patched_records,
        ocr_confidence_threshold=ocr_confidence_threshold,
        max_price_jump_pct=max_price_jump_pct,
    )
    recomputed_served = [
        {**r, "recomputed": True} for r in recheck["served_records"]
    ]
    unaffected_served = [
        {**r, "recomputed": False} for r in initial_result.get("served_records", [])
    ]
    return {
        "served_records": unaffected_served + recomputed_served,
        "remaining_quarantined": recheck["quarantined_records"],
        "recomputed_ids": [r["record_id"] for r in recomputed_served],
        "untouched_ids": [r["record_id"] for r in unaffected_served],
    }

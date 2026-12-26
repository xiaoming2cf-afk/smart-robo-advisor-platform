"""Probe exact SEC XBRL tags, SHED/SCF columns, FOMC body text, and local USD/CNY Excel headers."""
from __future__ import annotations

import json
import pathlib
import re
import zipfile
import pandas as pd

RAW = pathlib.Path(r"E:\智能投顾平台\训练集\01_raw_external")

print("=== 1. SEC XBRL TAG PROBE ===")
e02 = RAW / "market_disclosures_and_macro" / "E02_SEC_EDGAR"
candidate_groups = {
    "revenues": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "RevenuesNetOfInterestExpense",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "CapitalExpendituresIncurredButNotYetPaid",
    ],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "eps_diluted": ["EarningsPerShareDiluted"],
    "shares": [
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "CommonStockSharesOutstanding",
        "EntityCommonStockSharesOutstanding",
    ],
}
for ticker, fname in [
    ("AAPL", "E02_companyfacts_AAPL_CIK0000320193.json"),
    ("MSFT", "E02_companyfacts_MSFT_CIK0000789019.json"),
    ("NVDA", "E02_companyfacts_NVDA_CIK0001045810.json"),
    ("AMZN", "E02_companyfacts_AMZN_CIK0001018724.json"),
    ("JPM", "E02_companyfacts_JPM_CIK0000019617.json"),
    ("BRK-B", "E02_companyfacts_BRK-B_CIK0001067983.json"),
]:
    data = json.loads((e02 / fname).read_text(encoding="utf-8"))
    gaap = data.get("facts", {}).get("us-gaap", {})
    dei = data.get("facts", {}).get("dei", {})
    found = {}
    for gname, tags in candidate_groups.items():
        hits = []
        for t in tags:
            src = gaap.get(t) or dei.get(t)
            if src:
                units = src.get("units", {})
                first_u = next(iter(units.values()), [])
                fy_10k = [x for x in first_u if x.get("form") == "10-K" and x.get("fy", 0) >= 2022]
                if fy_10k:
                    latest = max(fy_10k, key=lambda x: (x.get("end", ""), x.get("filed", "")))
                    hits.append((t, latest.get("end"), latest.get("filed"), latest.get("val")))
        found[gname] = hits[:2]
    print(f"  {ticker}:", json.dumps(found, ensure_ascii=False))

print("\n=== 2. FOMC STATEMENT BODY SAMPLE ===")
d11 = RAW / "market_disclosures_and_macro" / "D11_FOMC"
for fn in ["FOMC_statement_2022-06-15.txt", "FOMC_statement_2024-09-18.txt", "FOMC_statement_2026-12-09.txt"]:
    p = d11 / fn
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="replace")
        # find "For release" or "Recent indicators" or "target range"
        m = re.search(r"(For release.*?)(?:Voting for the monetary|For media inquiries|Last Update)", txt, re.S | re.I)
        body = m.group(1).strip() if m else txt[:800]
        print(f"  --- {fn} (len={len(body)}) ---")
        print("   ", body[:350].replace("\n", " "))
        m_rate = re.search(r"target range for the federal funds rate[^.]{0,160}\.", body, re.I)
        print("    RATE_SENT:", m_rate.group(0).replace("\n", " ") if m_rate else "NONE")

print("\n=== 3. SHED 2025 & SCF 2025 COLUMNS ===")
with zipfile.ZipFile(RAW / "household_surveys" / "SHED_public_use_data_2025_(CSV).zip") as zf:
    with zf.open("public2025.csv") as fh:
        shed_df = pd.read_csv(fh, nrows=5, low_memory=False)
        ef_cols = [c for c in shed_df.columns if c.startswith(("EF", "B2", "B3", "I40", "I9", "K", "weight"))]
        print("  SHED EF/B2/weight cols (first 40):", ef_cols[:40])
        for c in ["weight", "B2", "EF1", "EF3_a", "EF3_b", "EF3_c", "EF3_d", "EF3_e", "EF3_f", "EF3_g", "EF3_h", "EF5A", "EF5B", "EF6A", "EF7"]:
            if c in shed_df.columns:
                print(f"    SHED {c} sample:", shed_df[c].tolist())

with zipfile.ZipFile(RAW / "household_surveys" / "B05_SCF_2025_summary_extract_csv.zip") as zf:
    with zf.open("SCFP2025.csv") as fh:
        scf_df = pd.read_csv(fh, nrows=5)
        key_scf = [c for c in ["YY1", "Y1", "WGT", "AGE", "INCOME", "NETWORTH", "ASSET", "FIN", "LIQ", "DEBT", "HOUSES", "MRTHEL", "RETQLIQ", "STOCKS", "EQUITY", "SAVING", "CHECKING", "LEVRATIO", "PIRTOTAL", "SAVED"] if c in scf_df.columns]
        print("  SCF key cols present:", key_scf)
        print("  SCF sample row 0:", {c: scf_df.loc[0, c] for c in key_scf[:12]})

print("\n=== 4. LOCAL USD/CNY EXCEL SAMPLE ===")
fx_xlsx = pathlib.Path(r"E:\输入性金融风险-三条研究变量下载清单\新建文件夹\美元兑人民币中间价_日度_2006-12至2025-12.xlsx")
if fx_xlsx.exists():
    df_fx = pd.read_excel(fx_xlsx, nrows=5)
    print("  cols:", list(df_fx.columns))
    print(df_fx.head(3).to_dict(orient="records"))

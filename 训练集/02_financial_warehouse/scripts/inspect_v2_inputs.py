"""Quick read-only schema inspection of all Phase 2 raw external inputs."""
from __future__ import annotations

import json
import pathlib
import zipfile
import pandas as pd

RAW = pathlib.Path(r"E:\智能投顾平台\训练集\01_raw_external")

print("=== D12_BIS ===")
d12 = RAW / "market_disclosures_and_macro" / "D12_BIS"
if d12.exists():
    for f in sorted(d12.rglob("*")):
        if f.is_file():
            print(" ", f.relative_to(d12), f.stat().st_size)
            if f.suffix.lower() == ".zip":
                with zipfile.ZipFile(f) as zf:
                    for n in zf.namelist()[:5]:
                        print("    zip member:", n)
                        if n.endswith(".csv"):
                            with zf.open(n) as fh:
                                for _ in range(3):
                                    print("      ", fh.readline().decode("utf-8", errors="replace").strip()[:160])
            elif f.suffix.lower() == ".csv":
                with f.open("r", encoding="utf-8", errors="replace") as fh:
                    for _ in range(3):
                        print("    ", fh.readline().strip()[:160])

print("\n=== D09_ALFRED sample ===")
d09 = RAW / "market_disclosures_and_macro" / "D09_ALFRED"
for f in sorted(d09.glob("*.csv"))[:3]:
    print(" ", f.name)
    with f.open("r", encoding="utf-8", errors="replace") as fh:
        for _ in range(3):
            print("   ", fh.readline().strip())
print("  Total D09 CSVs:", len(list(d09.glob("*.csv"))))

print("\n=== D11_FOMC sample ===")
d11 = RAW / "market_disclosures_and_macro" / "D11_FOMC"
txts = sorted(d11.glob("FOMC_statement_*.txt"))
print("  Total FOMC statement txts:", len(txts), "first:", txts[0].name if txts else None, "last:", txts[-1].name if txts else None)
if txts:
    for sample_f in [txts[0], txts[-1]]:
        print("  ---", sample_f.name, "---")
        lines = [ln.strip() for ln in sample_f.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        for ln in lines[:12]:
            print("   ", ln[:140])

print("\n=== D02 Fed H.10 check ===")
for fn in ["D02_fed_h10_china_usd_cny.htm", "D02_fed_h10_hongkong_usd_hkd.htm"]:
    p = RAW / "macro_and_factors" / fn
    txt = p.read_text(encoding="utf-8", errors="replace")
    print(" ", fn, "len=", len(txt))
    for ln in txt.splitlines():
        if any(k in ln for k in ("<title", "China", "Hong Kong", "2024", "2025", "2026")) and len(ln.strip()) < 150:
            print("   ", ln.strip()[:120])
            break
    # print lines around first <tr
    idx = txt.find("<table")
    if idx >= 0:
        print("    table snippet:", txt[idx:idx+450].replace("\n", " ")[:400])

print("\n=== D13 Ken French ZIP members ===")
for zp in sorted((RAW / "macro_and_factors").glob("D13_*.zip")):
    with zipfile.ZipFile(zp) as zf:
        print(" ", zp.name, "->", zf.namelist())
        with zf.open(zf.namelist()[0]) as fh:
            for _ in range(8):
                print("   ", fh.readline().decode("utf-8", errors="replace").strip()[:120])

print("\n=== E02_SEC_EDGAR files ===")
e02 = RAW / "market_disclosures_and_macro" / "E02_SEC_EDGAR"
for f in sorted(e02.glob("*.json")):
    print(" ", f.name, f.stat().st_size)

print("\n=== Household surveys ZIP members ===")
hs = RAW / "household_surveys"
for zp in sorted(hs.glob("*.zip")):
    with zipfile.ZipFile(zp) as zf:
        print(" ", zp.name, "->", zf.namelist())
        for m in zf.namelist():
            if m.lower().endswith(".csv"):
                with zf.open(m) as fh:
                    hdr = fh.readline().decode("utf-8", errors="replace").strip()
                    print("    cols count:", len(hdr.split(",")), "preview:", hdr[:200])

print("\n=== D14_JST ===")
jst = RAW / "non_commercial_research" / "D14_JST" / "D14_JSTdatasetR6.xlsx"
if jst.exists():
    xl = pd.ExcelFile(jst)
    print("  sheets:", xl.sheet_names)
    df_j = xl.parse(xl.sheet_names[0], nrows=3)
    print("  cols:", list(df_j.columns))

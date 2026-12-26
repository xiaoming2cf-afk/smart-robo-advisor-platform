"""Phase 2 Independent Verification Extensions (v2.0) for E:\\智能投顾平台\\训练集\\.

Independently audits:
- Wave 3 raw downloads, ZIP CRC, non-commercial segregation, and leaked-secrets scan
- Warehouse v2.0 (2026 SZSE & 2026-2028 NYSE holiday clocks, ALFRED PIT vintages, FOMC 61,
  BIS CBPOL/EER, Ken French 5F+Mom, OFR FSI, Fed H.10 FX, SEC EDGAR filed_date<=as_of,
  US SHED/SCF calibration, D14 JST segregation, user_drive_audit)
- External Curate Phase 2 (A07 vs G01-G05 read-only hash zero-overlap, balanced curriculum)
- Platform v4 (2,500+ groups, 1,000+ DPO, 0 weekend/holiday/SEC/ALFRED/fee leaks, 0 clones)
- 10-Metric Eval Harness & Release v4 & Qwen DataLoader loss-masking verification
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import date, timedelta
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import zipfile

from verifier_core import (
    DATASET_ROOT,
    OFFICIAL_ETF_FEE_CUTOFFS,
    assistant_messages,
    extract_as_of_date,
    extract_group_ids,
    extract_iso_date,
    extract_primary_group_id,
    extract_sample_id,
    get_messages,
    load_catalog_rows,
    load_jsonl,
    normalize_prompt_text,
    parse_registry_ast,
    sha256_file,
    tool_messages,
    user_messages,
)

# Authoritative 2026 China A-share holidays from F11_szse_holiday_2026.txt (深证会〔2025〕481号)
def _date_range(start_iso: str, end_iso: str) -> Set[str]:
    d = date.fromisoformat(start_iso)
    end = date.fromisoformat(end_iso)
    out: Set[str] = set()
    while d <= end:
        out.add(d.isoformat())
        d += timedelta(days=1)
    return out


CN_2026_HOLIDAYS: Set[str] = (
    _date_range("2026-01-01", "2026-01-03")
    | _date_range("2026-02-15", "2026-02-23")
    | _date_range("2026-04-04", "2026-04-06")
    | _date_range("2026-05-01", "2026-05-05")
    | _date_range("2026-06-19", "2026-06-21")
    | _date_range("2026-09-25", "2026-09-27")
    | _date_range("2026-10-01", "2026-10-07")
)

# Authoritative 2026-2028 NYSE holidays from F05_nyse_hours_calendars.txt
US_NYSE_2026_2028_HOLIDAYS: Set[str] = frozenset({
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
    "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-12-24",
    # 2028
    "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19",
    "2028-07-04", "2028-09-04", "2028-11-23", "2028-12-25",
})

US_NYSE_EARLY_CLOSE_2026_2028: Set[str] = frozenset({
    "2026-11-27", "2026-12-24", "2027-11-26", "2028-07-03", "2028-11-24",
})

ALFRED_5_SERIES = ("CPIAUCSL", "UNRATE", "PAYEMS", "GDPC1", "FEDFUNDS")

SECRET_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{24,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("huggingface_tok", re.compile(r"\bhf_[A-Za-z0-9]{25,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("bearer_token", re.compile(r"Authorization[\"']?\s*[:=]\s*[\"']Bearer\s+[A-Za-z0-9\-_.]{24,}[\"']")),
    ("assigned_secret", re.compile(r"(?:tushare_token|fred_api_key|alphavantage_key|api_secret|client_secret)\s*[:=]\s*[\"'][A-Za-z0-9\-_]{16,}[\"']", re.IGNORECASE)),
]

CN_SYMBOLS = frozenset({"510300", "510330", "159919", "511010", "511020", "511260", "513180", "513330", "159934", "511880"})
US_SYMBOLS = frozenset({"VOO", "IVV", "SCHX", "VTI", "QQQ", "QQQM", "VGT", "XLK", "IEFA", "VEA", "EFA", "TLT", "VGLT", "SPTL", "GOVT", "GLD", "IAU", "GLDM", "VNQ", "SCHH", "IYR", "SGOV", "BIL", "SHV", "SPX.GI", "^VIX", "VIX", "AAPL", "MSFT", "NVDA", "AMZN", "JPM", "BRK-B"})


def is_cn_2026_holiday(iso_date: str) -> bool:
    return iso_date in CN_2026_HOLIDAYS


def is_us_nyse_holiday(iso_date: str) -> bool:
    return iso_date in US_NYSE_2026_2028_HOLIDAYS


def scan_for_leaked_secrets(root: Path = DATASET_ROOT) -> Dict[str, Any]:
    """Scan all project-authored code, manifests, governance, and config files for leaked raw API keys/secrets."""
    hits: List[Dict[str, str]] = []
    scanned = 0
    # Scan all authored dirs + metadata manifests; skip giant raw third-party archives/binaries/eval suites
    skip_dirs = {"public_training", "public_research_candidates", "06_external_eval_isolated", "08_verification_audit", "__pycache__", ".pytest_cache"}
    text_exts = {".py", ".json", ".csv", ".md", ".txt", ".yaml", ".yml", ".env", ".toml", ".ini"}

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if any(sd in p.parts for sd in skip_dirs):
            continue
        if p.suffix.lower() not in text_exts:
            continue
        # Skip multi-megabyte raw SEC/macro dumps (> 5 MB)
        try:
            if p.stat().st_size > 5 * 1024 * 1024:
                continue
            txt = p.read_text(encoding="utf-8-sig", errors="ignore")
        except Exception:
            continue
        scanned += 1
        for pat_name, rx in SECRET_PATTERNS:
            m = rx.search(txt)
            if m:
                hits.append({
                    "file": str(p.relative_to(root)),
                    "pattern": pat_name,
                    "redacted_preview": m.group(0)[:8] + "***",
                })
    return {"files_scanned": scanned, "secret_hits": hits}


def _norm_q_hash(text: str) -> Optional[str]:
    s = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    if len(s) < 12:
        return None
    return sha256(s.encode("utf-8")).hexdigest()


def build_isolated_eval_fingerprints(iso_root: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    """Build read-only SHA-256 prompt fingerprints across ALL 5 isolated eval sets (G01-G05).

    NEVER stores, prints, or returns raw question text — ONLY irreversible SHA-256 digests!
    """
    base = iso_root or (DATASET_ROOT / "06_external_eval_isolated")
    fp_map: Dict[str, str] = {}
    per_bench_counts: Dict[str, int] = {}

    if not base.is_dir():
        return {"hashes": fp_map, "counts": per_bench_counts}  # type: ignore[dict-item]

    def _add(bench: str, text: Any) -> None:
        h = _norm_q_hash(str(text or ""))
        if h:
            fp_map.setdefault(h, bench)
            per_bench_counts[bench] = per_bench_counts.get(bench, 0) + 1

    # G01 FinMCP-Bench
    g01 = base / "G01_FinMCP-Bench" / "benchmark_all.json"
    if g01.is_file():
        for rec in json.loads(g01.read_text(encoding="utf-8-sig")):
            if isinstance(rec, dict):
                _add("G01", rec.get("question"))
                for m in rec.get("messages") or []:
                    if isinstance(m, dict) and m.get("role") == "user":
                        _add("G01", m.get("content"))

    # G02 FinanceBench
    g02_dir = base / "G02_FinanceBench"
    if g02_dir.is_dir():
        for g02 in sorted(g02_dir.rglob("*.jsonl")):
            for rec in load_jsonl(g02):
                _add("G02", rec.get("question"))

    # G03 Fin-Eva (CSV files with 'question' column)
    g03_dir = base / "G03_Fin-Eva"
    if g03_dir.is_dir():
        for p in sorted(g03_dir.rglob("*.csv")):
            try:
                with p.open("r", encoding="utf-8-sig", newline="") as f:
                    rd = csv.DictReader(f)
                    if not rd.fieldnames:
                        continue
                    q_col = next((c for c in rd.fieldnames if c.strip().lower() in ("question", "prompt", "query", "input", "问题", "题目")), None)
                    if not q_col:
                        continue
                    for row in rd:
                        _add("G03", row.get(q_col))
            except Exception:
                continue

    # G04 CFBenchmark (Arrow IPC / jsonl / txt files)
    g04_dir = base / "G04_CFBenchmark"
    if g04_dir.is_dir():
        try:
            import pyarrow as pa
            import pyarrow.ipc as pa_ipc
            for p in sorted(g04_dir.rglob("*.arrow")):
                try:
                    with pa.memory_map(str(p), "r") as src:
                        try:
                            tbl = pa_ipc.open_stream(src).read_all()
                        except Exception:
                            src.seek(0)
                            tbl = pa_ipc.open_file(src).read_all()
                    for col in tbl.column_names:
                        if col.lower() in ("input", "instruction", "question", "prompt", "query", "text"):
                            for val in tbl[col].to_pylist():
                                _add("G04", val)
                except Exception:
                    continue
        except ImportError:
            pass

    # G05 tau2-bench (any json/jsonl task specs if present)
    g05_dir = base / "G05_tau2-bench"
    if g05_dir.is_dir():
        for p in sorted(g05_dir.rglob("*.json")):
            if p.name == "sha256_manifest.json":
                continue
            try:
                obj = json.loads(p.read_text(encoding="utf-8-sig"))
                if isinstance(obj, list):
                    for item in obj:
                        if isinstance(item, dict):
                            for k in ("question", "instruction", "prompt", "user_scenario"):
                                if item.get(k):
                                    _add("G05", item[k])
            except Exception:
                continue

    return {"hashes": fp_map, "counts": per_bench_counts}  # type: ignore[dict-item]


def audit_wave3_raw(res: Dict[str, Any], add_defect) -> Dict[str, Any]:
    """Audit Wave 3 raw acquisitions, ZIP CRCs, non-commercial segregation, B04 status & secrets."""
    raw_root = DATASET_ROOT / "01_raw_external"
    mm_root = raw_root / "market_disclosures_and_macro"
    checks: Dict[str, Any] = {}

    # 1. Secrets scan
    sec = scan_for_leaked_secrets(DATASET_ROOT)
    checks["secrets_scan"] = {"files_scanned": sec["files_scanned"], "hits": len(sec["secret_hits"])}
    for hit in sec["secret_hits"]:
        add_defect(res, "@public-fetcher", hit["file"], hit["pattern"], f"Potential raw API key/secret leaked ({hit['redacted_preview']})")

    # 2. C09 N-PORT ZIP CRC check
    c09_dir = mm_root / "C09_SEC_NPORT"
    c09_zips = sorted(c09_dir.glob("*.zip")) if c09_dir.is_dir() else []
    c09_info: List[Dict[str, Any]] = []
    for zp in c09_zips:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                bad_m = zf.testzip()
                c09_info.append({"file": zp.name, "bytes": zp.stat().st_size, "members": len(zf.namelist()), "crc_ok": bad_m is None})
                if bad_m is not None:
                    add_defect(res, "@public-fetcher", str(zp), "C09_ZIP_CRC", f"Corrupt ZIP member: {bad_m}")
        except Exception as exc:
            c09_info.append({"file": zp.name, "crc_ok": False, "error": str(exc)})
            add_defect(res, "@public-fetcher", str(zp), "C09_ZIP", f"Invalid ZIP archive: {exc}")
    checks["c09_nport_zips"] = c09_info
    if not c09_zips:
        add_defect(res, "@public-fetcher", str(c09_dir), "C09_ZIP", "No C09 SEC Form N-PORT quarterly ZIP found in C09_SEC_NPORT/")

    # 3. Check Wave 3 folders exist & non-empty
    wave3_folders = {
        "D10_BLS_BEA": mm_root / "D10_BLS_BEA",
        "product_fact_sheets": raw_root / "product_fact_sheets",
        "D08_PBOC": mm_root / "D08_PBOC",
        "D07_NBS": mm_root / "D07_NBS",
        "C06_SSE_Ann": mm_root / "C06_SSE_Ann",
        "E06_GDELT": mm_root / "E06_GDELT",
        "D14_JST_non_comm": raw_root / "non_commercial_research" / "D14_JST",
    }
    folder_counts: Dict[str, int] = {}
    for name, fdir in wave3_folders.items():
        cnt = sum(1 for p in fdir.rglob("*") if p.is_file()) if fdir.is_dir() else 0
        folder_counts[name] = cnt
        if cnt == 0:
            add_defect(res, "@public-fetcher", str(fdir), name, f"Wave 3 folder {name} missing or empty")
    checks["wave3_folder_file_counts"] = folder_counts

    # Verify all PDFs in product_fact_sheets / D08_PBOC / C10 have %PDF- magic header
    bad_pdfs: List[str] = []
    for p in raw_root.rglob("*.pdf"):
        if "user_google_drive" in p.parts:
            continue
        if p.read_bytes()[:5] != b"%PDF-":
            bad_pdfs.append(str(p.relative_to(DATASET_ROOT)))
            add_defect(res, "@public-fetcher", str(p), p.name, "Invalid PDF header (does not start with %PDF-)")
    checks["wave3_invalid_pdfs"] = bad_pdfs

    # 4. Verify B04 remains honestly manual_download_required / blocked_manual
    cat_csv = DATASET_ROOT / "00_governance" / "catalog_80_status.csv"
    if cat_csv.is_file():
        with cat_csv.open("r", encoding="utf-8-sig", newline="") as f:
            crows = list(csv.DictReader(f))
        id_col = next((c for c in crows[0].keys() if c in ("item_id", "编号", "id")), "item_id")
        st_col = next((c for c in crows[0].keys() if "status" in c.lower()), "status")
        by_id = {r[id_col].strip(): r[st_col].strip() for r in crows}
        checks["b04_status"] = by_id.get("B04")
        checks["catalog_status_counts"] = dict(Counter(by_id.values()))
        if by_id.get("B04") not in ("blocked_manual", "manual_download_required", "manual_auth_required"):
            add_defect(res, "@public-fetcher", str(cat_csv), "B04", f"B04 status unexpectedly changed to {by_id.get('B04')!r}")

    # 5. Verify G01-G05 isolation warnings + manifests
    iso_root = DATASET_ROOT / "06_external_eval_isolated"
    iso_checks: Dict[str, Any] = {}
    for sub in ("G01_FinMCP-Bench", "G02_FinanceBench", "G03_Fin-Eva", "G04_CFBenchmark", "G05_tau2-bench"):
        d = iso_root / sub
        ok = (d / "DO_NOT_TRAIN_OR_INDEX.md").is_file() and (d / "sha256_manifest.json").is_file()
        iso_checks[sub] = {"ok": ok, "files": sum(1 for p in d.rglob("*") if p.is_file()) if d.is_dir() else 0}
        if not ok:
            add_defect(res, "@public-fetcher", str(d), sub, f"Incomplete eval isolation in {sub}")
    checks["eval_g01_g05_isolation"] = iso_checks

    return checks


def audit_warehouse_v2(res_g1: Dict[str, Any], res_g2: Dict[str, Any], add_defect) -> Dict[str, Any]:
    """Independently verify Warehouse v2.0 tables, calendars, ALFRED, FOMC, SEC, SHED/SCF, JST, and PIT APIs."""
    wh = DATASET_ROOT / "02_financial_warehouse"
    pit_dir = wh / "market_macro_pit"
    checks: Dict[str, Any] = {}

    # 1. Non-commercial segregation (D14 JST + GMD)
    jst_dir = wh / "non_commercial_research" / "jst"
    jst_ok = jst_dir.is_dir() and (jst_dir / "LICENSE_NON_COMMERCIAL_ONLY.md").is_file()
    checks["jst_segregated"] = jst_ok
    if not jst_ok:
        add_defect(res_g1, "@local-warehouse", str(jst_dir), "D14_JST", "Missing non_commercial_research/jst/ or LICENSE_NON_COMMERCIAL_ONLY.md")
    if pit_dir.is_dir():
        bad_pit = [str(p) for p in pit_dir.rglob("*") if p.is_file() and any(x in p.name.lower() for x in ("gmd", "global_macro", "jst", "macrohistory"))]
        if bad_pit:
            add_defect(res_g1, "@local-warehouse", str(pit_dir), "non_comm_in_pit", f"Non-commercial files found inside market_macro_pit/: {bad_pit}")

    # 2. User Google Drive audit (all 14 files)
    gd_audit_p = wh / "user_drive_audit.json"
    if not gd_audit_p.is_file():
        add_defect(res_g1, "@local-warehouse", str(gd_audit_p), "user_drive_audit", "Missing user_drive_audit.json")
    else:
        gda = json.loads(gd_audit_p.read_text(encoding="utf-8-sig"))
        f_list = gda.get("files") or gda.get("audited_files") or (gda if isinstance(gda, list) else [])
        checks["user_drive_audit_files"] = len(f_list)
        if len(f_list) < 14:
            add_defect(res_g1, "@local-warehouse", str(gd_audit_p), "user_drive_audit", f"Expected >= 14 user_google_drive files audited, got {len(f_list)}")

    # 3. Household calibration (US SHED + SCF)
    hh_p = wh / "household_calibration" / "us_shed_scf_distributions.json"
    if not hh_p.is_file():
        add_defect(res_g2, "@local-warehouse", str(hh_p), "household_calibration", "Missing household_calibration/us_shed_scf_distributions.json")
    else:
        hh = json.loads(hh_p.read_text(encoding="utf-8-sig"))
        jur = hh.get("jurisdiction")
        no_sub = hh.get("never_substitute_for_china_incidence")
        checks["us_household_calibration"] = {"jurisdiction": jur, "never_substitute_for_china_incidence": no_sub}
        if jur != "US" or no_sub is not True:
            add_defect(res_g2, "@local-warehouse", str(hh_p), "household_calibration", f"Must tag jurisdiction='US' & never_substitute_for_china_incidence=true, got {jur!r}, {no_sub!r}")

    # 4. Official 2026-2028 Exchange Holiday Calendar JSON
    cal_p = wh / "market_calendars_2026_2028.json"
    if not cal_p.is_file():
        add_defect(res_g2, "@local-warehouse", str(cal_p), "market_calendars", "Missing market_calendars_2026_2028.json")
    else:
        cal_txt = cal_p.read_text(encoding="utf-8-sig")
        cn_hits = sum(1 for d in CN_2026_HOLIDAYS if d in cal_txt)
        us_hits = sum(1 for d in US_NYSE_2026_2028_HOLIDAYS if d in cal_txt)
        checks["calendar_coverage"] = {
            "cn_2026_holidays_matched": cn_hits, "cn_2026_expected": len(CN_2026_HOLIDAYS),
            "us_2026_2028_holidays_matched": us_hits, "us_2026_2028_expected": len(US_NYSE_2026_2028_HOLIDAYS),
        }
        if cn_hits < len(CN_2026_HOLIDAYS) or us_hits < len(US_NYSE_2026_2028_HOLIDAYS):
            add_defect(res_g2, "@local-warehouse", str(cal_p), "market_calendars", f"Holiday calendar incomplete: CN {cn_hits}/{len(CN_2026_HOLIDAYS)}, US {us_hits}/{len(US_NYSE_2026_2028_HOLIDAYS)}")

    # 5. DuckDB direct audit of PIT Parquets: macro_vintages_pit, sec_company_financials_pit, fomc_policy_events_pit
    import duckdb
    con = duckdb.connect(":memory:")
    try:
        mv_p = pit_dir / "macro_vintages_pit.parquet"
        if not mv_p.is_file():
            add_defect(res_g2, "@local-warehouse", str(mv_p), "macro_vintages_pit", "Missing market_macro_pit/macro_vintages_pit.parquet")
        else:
            rows_mv = con.execute(
                "SELECT series_id, COUNT(*), COUNT(*) FILTER (WHERE NOT is_latest AND CAST(observation_date AS VARCHAR) > CAST(vintage_date AS VARCHAR)) FROM read_parquet(?) GROUP BY series_id",
                [str(mv_p)],
            ).fetchall()
            series_found = {r[0]: r[1] for r in rows_mv}
            leaks_mv = sum(r[2] for r in rows_mv)
            checks["macro_vintages_pit"] = {"series": series_found, "vintage_lookahead_leaks": leaks_mv}
            missing_s = [s for s in ALFRED_5_SERIES if s not in series_found]
            if missing_s:
                add_defect(res_g2, "@local-warehouse", str(mv_p), "ALFRED_series", f"Missing ALFRED series: {missing_s}")
            if leaks_mv > 0:
                add_defect(res_g2, "@local-warehouse", str(mv_p), "ALFRED_lookahead", f"Found {leaks_mv} rows with observation_date > vintage_date")

        sec_p = pit_dir / "sec_company_financials_pit.parquet"
        if not sec_p.is_file():
            add_defect(res_g2, "@local-warehouse", str(sec_p), "sec_company_financials_pit", "Missing market_macro_pit/sec_company_financials_pit.parquet")
        else:
            sec_stats = con.execute(
                "SELECT COUNT(*), COUNT(DISTINCT ticker), COUNT(*) FILTER (WHERE filed_date IS NULL) FROM read_parquet(?)",
                [str(sec_p)],
            ).fetchone()
            checks["sec_company_financials_pit"] = {"rows": sec_stats[0], "tickers": sec_stats[1], "null_filed_date": sec_stats[2]}
            if sec_stats[0] == 0 or sec_stats[2] > 0:
                add_defect(res_g2, "@local-warehouse", str(sec_p), "SEC_PIT", f"Invalid SEC financials PIT table: {sec_stats}")

        fomc_p = pit_dir / "fomc_policy_events_pit.json"
        if not fomc_p.is_file():
            add_defect(res_g2, "@local-warehouse", str(fomc_p), "fomc_events", "Missing market_macro_pit/fomc_policy_events_pit.json")
        else:
            fomc = json.loads(fomc_p.read_text(encoding="utf-8-sig"))
            f_items = fomc if isinstance(fomc, list) else fomc.get("events", fomc.get("statements", []))
            checks["fomc_policy_events_pit"] = {"count": len(f_items)}
            if len(f_items) < 60:
                add_defect(res_g2, "@local-warehouse", str(fomc_p), "fomc_events", f"Expected ~61 FOMC statements, got {len(f_items)}")
    finally:
        con.close()

    # 6. Probe pit_query_engine.py v2.0 APIs directly!
    pit_py = wh / "pit_query_engine.py"
    if pit_py.is_file():
        checks["pit_v2_probes"] = _probe_pit_v2_apis(pit_py, res_g2, add_defect)

    # 7. Verify warehouse_manifest.json SHA-256s on disk
    wman_p = wh / "warehouse_manifest.json"
    if wman_p.is_file():
        wman = json.loads(wman_p.read_text(encoding="utf-8-sig"))
        bad_w = []
        for e in wman.get("files", []):
            rel = e.get("relative_path") or e.get("file") or e.get("local_path") or e.get("path") or ""
            p = Path(rel) if Path(rel).is_absolute() else (wh / rel)
            if not p.is_file():
                bad_w.append(("missing", rel))
            else:
                _, h = sha256_file(p)
                if e.get("sha256") and h != e["sha256"].lower():
                    bad_w.append(("sha_mismatch", rel))
        checks["warehouse_manifest_v2"] = {"files": len(wman.get("files", [])), "bad": len(bad_w)}
        for kind, rel in bad_w[:10]:
            add_defect(res_g1, "@local-warehouse", str(wh / rel), kind, f"warehouse_manifest.json {kind}: {rel}")

    return checks


def _probe_pit_v2_apis(pit_py: Path, res: Dict[str, Any], add_defect) -> Dict[str, Any]:
    probes: Dict[str, Any] = {}
    spec = importlib.util.spec_from_file_location("pit_v2_probe", str(pit_py))
    if spec is None or spec.loader is None:
        add_defect(res, "@local-warehouse", str(pit_py), "pit_v2_import", "Cannot load pit_query_engine.py")
        return probes
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(pit_py.parent))
    try:
        spec.loader.exec_module(mod)
    except Exception as exc:
        add_defect(res, "@local-warehouse", str(pit_py), "pit_v2_import", f"Import error: {exc}")
        return probes
    finally:
        if sys.path and sys.path[0] == str(pit_py.parent):
            sys.path.pop(0)

    def _call(name: str, *args: Any, **kwargs: Any) -> Any:
        fn = getattr(mod, name, None)
        if fn is None:
            raise AttributeError(f"Missing v2.0 API {name}")
        return fn(*args, **kwargs)

    # Probe A: CN Spring Festival 2026 settlement skip (2026-02-13 Fri -> must skip 2026-02-15..23 -> >= 2026-02-24!)
    try:
        cn_sf = _call("get_settlement_schedule", "CN", "equity_etf", "2026-02-13")
        sd = str((cn_sf or {}).get("settle_date") or (cn_sf or {}).get("settlement_date") or "")
        ok = sd >= "2026-02-24"
        probes["cn_spring_festival_skip"] = {"ok": ok, "settle_date": sd}
        if not ok:
            add_defect(res, "@local-warehouse", str(pit_py), "holiday_cn_sf", f"CN settlement on 2026-02-13 did not skip Spring Festival (2026-02-15..23): got {cn_sf}")
    except Exception as exc:
        add_defect(res, "@local-warehouse", str(pit_py), "holiday_cn_sf", f"Exception: {exc}")

    # Probe B: US Independence Day 2026 skip (2026-07-02 Thu -> skip 2026-07-03 holiday + weekend -> 2026-07-06 Mon!)
    try:
        us_j4 = _call("get_settlement_schedule", "US", "etf", "2026-07-02")
        sd = str((us_j4 or {}).get("settle_date") or (us_j4 or {}).get("settlement_date") or "")
        ok = sd == "2026-07-06"
        probes["us_july4_2026_skip"] = {"ok": ok, "settle_date": sd}
        if not ok:
            add_defect(res, "@local-warehouse", str(pit_py), "holiday_us_july4", f"US T+1 on 2026-07-02 must skip 2026-07-03 holiday -> 2026-07-06, got {us_j4}")
    except Exception as exc:
        add_defect(res, "@local-warehouse", str(pit_py), "holiday_us_july4", f"Exception: {exc}")

    # Probe C: ALFRED macro vintage & revision history
    try:
        m_old = _call("get_macro_as_of", "PAYEMS", "2020-04-01", "2020-06-30")
        m_rev = _call("get_macro_revision_history", "PAYEMS", "2020-04-01")
        v_dt = str((m_old or {}).get("vintage_date") or "")
        ok_m = bool(m_old) and (not v_dt or v_dt <= "2020-06-30") and bool(m_rev)
        probes["alfred_payems_vintage"] = {"ok": ok_m, "as_of_2020_06_30": m_old}
        if not ok_m:
            add_defect(res, "@local-warehouse", str(pit_py), "get_macro_as_of", f"ALFRED probe failed: old={m_old}, rev={m_rev}")
    except Exception as exc:
        add_defect(res, "@local-warehouse", str(pit_py), "get_macro_as_of", f"Exception: {exc}")

    # Probe D: FOMC, BIS, FX, Ken French APIs
    for api_name, call_args in [
        ("get_fomc_statements_as_of", ("2024-06-30", 3)),
        ("get_bis_policy_rate_as_of", ("US", "2024-06-30")),
        ("get_fx_rate_as_of", ("USD/CNY", "2024-06-28")),
        ("get_factor_returns_window", ("2024-01-01", "2024-06-30")),
    ]:
        try:
            out = _call(api_name, *call_args)
            ok = bool(out)
            probes[api_name] = {"ok": ok, "type": type(out).__name__}
            if not ok:
                add_defect(res, "@local-warehouse", str(pit_py), api_name, f"{api_name}{call_args} returned empty: {out!r}")
        except Exception as exc:
            add_defect(res, "@local-warehouse", str(pit_py), api_name, f"Exception on {api_name}: {exc}")

    # Probe E: SEC EDGAR filed_date <= as_of_date strict point-in-time guard
    try:
        fin = _call("get_company_financials_as_of", "AAPL", "2024-06-30")
        latest = (fin.get("latest_filing") if isinstance(fin, dict) else None) or fin
        filed = extract_iso_date(latest.get("filed_date") if isinstance(latest, dict) else None)
        filings_list = fin.get("filings", []) if isinstance(fin, dict) else []
        all_ok = all((extract_iso_date(f.get("filed_date")) or "9999-99-99") <= "2024-06-30" for f in filings_list if isinstance(f, dict))
        ok = bool(fin) and (filed is not None and filed <= "2024-06-30") and all_ok
        probes["sec_aapl_2024_06_30"] = {"ok": ok, "filed_date": filed, "visible_filings": len(filings_list)}
        if not ok:
            add_defect(res, "@local-warehouse", str(pit_py), "get_company_financials_as_of", f"SEC PIT guard failed for AAPL as of 2024-06-30: filed={filed}, all_ok={all_ok}")
    except Exception as exc:
        add_defect(res, "@local-warehouse", str(pit_py), "get_company_financials_as_of", f"Exception: {exc}")

    return probes


def audit_external_phase2(res_g1: Dict[str, Any], res_g5: Dict[str, Any], res_g6: Dict[str, Any], add_defect) -> Dict[str, Any]:
    """Audit A07 step_verification (0 overlap vs G01-G05 & sft_dev) and balanced curriculum."""
    ext = DATASET_ROOT / "04_curated_external"
    checks: Dict[str, Any] = {}

    eval_fps = build_isolated_eval_fingerprints()
    eval_hash_map: Dict[str, str] = eval_fps["hashes"]  # type: ignore[assignment]
    checks["isolated_eval_fingerprints"] = eval_fps["counts"]

    # 1. A07 step_verification
    sv_dir = ext / "step_verification"
    a07_tr_p = sv_dir / "A07_step_verification_train.jsonl"
    a07_dv_p = sv_dir / "A07_step_verification_dev.jsonl"
    a07_rep_p = sv_dir / "A07_audit_report.json"

    for req_p in (a07_tr_p, a07_dv_p, a07_rep_p):
        if not req_p.is_file():
            add_defect(res_g1, "@external-curate", str(req_p), req_p.name, f"Missing Phase 2 A07 artifact: {req_p.name}")

    if a07_tr_p.is_file() and a07_dv_p.is_file():
        tr_rows = load_jsonl(a07_tr_p)
        dv_rows = load_jsonl(a07_dv_p)
        eval_hits = 0
        tr_q: Set[str] = set()
        tr_g: Set[str] = set()
        sup_err = 0

        for sp_label, rows in (("train", tr_rows), ("dev", dv_rows)):
            for idx, r in enumerate(rows):
                sid = extract_sample_id(r, idx)
                sup = r.get("supervise_roles")
                if sup != ["assistant"]:
                    sup_err += 1
                    if sup_err <= 10:
                        add_defect(res_g5, "@external-curate", f"A07_{sp_label}", sid, f"Invalid supervise_roles={sup!r}")
                for u in user_messages(r):
                    qh = _norm_q_hash(u)
                    if qh and qh in eval_hash_map:
                        eval_hits += 1
                        if eval_hits <= 15:
                            add_defect(res_g6, "@external-curate", f"A07_{sp_label}", sid, f"A07 prompt overlaps isolated eval benchmark {eval_hash_map[qh]}!")
                    if sp_label == "train" and qh:
                        tr_q.add(qh)
                    elif sp_label == "dev" and qh and qh in tr_q:
                        add_defect(res_g6, "@external-curate", "A07_train vs A07_dev", sid, "A07 question crosses train/dev split")
                g = extract_primary_group_id(r)
                if sp_label == "train" and g:
                    tr_g.add(g)
                elif sp_label == "dev" and g and g in tr_g:
                    add_defect(res_g6, "@external-curate", "A07_train vs A07_dev", sid, f"A07 group {g} crosses train/dev split")

        # Also check A07 vs existing 04_curated_external/sft_dev
        sft_dev_q: Set[str] = set()
        sft_dev_p = ext / "sft_dev" / "external_sft_dev.jsonl"
        if sft_dev_p.is_file():
            for r in load_jsonl(sft_dev_p):
                for u in user_messages(r):
                    h = _norm_q_hash(u)
                    if h:
                        sft_dev_q.add(h)
        a07_vs_sft_dev = sum(1 for r in tr_rows if any(_norm_q_hash(u) in sft_dev_q for u in user_messages(r)))
        if a07_vs_sft_dev > 0:
            add_defect(res_g6, "@external-curate", str(a07_tr_p), "A07_vs_sft_dev", f"{a07_vs_sft_dev} A07 train prompts collide with external_sft_dev.jsonl")

        checks["a07_step_verification"] = {
            "train_rows": len(tr_rows),
            "dev_rows": len(dv_rows),
            "eval_g01_g05_overlaps": eval_hits,
            "a07_train_vs_sft_dev_overlaps": a07_vs_sft_dev,
            "loss_mask_errors": sup_err,
        }

    # 2. Balanced external curriculum files
    bal_tr = ext / "sft_train" / "external_sft_train_balanced.jsonl"
    bal_dv = ext / "sft_dev" / "external_sft_dev_balanced.jsonl"
    if not bal_tr.is_file() or not bal_dv.is_file():
        add_defect(res_g1, "@external-curate", str(ext), "balanced_curriculum", "Missing external_sft_{train,dev}_balanced.jsonl")
    else:
        btr = load_jsonl(bal_tr)
        bdv = load_jsonl(bal_dv)
        tr_groups = {g for r in btr for g in extract_group_ids(r)}
        dv_groups = {g for r in bdv for g in extract_group_ids(r)}
        shared_g = tr_groups & dv_groups
        tr_prompts = {_norm_q_hash(" || ".join(user_messages(r))) for r in btr}
        dv_prompts = {_norm_q_hash(" || ".join(user_messages(r))) for r in bdv}
        shared_p = (tr_prompts & dv_prompts) - {None}
        bal_eval_hits = sum(1 for r in (btr + bdv) if any(_norm_q_hash(u) in eval_hash_map for u in user_messages(r)))
        checks["external_balanced_curriculum"] = {
            "train_rows": len(btr),
            "dev_rows": len(bdv),
            "shared_groups": len(shared_g),
            "shared_prompts": len(shared_p),
            "eval_g01_g05_overlaps": bal_eval_hits,
        }
        if shared_g:
            add_defect(res_g6, "@external-curate", "external_sft_balanced", "groups", f"{len(shared_g)} shared group IDs across balanced train/dev")
        if shared_p:
            add_defect(res_g6, "@external-curate", "external_sft_balanced", "prompts", f"{len(shared_p)} shared prompts across balanced train/dev")
        if bal_eval_hits:
            add_defect(res_g6, "@external-curate", "external_sft_balanced", "eval_leak", f"{bal_eval_hits} rows overlap isolated eval benchmarks G01-G05")

    return checks


def check_record_phase2_bitemporal(row: Dict[str, Any], path_str: str, owner: str, res_g2: Dict[str, Any], stats: Counter, add_defect) -> None:
    """Extra Phase 2 bitemporal checks: SEC filed_date <= as_of, ALFRED vintage_date <= as_of, and 2026 CN/US holiday non-trading dates."""
    sid = extract_sample_id(row, 0)
    as_of = extract_as_of_date(row)
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    prov = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    calc_in = row.get("calc_inputs") if isinstance(row.get("calc_inputs"), dict) else {}

    if as_of:
        for cname, c in (("row", row), ("metadata", meta), ("provenance", prov), ("calc_inputs", calc_in)):
            for dk in ("filed_date", "vintage_date", "statement_release_date"):
                dt = extract_iso_date(c.get(dk))
                if dt:
                    stats[f"checked_{dk}"] += 1
                    if dt > as_of:
                        stats[f"violation_{dk}"] += 1
                        add_defect(res_g2, owner, path_str, sid, f"Phase 2 lookahead leak: {cname}.{dk}={dt} > as_of_date={as_of}")

    for tm in tool_messages(row):
        try:
            data = json.loads(tm)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        inner = data.get("result") if isinstance(data.get("result"), dict) else (data.get("data") if isinstance(data.get("data"), dict) else data)
        if not isinstance(inner, dict):
            inner = data
        rec_as_of = extract_iso_date(data.get("as_of") or inner.get("as_of")) or as_of
        rec_status = str(data.get("status") or inner.get("status") or "ok").lower()

        if rec_as_of:
            for dk in ("filed_date", "vintage_date"):
                dt = extract_iso_date(inner.get(dk) or data.get(dk))
                if dt:
                    stats[f"checked_tool_{dk}"] += 1
                    if dt > rec_as_of:
                        stats[f"violation_tool_{dk}"] += 1
                        add_defect(res_g2, owner, path_str, sid, f"Tool receipt lookahead: {dk}={dt} > as_of={rec_as_of}")

        # Holiday non-trading date check on status=="ok" close prices
        if rec_status == "ok" and (inner.get("close") is not None or inner.get("secondary_close") is not None):
            sym = re.sub(r"\.(SH|SZ|HK|US)$", "", str(inner.get("symbol") or inner.get("ticker") or inner.get("instrument") or "").strip().upper())
            td = extract_iso_date(inner.get("trade_date") or inner.get("date"))
            if td and sym:
                wd = date.fromisoformat(td).weekday()
                if wd >= 5 and (sym in CN_SYMBOLS or sym in US_SYMBOLS):
                    stats["weekend_trade_date_violations"] += 1
                    add_defect(res_g2, owner, path_str, sid, f"Weekend non-trading date with ok close price: {sym} on {td}")
                if sym in CN_SYMBOLS and is_cn_2026_holiday(td):
                    stats["cn_2026_holiday_violations"] += 1
                    add_defect(res_g2, owner, path_str, sid, f"CN 2026 official holiday non-trading date with ok close price: {sym} on {td}")
                if sym in US_SYMBOLS and is_us_nyse_holiday(td):
                    stats["us_nyse_holiday_violations"] += 1
                    add_defect(res_g2, owner, path_str, sid, f"US NYSE official holiday non-trading date with ok close price: {sym} on {td}")


def audit_eval_harness_and_dataloader(res_g5: Dict[str, Any], res_g7: Dict[str, Any], add_defect) -> Dict[str, Any]:
    """Verify 10-Metric Eval Harness (tests + report) and Qwen DataLoader Loss-Masking Validator."""
    checks: Dict[str, Any] = {}

    # 1. Eval harness unit tests + baseline_eval_report.json
    eh_dir = DATASET_ROOT / "05_platform_dataset" / "eval_harness"
    eh_test = eh_dir / "test_eval_harness.py"
    eh_rep = eh_dir / "baseline_eval_report.json"

    if not eh_test.is_file():
        add_defect(res_g7, "@platform-builder", str(eh_test), "eval_harness", "Missing 05_platform_dataset/eval_harness/test_eval_harness.py")
    else:
        proc = subprocess.run([sys.executable, "-B", str(eh_test)], capture_output=True, text=True, timeout=60)
        checks["eval_harness_tests"] = {"returncode": proc.returncode}
        if proc.returncode != 0:
            add_defect(res_g7, "@platform-builder", str(eh_test), "eval_harness_test", f"Eval harness tests failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:300]}")

    if not eh_rep.is_file():
        add_defect(res_g7, "@platform-builder", str(eh_rep), "baseline_eval_report", "Missing 05_platform_dataset/eval_harness/baseline_eval_report.json")
    else:
        rep = json.loads(eh_rep.read_text(encoding="utf-8-sig"))
        rep_txt = json.dumps(rep, ensure_ascii=False)
        # Expect all 10 modules represented (either top-level or nested under systems[*]["modules"])
        modules = rep.get("modules") or rep.get("metrics_by_module") or rep.get("business_metrics_10") or rep.get("metrics")
        if not modules and isinstance(rep.get("systems"), dict):
            first_sys = next((v for v in rep["systems"].values() if isinstance(v, dict) and v.get("modules")), None)
            if first_sys:
                modules = first_sys["modules"]
        mod_cnt = len(modules) if isinstance(modules, (dict, list)) else 0
        sys_cnt = len(rep.get("systems", {})) if isinstance(rep.get("systems"), dict) else 0
        has_sim_prov = "simulated_verified_engine" in rep_txt or "simulated" in rep_txt.lower()
        checks["baseline_eval_report"] = {"module_count": mod_cnt, "systems_compared": sys_cnt, "has_simulated_provenance": has_sim_prov}
        if mod_cnt < 10:
            add_defect(res_g7, "@platform-builder", str(eh_rep), "baseline_eval_report", f"Expected >= 10 business metric modules in baseline_eval_report.json, found {mod_cnt}")
        if not has_sim_prov:
            add_defect(res_g7, "@platform-builder", str(eh_rep), "baseline_eval_report", "baseline_eval_report.json must explicitly report simulated-engine provenance")

    # 2. Qwen DataLoader loss-masking validator
    dl_py = DATASET_ROOT / "07_training_ready" / "validate_qwen_dataloader.py"
    if not dl_py.is_file():
        add_defect(res_g5, "@platform-builder", str(dl_py), "validate_qwen_dataloader", "Missing 07_training_ready/validate_qwen_dataloader.py")
    else:
        proc = subprocess.run([sys.executable, "-B", str(dl_py)], capture_output=True, text=True, timeout=180)
        out_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        checks["qwen_dataloader_validator"] = {"returncode": proc.returncode, "output_tail": out_txt.strip()[-400:]}
        if proc.returncode != 0:
            add_defect(res_g5, "@platform-builder", str(dl_py), "qwen_dataloader", f"validate_qwen_dataloader.py failed (rc={proc.returncode}): {out_txt[-300:]}")
        # Also verify source of validate_qwen_dataloader.py actually checks -100 masking for system/user/tool
        src = dl_py.read_text(encoding="utf-8-sig")
        if "-100" not in src:
            add_defect(res_g5, "@platform-builder", str(dl_py), "qwen_dataloader", "validate_qwen_dataloader.py does not reference ignore_index=-100 masking")

    return checks

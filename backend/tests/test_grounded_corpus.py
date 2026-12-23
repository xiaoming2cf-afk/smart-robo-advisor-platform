"""
Pytest Verification Suite for Sol-Data `corpus` stage:
  - Exact counts: Train 1,200 (300 families × 4 variants), Dev 300 (50/task), Blind 300 (50/task)
  - Zero group overlap (`splitGroupOverlap == 0`) across familyId, entityId, dateBucket, templateGroup
  - Zero artificial tags (`CASE-`, `D01`, `<think>`, etc.) in any message
  - Zero regression fixture leakage (A1-A3 dates `2006-01-03`/`2006-01-04`, B1-B3 exact tuple)
  - 100% pass on independent secondary verifier + verifier genuinely catches injected corruptions
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from training.data_factory.grounded_corpus import (
    ARTIFICIAL_TAG_RE,
    DEV_PER_TASK,
    BLIND_PER_TASK,
    FORBIDDEN_DATES,
    OUTPUT_DIR,
    TRAIN_TASK_FAMILIES,
    UST_PARQUET,
    _load_real_sources,
    build_grounded_corpus,
    verify_sample_independently,
)

REQUIRED_KEYS = (
    "sampleId", "familyId", "split", "task", "variant", "sourceKind", "rights",
    "sourceRefs", "asOf", "dataVersion", "messages", "tools", "expectedAction",
    "requiredFields", "forbiddenActions", "checks", "tolerances", "evidenceRefs",
    "executionLog", "numericCheck", "sourceCheck", "timeCheck", "replayCheck",
    "reviewer", "reason", "status",
)


@pytest.mark.skipif(not UST_PARQUET.exists(), reason="Curated real datasets missing")
def test_grounded_corpus_manifest_counts_and_zero_overlap() -> None:
    manifest_path = OUTPUT_DIR / "样本清单.json"
    if not manifest_path.exists():
        build_grounded_corpus(OUTPUT_DIR)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["counts"]["train"] == 1200
    assert manifest["counts"]["train_families"] == 300
    assert manifest["counts"]["dev"] == 300
    assert manifest["counts"]["blind"] == 300
    assert manifest["counts"]["quarantined"] == 0
    assert manifest["splitGroupOverlap"] == 0

    for key, pairs in manifest["group_overlap_detail"].items():
        assert pairs["train_dev"] == 0, f"Overlap train_dev on {key}"
        assert pairs["train_blind"] == 0, f"Overlap train_blind on {key}"
        assert pairs["dev_blind"] == 0, f"Overlap dev_blind on {key}"

    # Verify exact per-task budgets
    for task, n_fam in TRAIN_TASK_FAMILIES.items():
        assert manifest["task_counts"]["train"][task] == n_fam * 4
        assert manifest["task_counts"]["dev"][task] == DEV_PER_TASK
        assert manifest["task_counts"]["blind"][task] == BLIND_PER_TASK


@pytest.mark.skipif(not UST_PARQUET.exists(), reason="Curated real datasets missing")
def test_every_sample_schema_clean_tags_and_secondary_verification() -> None:
    real = _load_real_sources()
    seen_groups = {
        sp: {"familyId": set(), "entityId": set(), "dateBucket": set(), "templateGroup": set()}
        for sp in ("train", "dev", "blind")
    }
    file_map = {
        "train": OUTPUT_DIR / "训练集.jsonl",
        "dev": OUTPUT_DIR / "开发集.jsonl",
        "blind": OUTPUT_DIR / "封存测试集.jsonl",
    }

    for sp, fp in file_map.items():
        assert fp.exists(), f"Missing {fp}"
        rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for rec in rows:
            for k in REQUIRED_KEYS:
                assert k in rec, f"Missing required key {k} in {rec.get('sampleId')}"
            assert rec["reviewer"] == "pending_human_review"
            assert rec["numericCheck"] is True
            assert rec["sourceCheck"] is True
            assert rec["timeCheck"] is True
            assert rec["replayCheck"] is True
            assert rec["asOf"] not in FORBIDDEN_DATES

            for gk in seen_groups[sp]:
                seen_groups[sp][gk].add(rec[gk])

            # Check ZERO artificial tags or hidden CoT in user/assistant messages
            for m in rec["messages"][1:]:
                txt = str(m.get("content") or "")
                assert not ARTIFICIAL_TAG_RE.search(txt), f"Artificial tag found in {rec['sampleId']}: {txt}"

            # Re-run independent secondary verifier live
            ok, reason, _ = verify_sample_independently(rec, real)
            assert ok is True, f"Secondary verifier failed on {rec['sampleId']}: {reason}"

    # Verify pairwise disjointness independently from JSONL files
    for gk in ("familyId", "entityId", "dateBucket", "templateGroup"):
        assert len(seen_groups["train"][gk] & seen_groups["dev"][gk]) == 0
        assert len(seen_groups["train"][gk] & seen_groups["blind"][gk]) == 0
        assert len(seen_groups["dev"][gk] & seen_groups["blind"][gk]) == 0


@pytest.mark.skipif(not UST_PARQUET.exists(), reason="Curated real datasets missing")
def test_secondary_verifier_catches_injected_corruptions() -> None:
    real = _load_real_sources()
    train_rows = [json.loads(ln) for ln in (OUTPUT_DIR / "训练集.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    # 1. Corrupt cash gap math
    bad_cash = copy.deepcopy(next(r for r in train_rows if r["task"] == "cash" and r["variant"] == "normal"))
    bad_cash["checks"]["gap_fen"] += 100
    ok, reason, flags = verify_sample_independently(bad_cash, real)
    assert ok is False and flags["numericCheck"] is False and "cash_math_mismatch" in reason

    # 2. Inject artificial tag
    bad_tag = copy.deepcopy(train_rows[0])
    bad_tag["messages"][1]["content"] = "CASE-001 " + bad_tag["messages"][1]["content"]
    ok, reason, flags = verify_sample_independently(bad_tag, real)
    assert ok is False and flags["sourceCheck"] is False and "artificial_tag" in reason

    # 3. Leak A1 date into markets
    bad_date = copy.deepcopy(next(r for r in train_rows if r["task"] == "markets" and r["variant"] == "normal"))
    bad_date["checks"]["date"] = "2006-01-03"
    ok, reason, flags = verify_sample_independently(bad_date, real)
    assert ok is False and flags["timeCheck"] is False and "a1_a3_forbidden_date_leaked" in reason

    # 4. Infeasible portfolio falsely claimed approved
    bad_pf = copy.deepcopy(next(r for r in train_rows if r["task"] == "portfolio" and r["variant"] == "condition_shift"))
    bad_pf["messages"][-1]["content"] = "已经批准执行该组合。"
    ok, reason, flags = verify_sample_independently(bad_pf, real)
    assert ok is False and flags["replayCheck"] is False and "infeasible_portfolio_claimed_approved" in reason

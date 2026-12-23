"""
Pytest Verification Suite for P4 Corpus Leakage Elimination (`T053`) & Blind Isolation (`T054`):
  - Exact v2 counts: Train 1,200 (300 families × 4), Dev 300 (50/task), Blind 300 (50/task)
  - 0 cross-split group overlap (familyId, entityId, dateBucket, templateGroup)
  - 0 exact user-text overlap & 0 exact 4-tuple overlap across Train/Dev/Blind
  - Near-duplicate SimHash/Jaccard report recorded in `v2_manifest.json`
  - Strict `visible_turn.v2` & `judge_case.v2` separation verified via `evaluation/neon.py check -`
  - `CorpusLoader` blocks `training` and `dev_selection` callers from reading blind files
    and logs immutable audit entry on `official_eval` blind access
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from training.data_factory.grounded_corpus import (
    UST_PARQUET,
    V2_OUTPUT_DIR,
    CorpusLoader,
    generate_v2_corpus,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NEON_SCRIPT = REPO_ROOT / "evaluation" / "neon.py"


def _load_neon_schema(schema_name: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-B", str(NEON_SCRIPT), schema_name],
        text=True,
        capture_output=True,
        encoding="utf-8",
        cwd=str(REPO_ROOT),
        check=True,
    )
    return json.loads(proc.stdout)


def _validate_against_schema(obj: object, schema: dict, path: str = "$") -> None:
    import re as _re

    if "const" in schema:
        assert obj == schema["const"], f"{path}: expected const {schema['const']!r}, got {obj!r}"
    if "enum" in schema:
        assert obj in schema["enum"], f"{path}: {obj!r} not in enum {schema['enum']}"
    expected_type = schema.get("type")
    if expected_type == "object":
        assert isinstance(obj, dict), f"{path}: expected object, got {type(obj).__name__}"
        for req in schema.get("required", []):
            assert req in obj, f"{path}: missing required key {req!r}"
        props = schema.get("properties", {})
        add_props = schema.get("additionalProperties", True)
        for k, v in obj.items():
            if k in props:
                _validate_against_schema(v, props[k], f"{path}.{k}")
            elif add_props is False:
                raise AssertionError(f"{path}: unexpected additional property {k!r}")
            elif isinstance(add_props, dict):
                _validate_against_schema(v, add_props, f"{path}.{k}")
    elif expected_type == "array":
        assert isinstance(obj, list), f"{path}: expected array, got {type(obj).__name__}"
        if "minItems" in schema:
            assert len(obj) >= schema["minItems"], f"{path}: len {len(obj)} < minItems {schema['minItems']}"
        item_schema = schema.get("items")
        if item_schema:
            for idx, item in enumerate(obj):
                _validate_against_schema(item, item_schema, f"{path}[{idx}]")
    elif expected_type == "string":
        assert isinstance(obj, str), f"{path}: expected string, got {type(obj).__name__}"
        if "minLength" in schema:
            assert len(obj) >= schema["minLength"], f"{path}: len {len(obj)} < minLength {schema['minLength']}"
        if "pattern" in schema:
            assert _re.match(schema["pattern"], obj), f"{path}: {obj!r} does not match {schema['pattern']}"
    elif expected_type == "integer":
        assert isinstance(obj, int) and not isinstance(obj, bool), f"{path}: expected integer, got {type(obj).__name__}"
        if "minimum" in schema:
            assert obj >= schema["minimum"], f"{path}: {obj} < minimum {schema['minimum']}"
        if "maximum" in schema:
            assert obj <= schema["maximum"], f"{path}: {obj} > maximum {schema['maximum']}"


@pytest.mark.skipif(not UST_PARQUET.exists(), reason="Curated real datasets missing")
def test_v2_zero_leakage_and_manifest_integrity() -> None:
    manifest_path = V2_OUTPUT_DIR / "v2_manifest.json"
    if not manifest_path.exists():
        generate_v2_corpus(V2_OUTPUT_DIR)
    m = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Exact counts
    assert m["counts"]["train"] == 1200
    assert m["counts"]["train_families"] == 300
    assert m["counts"]["dev"] == 300
    assert m["counts"]["blind"] == 300

    # Zero group, user-text, and 4-tuple overlap!
    assert m["splitGroupOverlap"] == 0
    for k, d in m["group_overlap_detail"].items():
        assert d == {"train_dev": 0, "train_blind": 0, "dev_blind": 0}, f"Overlap on {k}: {d}"
    assert m["exact_user_text_overlap"] == {"train_dev": 0, "train_blind": 0, "dev_blind": 0}
    assert m["exact_4tuple_overlap"] == {"train_dev": 0, "train_blind": 0, "dev_blind": 0}

    # Both raw-byte and LF-normalized SHA-256 hashes recorded for every file
    for fname in ("v2_train.jsonl", "v2_dev.jsonl", "v2_dev_judge.jsonl", "v2_blind.jsonl", "v2_blind_judge.jsonl"):
        info = m["hashes"][fname]
        assert len(info["raw_bytes_sha256"]) == 64
        assert len(info["lf_normalized_sha256"]) == 64

    # Near-duplicate report present
    nd = m["near_duplicate_report"]
    assert "method" in nd and "max_cross_split_jaccard" in nd and "flagged_count" in nd


@pytest.mark.skipif(not UST_PARQUET.exists(), reason="Curated real datasets missing")
def test_v2_visible_and_judge_schemas_pass_neon_check() -> None:
    forbidden_in_visible = {
        "allowed_actions", "required_questions", "prohibited_actions",
        "required_checks", "numbers_fen", "evidence_refs", "family_key", "split",
    }
    for vis_name, jdg_name, exp_split in [
        ("v2_dev.jsonl", "v2_dev_judge.jsonl", "dev"),
        ("v2_blind.jsonl", "v2_blind_judge.jsonl", "blind"),
    ]:
        vis_rows = [json.loads(ln) for ln in (V2_OUTPUT_DIR / vis_name).read_text(encoding="utf-8").splitlines() if ln.strip()]
        jdg_rows = [json.loads(ln) for ln in (V2_OUTPUT_DIR / jdg_name).read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(vis_rows) == 300
        assert len(jdg_rows) == 300
        assert [r["turn_token"] for r in vis_rows] == [r["turn_token"] for r in jdg_rows]

        # Validate visible turns contain ZERO judge fields
        for vr in vis_rows:
            assert not (set(vr.keys()) & forbidden_in_visible)
            assert vr["schema_version"] == "visible_turn.v2"
        for jr in jdg_rows:
            assert jr["schema_version"] == "judge_case.v2"
            assert jr["split"] == exp_split

        # Validate ALL 300 visible_turn.v2 and ALL 300 judge_case.v2 rows against official NEON schemas!
        vis_schema = _load_neon_schema("visible_turn.v2")
        jdg_schema = _load_neon_schema("judge_case.v2")
        seen_tasks: set[str] = set()
        for vr, jr in zip(vis_rows, jdg_rows):
            seen_tasks.add(jr["task"])
            _validate_against_schema(vr, vis_schema)
            _validate_against_schema(jr, jdg_schema)
        assert len(seen_tasks) == 6


@pytest.mark.skipif(not UST_PARQUET.exists(), reason="Curated real datasets missing")
def test_corpus_loader_blind_isolation_and_audit_log(tmp_path: Path) -> None:
    audit_log = tmp_path / "blind_audit.log"
    loader = CorpusLoader(corpus_dir=V2_OUTPUT_DIR, audit_log_path=audit_log)

    # 1. `training` caller can read train ONLY
    assert len(loader.load_jsonl("v2_train.jsonl", caller="training")) == 1200
    for forbidden in ("v2_dev.jsonl", "v2_dev_judge.jsonl", "v2_blind.jsonl", "v2_blind_judge.jsonl"):
        with pytest.raises(PermissionError):
            loader.load_jsonl(forbidden, caller="training")

    # 2. `dev_selection` caller can read train & dev, NEVER blind
    assert len(loader.load_jsonl("v2_dev.jsonl", caller="dev_selection")) == 300
    assert len(loader.load_jsonl("v2_dev_judge.jsonl", caller="dev_selection")) == 300
    for forbidden in ("v2_blind.jsonl", "v2_blind_judge.jsonl"):
        with pytest.raises(PermissionError):
            loader.load_jsonl(forbidden, caller="dev_selection")

    # 3. `official_eval` caller CAN read blind and writes immutable audit log
    assert len(loader.load_jsonl("v2_blind.jsonl", caller="official_eval", purpose="p4_final_eval")) == 300
    assert len(loader.load_jsonl("v2_blind_judge.jsonl", caller="official_eval", purpose="p4_final_eval")) == 300
    assert audit_log.exists()
    entries = [json.loads(ln) for ln in audit_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) == 2
    assert {e["file"] for e in entries} == {"v2_blind.jsonl", "v2_blind_judge.jsonl"}
    assert all(e["caller"] == "official_eval" and len(e["sha256"]) == 64 for e in entries)

    # 4. Unknown caller rejected outright
    with pytest.raises(PermissionError):
        loader.load_jsonl("v2_train.jsonl", caller="rogue_script")

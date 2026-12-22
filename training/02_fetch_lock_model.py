"""
Phase 03 — Qwen3.5-4B Base Model Fetcher & Immutable SHA-256 Lockfile Verifier.

Strictly locks `Qwen/Qwen3.5-4B` from ModelScope or HuggingFace (never allows silent
substitution to any smaller base model), downloads full safetensors & tokenizer weights,
generates an immutable `manifest.sha256` lockfile, and verifies every byte on demand.

Usage:
  python training/02_fetch_lock_model.py --dry-run
  python training/02_fetch_lock_model.py --source modelscope --download --verify
  python training/02_fetch_lock_model.py --model-dir "E:\\智能投顾系统\\01_基础模型\\Qwen3.5-4B" --verify
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

import yaml

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = WORKSPACE_ROOT / "training" / "config" / "qwen35_4b_enterprise.yaml"


def assert_locked_model_id(requested_repo: str, cfg: Dict[str, Any]) -> None:
    """Enforces strict Qwen3.5-4B model lock and blocks smaller-model substitution."""
    allowed = {
        cfg["base_model"]["repositories"]["huggingface"]["repo_id"],
        cfg["base_model"]["repositories"]["modelscope"]["repo_id"],
    }
    forbidden = set(cfg["base_model"].get("forbidden_fallback_models", []))
    if requested_repo in forbidden or requested_repo not in allowed:
        raise ValueError(
            f"[MODEL LOCK VIOLATION] Requested '{requested_repo}' is prohibited! "
            f"Only locked Qwen3.5-4B repos {sorted(allowed)} are permitted; smaller-model substitution is forbidden."
        )


def compute_file_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def generate_sha256_manifest(model_dir: Path, lockfile_name: str = "manifest.sha256") -> Tuple[Path, Dict[str, Any]]:
    """Generates an immutable `manifest.sha256` over all weights, config, and tokenizer files."""
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    files = sorted(
        p for p in model_dir.rglob("*") if p.is_file() and p.name != lockfile_name and not p.name.endswith(".lock")
    )
    entries: List[Dict[str, Any]] = []
    lines: List[str] = []
    total_bytes = 0

    for fp in files:
        rel = fp.relative_to(model_dir).as_posix()
        digest = compute_file_sha256(fp)
        sz = fp.stat().st_size
        total_bytes += sz
        entries.append({"relative_path": rel, "sha256": digest, "bytes": sz})
        lines.append(f"{digest}  {rel}")

    lock_path = model_dir / lockfile_name
    lock_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    meta = {
        "lockfile": str(lock_path),
        "file_count": len(entries),
        "total_gb": round(total_bytes / (1024 ** 3), 4),
        "entries": entries,
    }
    return lock_path, meta


def verify_sha256_manifest(model_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Verifies every entry in `manifest.sha256` plus presence of required safetensors/config files."""
    lockfile_name = cfg["base_model"]["local_storage"]["lockfile_name"]
    lock_path = model_dir / lockfile_name
    if not lock_path.exists():
        return {"verified": False, "error": f"Lockfile not found: {lock_path}", "checked_files": 0}

    mismatches: List[str] = []
    missing: List[str] = []
    checked = 0
    seen_files = set()

    for line in lock_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected_hash, rel_path = line.split(None, 1)
        rel_path = rel_path.strip()
        seen_files.add(rel_path)
        target = model_dir / rel_path
        if not target.exists():
            missing.append(rel_path)
            continue
        actual_hash = compute_file_sha256(target)
        checked += 1
        if actual_hash.lower() != expected_hash.lower():
            mismatches.append(f"{rel_path}: expected={expected_hash[:12]}.. got={actual_hash[:12]}..")

    required_files = cfg["base_model"]["integrity_policy"]["required_files"]
    missing_required = [rf for rf in required_files if not (model_dir / rf).exists()]
    safetensors_found = list(model_dir.glob(cfg["base_model"]["integrity_policy"]["weight_file_glob"]))

    verified = (len(mismatches) == 0) and (len(missing) == 0) and (len(missing_required) == 0) and (len(safetensors_found) > 0)
    return {
        "verified": verified,
        "checked_files": checked,
        "safetensors_shards": len(safetensors_found),
        "missing_from_lockfile": missing,
        "missing_required_files": missing_required,
        "checksum_mismatches": mismatches,
    }


def download_qwen35_4b(source: str, model_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Downloads Qwen3.5-4B weights from ModelScope or HuggingFace into `model_dir`."""
    repo_cfg = cfg["base_model"]["repositories"][source]
    repo_id = repo_cfg["repo_id"]
    assert_locked_model_id(repo_id, cfg)
    model_dir.mkdir(parents=True, exist_ok=True)

    if source == "modelscope":
        try:
            from modelscope import snapshot_download  # type: ignore
        except ImportError as exc:
            raise RuntimeError("modelscope is not installed. Run: pip install modelscope") from exc
        local_path = snapshot_download(model_id=repo_id, local_dir=str(model_dir), revision=repo_cfg.get("revision"))
        return {"source": "modelscope", "repo_id": repo_id, "local_dir": str(local_path)}

    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is not installed. Run: pip install huggingface_hub") from exc
    local_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(model_dir),
        revision=repo_cfg.get("revision", "main"),
    )
    return {"source": "huggingface", "repo_id": repo_id, "local_dir": str(local_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 03: Fetch & SHA-256 Lock Qwen3.5-4B Base Weights")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Enterprise YAML config path")
    parser.add_argument("--source", choices=["modelscope", "huggingface"], default="modelscope", help="Download registry")
    parser.add_argument("--repo-id", type=str, default=None, help="Override repo_id (strictly validated against Qwen3.5-4B lock)")
    parser.add_argument("--model-dir", type=str, default=None, help="Target local directory for Qwen3.5-4B weights")
    parser.add_argument("--dry-run", action="store_true", help="Inspect model lock, policy & local cache status without 8GB download")
    parser.add_argument("--download", action="store_true", help="Download weights from ModelScope/HuggingFace")
    parser.add_argument("--generate-lock", action="store_true", help="Generate manifest.sha256 for existing weights")
    parser.add_argument("--verify", action="store_true", help="Verify manifest.sha256 integrity")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    repo_id = args.repo_id or cfg["base_model"]["repositories"][args.source]["repo_id"]
    assert_locked_model_id(repo_id, cfg)

    model_dir = Path(args.model_dir) if args.model_dir else (WORKSPACE_ROOT / cfg["base_model"]["local_storage"]["repo_cache_dir"])

    if args.dry_run or (not args.download and not args.generate_lock and not args.verify):
        local_exists = model_dir.exists()
        lockfile = model_dir / cfg["base_model"]["local_storage"]["lockfile_name"]
        safetensors = list(model_dir.glob("*.safetensors")) if local_exists else []
        plan = {
            "status": "DRY_RUN_LOCK_VERIFIED",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "canonical_model": cfg["base_model"]["canonical_name"],
            "strict_lock_enforced": cfg["base_model"]["strict_lock_enforced"],
            "allow_smaller_model_substitution": cfg["base_model"]["allow_smaller_model_substitution"],
            "selected_source": args.source,
            "locked_repo_id": repo_id,
            "target_model_dir": str(model_dir),
            "enterprise_dir": cfg["base_model"]["local_storage"]["enterprise_dir"],
            "local_weights_present": len(safetensors) > 0,
            "local_lockfile_present": lockfile.exists(),
            "required_files": cfg["base_model"]["integrity_policy"]["required_files"],
            "next_command_on_workstation": f"python training/02_fetch_lock_model.py --source {args.source} --download --generate-lock --verify",
        }
        out_plan = WORKSPACE_ROOT / "training" / "artifacts" / "model_lock_inspection.json"
        out_plan.parent.mkdir(parents=True, exist_ok=True)
        out_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    result: Dict[str, Any] = {"locked_repo_id": repo_id, "model_dir": str(model_dir)}
    if args.download:
        result["download"] = download_qwen35_4b(args.source, model_dir, cfg)
    if args.generate_lock or args.download:
        lock_path, meta = generate_sha256_manifest(model_dir, cfg["base_model"]["local_storage"]["lockfile_name"])
        result["lockfile_generated"] = {"path": str(lock_path), "file_count": meta["file_count"], "total_gb": meta["total_gb"]}
    if args.verify:
        ver = verify_sha256_manifest(model_dir, cfg)
        result["verification"] = ver
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if ver["verified"] else 1

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

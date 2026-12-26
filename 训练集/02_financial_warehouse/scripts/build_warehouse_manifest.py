"""Build SHA-256 warehouse_manifest.json for E:\\智能投顾平台\\训练集\\02_financial_warehouse\\."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(r"E:\智能投顾平台\训练集\02_financial_warehouse")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    entries = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.name == "warehouse_manifest.json":
            continue
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        is_non_comm = rel.startswith("non_commercial_research/")
        entries.append({
            "relative_path": rel,
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "commercial_safe": not is_non_comm,
            "quarantine_zone": "non_commercial_research" if is_non_comm else "standard_warehouse",
        })
    manifest = {
        "schema_version": "financial_warehouse_manifest.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "warehouse_root": str(ROOT),
        "total_files": len(entries),
        "total_bytes": sum(e["size_bytes"] for e in entries),
        "non_commercial_quarantined_files": sum(1 for e in entries if not e["commercial_safe"]),
        "files": entries,
    }
    (ROOT / "warehouse_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote warehouse_manifest.json: {manifest['total_files']} files, {manifest['total_bytes']} bytes")


if __name__ == "__main__":
    main()

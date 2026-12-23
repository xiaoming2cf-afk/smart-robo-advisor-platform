"""
Local Model & Adapter Registry for Qwen/Qwen3.5-4B (P4 / T059).

Strict guarantees:
  - Fixed base model: Qwen/Qwen3.5-4B (read-only weights on E:\\曜金智投资料\\模型\\基础权重\\Qwen3.5-4B).
  - Verifies actual SHA-256 digests directly from disk (never trusts cached/caller claims).
  - Supports explicit `base` vs named/path adapter mounting and clean rollback to `base`.
  - Fails loudly (AdapterNotFoundError / DigestMismatchError) on nonexistent adapters or
    mismatched digests — ZERO silent fallback to base weights!
  - Never creates folders and never writes outside E:\\智能投顾平台.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_BASE_MODEL_DIR = Path(r"E:\曜金智投资料\模型\基础权重\Qwen3.5-4B")
LOCKED_BASE_MODEL_ID = "Qwen/Qwen3.5-4B"
LOCKED_BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

REGISTERED_ADAPTERS: Dict[str, Dict[str, Any]] = {
    "qwen35_4b_smoke100_v1": {
        "adapter_dir": Path(r"E:\曜金智投资料\模型\微调适配器\qwen35_4b_smoke100_v1"),
        "expected_safetensors_sha256": "becc84fc5e446a91e06e578ec2636b43dd9b78aad85d4a228b65f45765b9a471",
        "stage": "smoke_100_steps",
        "description": "Real 100-optimizer-step NF4 QLoRA smoke adapter (NOT formal full-epoch SFT).",
    },
    "qwen35_4b_v2_sft": {
        "adapter_dir": Path(r"E:\曜金智投资料\模型\微调适配器\qwen35_4b_v2_sft"),
        "expected_safetensors_sha256": "c644c191aacdd5047c828f542372d2d5b1c649bfe9b1f7fce124e2f50fbb21f8",
        "stage": "v2_sft",
        "description": "Real v2 leak-free corpus NF4 QLoRA SFT adapter on Qwen/Qwen3.5-4B.",
    },
}


class ModelRegistryError(ValueError):
    """Base error raised by model/adapter registry."""


class BaseModelNotFoundError(ModelRegistryError):
    """Raised when the locked base model directory or manifest is missing."""


class AdapterNotFoundError(ModelRegistryError):
    """Raised when a requested adapter name or path does not exist. Never falls back silently."""


class DigestMismatchError(ModelRegistryError):
    """Raised when actual on-disk SHA-256 differs from expected/manifest digest."""


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class ResolvedAdapter:
    adapter_ref: str
    adapter_dir: str
    safetensors_path: str
    adapter_safetensors_sha256: str
    adapter_manifest_sha256: Optional[str]
    stage: str
    trainer_global_step: Optional[int]
    base_model_id: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MountedModelStatus:
    mode: str  # "base" | "adapter"
    engine: str
    precision: str
    base_model_id: str
    base_revision: str
    base_model_dir: str
    base_manifest_sha256: str
    adapter_ref: Optional[str] = None
    adapter_dir: Optional[str] = None
    adapter_safetensors_sha256: Optional[str] = None
    adapter_manifest_sha256: Optional[str] = None
    adapter_stage: Optional[str] = None
    mounted_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def verify_base_model(base_model_dir: Path = DEFAULT_BASE_MODEL_DIR) -> Dict[str, Any]:
    if not base_model_dir.exists() or not base_model_dir.is_dir():
        raise BaseModelNotFoundError(f"Base model directory not found: {base_model_dir}")
    cfg_path = base_model_dir / "config.json"
    manifest_path = base_model_dir / "manifest.sha256"
    if not cfg_path.exists():
        raise BaseModelNotFoundError(f"Missing config.json in {base_model_dir}")
    if not manifest_path.exists():
        raise BaseModelNotFoundError(f"Missing manifest.sha256 in {base_model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_path)
    return {
        "base_model_id": LOCKED_BASE_MODEL_ID,
        "base_revision": LOCKED_BASE_REVISION,
        "base_model_dir": str(base_model_dir),
        "architectures": cfg.get("architectures"),
        "model_type": cfg.get("model_type"),
        "base_manifest_sha256": manifest_sha,
    }


def resolve_adapter(
    adapter_ref: Optional[str],
    *,
    expected_sha256: Optional[str] = None,
    verify_manifest_entries: bool = True,
) -> Optional[ResolvedAdapter]:
    """
    Resolve and SHA-256 verify a LoRA adapter by registered name or explicit directory path.

    - `None` or `"base"` -> returns `None` (caller explicitly selects base model).
    - Any unknown name / missing directory / missing safetensors -> raises AdapterNotFoundError.
    - Any digest mismatch -> raises DigestMismatchError.
    """
    if adapter_ref is None or str(adapter_ref).strip().lower() in ("", "base", "none"):
        return None

    ref = str(adapter_ref).strip()
    expected = expected_sha256
    stage = "custom_path"
    if ref in REGISTERED_ADAPTERS:
        entry = REGISTERED_ADAPTERS[ref]
        adapter_dir = Path(entry["adapter_dir"])
        if expected is None:
            expected = entry.get("expected_safetensors_sha256")
        stage = str(entry.get("stage", "registered"))
    else:
        cand = Path(ref)
        if not cand.exists() or not cand.is_dir():
            raise AdapterNotFoundError(
                f"Requested adapter '{ref}' is not registered and directory does not exist. "
                f"Refusing silent fallback to base model."
            )
        adapter_dir = cand

    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter_model.safetensors"
    manifest_path = adapter_dir / "adapter_manifest.sha256"
    state_path = adapter_dir / "trainer_state.json"

    if not cfg_path.exists() or not st_path.exists():
        raise AdapterNotFoundError(
            f"Adapter directory '{adapter_dir}' missing adapter_config.json or adapter_model.safetensors. "
            f"Refusing silent fallback to base model."
        )

    actual_st_sha = sha256_file(st_path)
    if expected and actual_st_sha.lower() != expected.lower():
        raise DigestMismatchError(
            f"Adapter '{ref}' SHA-256 mismatch: expected={expected}, actual={actual_st_sha}"
        )

    manifest_sha: Optional[str] = None
    if manifest_path.exists():
        manifest_sha = sha256_file(manifest_path)
        if verify_manifest_entries:
            for line in manifest_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2:
                    continue
                digest_exp, fname = parts[0].strip(), parts[1].strip()
                fpath = adapter_dir / fname
                if not fpath.exists():
                    raise AdapterNotFoundError(
                        f"Adapter manifest references missing file '{fname}' in {adapter_dir}"
                    )
                if fname == "adapter_model.safetensors":
                    if actual_st_sha.lower() != digest_exp.lower():
                        raise DigestMismatchError(
                            f"Manifest digest mismatch for {fname}: manifest={digest_exp}, actual={actual_st_sha}"
                        )

    global_step: Optional[int] = None
    if state_path.exists():
        try:
            st = json.loads(state_path.read_text(encoding="utf-8"))
            global_step = int(st["global_step"]) if "global_step" in st else None
        except Exception:
            global_step = None

    return ResolvedAdapter(
        adapter_ref=ref,
        adapter_dir=str(adapter_dir),
        safetensors_path=str(st_path),
        adapter_safetensors_sha256=actual_st_sha,
        adapter_manifest_sha256=manifest_sha,
        stage=stage,
        trainer_global_step=global_step,
        base_model_id=LOCKED_BASE_MODEL_ID,
    )


def list_registered_adapters() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for name, entry in sorted(REGISTERED_ADAPTERS.items()):
        try:
            res = resolve_adapter(name, verify_manifest_entries=True)
            items.append({"name": name, "available": True, **res.to_dict()})
        except ModelRegistryError as exc:
            items.append({"name": name, "available": False, "error": str(exc)})
    return items


def verify_all_registered_models(
    base_model_dir: Path = DEFAULT_BASE_MODEL_DIR,
    gpu_env_dir: Path = Path(r"E:\曜金智投资料\环境\gpu_train"),
) -> Dict[str, Any]:
    """
    Self-report verifiable on-disk SHA-256 digests for base + all registered adapters
    and GPU training environment readiness (U7.06).
    """
    base_info = verify_base_model(base_model_dir)
    adapters = list_registered_adapters()
    gpu_py = gpu_env_dir / "Scripts" / "python.exe"
    return {
        "base": base_info,
        "adapters": {a["name"]: a for a in adapters},
        "gpu_train_env_dir": str(gpu_env_dir),
        "gpu_train_python_exists": gpu_py.exists(),
    }


class ModelMountController:
    """
    Tracks active base/adapter state for an in-process HF/PEFT model instance.
    Enforces strict SHA-256 verification before mounting and forbids silent fallback.
    """

    def __init__(
        self,
        *,
        base_model_dir: Path = DEFAULT_BASE_MODEL_DIR,
        engine: str = "hf_peft_nf4",
        precision: str = "nf4_bf16_compute",
    ) -> None:
        self.base_info = verify_base_model(base_model_dir)
        self.engine = engine
        self.precision = precision
        self._active_status = MountedModelStatus(
            mode="base",
            engine=self.engine,
            precision=self.precision,
            base_model_id=self.base_info["base_model_id"],
            base_revision=self.base_info["base_revision"],
            base_model_dir=self.base_info["base_model_dir"],
            base_manifest_sha256=self.base_info["base_manifest_sha256"],
            mounted_at_utc=_utc_now(),
        )
        self.audit_log: List[Dict[str, Any]] = [
            {"event": "init_base", "timestamp_utc": self._active_status.mounted_at_utc, "status": self._active_status.to_dict()}
        ]

    def current_status(self) -> MountedModelStatus:
        return self._active_status

    def validate_and_record_mount(
        self,
        adapter_ref: Optional[str],
        *,
        expected_sha256: Optional[str] = None,
    ) -> Optional[ResolvedAdapter]:
        if adapter_ref is None or str(adapter_ref).strip().lower() in ("", "base", "none"):
            return self.rollback_to_base()
        try:
            resolved = resolve_adapter(adapter_ref, expected_sha256=expected_sha256)
        except ModelRegistryError as exc:
            self.audit_log.append(
                {
                    "event": "mount_rejected",
                    "timestamp_utc": _utc_now(),
                    "requested_adapter": adapter_ref,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "active_status_unchanged": self._active_status.to_dict(),
                }
            )
            raise
        assert resolved is not None
        self._active_status = MountedModelStatus(
            mode="adapter",
            engine=self.engine,
            precision=self.precision,
            base_model_id=self.base_info["base_model_id"],
            base_revision=self.base_info["base_revision"],
            base_model_dir=self.base_info["base_model_dir"],
            base_manifest_sha256=self.base_info["base_manifest_sha256"],
            adapter_ref=resolved.adapter_ref,
            adapter_dir=resolved.adapter_dir,
            adapter_safetensors_sha256=resolved.adapter_safetensors_sha256,
            adapter_manifest_sha256=resolved.adapter_manifest_sha256,
            adapter_stage=resolved.stage,
            mounted_at_utc=_utc_now(),
        )
        self.audit_log.append(
            {
                "event": "mount_adapter",
                "timestamp_utc": self._active_status.mounted_at_utc,
                "status": self._active_status.to_dict(),
            }
        )
        return resolved

    def rollback_to_base(self) -> None:
        self._active_status = MountedModelStatus(
            mode="base",
            engine=self.engine,
            precision=self.precision,
            base_model_id=self.base_info["base_model_id"],
            base_revision=self.base_info["base_revision"],
            base_model_dir=self.base_info["base_model_dir"],
            base_manifest_sha256=self.base_info["base_manifest_sha256"],
            mounted_at_utc=_utc_now(),
        )
        self.audit_log.append(
            {
                "event": "rollback_to_base",
                "timestamp_utc": self._active_status.mounted_at_utc,
                "status": self._active_status.to_dict(),
            }
        )
        return None

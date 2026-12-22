"""
Phase 01 — Real Local GPU / CUDA / VRAM / BF16 / ML Stack Diagnostics.

Inspects actual NVIDIA GPU hardware via `nvidia-smi`, PyTorch CUDA/BF16 capability,
installed LLM fine-tuning & inference packages (`transformers`, `peft`, `bitsandbytes`,
`accelerate`, `trl`, `datasets`, `vllm`, `llama_cpp`, `xgrammar`, `outlines`, `modelscope`),
system RAM, CPU cores, and disk capacity, then recommends the optimal Qwen3.5-4B hardware
profile from `training/config/qwen35_4b_enterprise.yaml`.

Outputs: `training/artifacts/env_report.json`
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import importlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

import yaml

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = WORKSPACE_ROOT / "training" / "config" / "qwen35_4b_enterprise.yaml"
DEFAULT_OUTPUT = WORKSPACE_ROOT / "training" / "artifacts" / "env_report.json"


def _get_system_ram_gb() -> Optional[float]:
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024 ** 3), 2)
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 ** 2), 2)
    except Exception:
        return None
    return None


def _query_nvidia_smi() -> Dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "gpus": [], "driver_version": None, "cuda_driver_version": None}

    gpus: List[Dict[str, Any]] = []
    driver_ver: Optional[str] = None
    cuda_ver: Optional[str] = None

    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=index,name,driver_version,memory.total,memory.free,memory.used,compute_cap,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 8:
                    driver_ver = parts[2]
                    mem_total_mib = float(parts[3])
                    mem_free_mib = float(parts[4])
                    mem_used_mib = float(parts[5])
                    compute_cap = parts[6]
                    try:
                        cc_float = float(compute_cap)
                    except ValueError:
                        cc_float = 0.0
                    gpus.append(
                        {
                            "index": int(parts[0]),
                            "name": parts[1],
                            "driver_version": parts[2],
                            "vram_total_mib": mem_total_mib,
                            "vram_total_gb": round(mem_total_mib / 1024.0, 2),
                            "vram_free_mib": mem_free_mib,
                            "vram_used_mib": mem_used_mib,
                            "compute_capability": compute_cap,
                            "hardware_bf16_capable": cc_float >= 8.0,
                            "temperature_c": float(parts[7]) if parts[7].replace(".", "", 1).isdigit() else None,
                        }
                    )
    except Exception as exc:
        return {"available": False, "error": str(exc), "gpus": []}

    # Also grab CUDA Version header from standard nvidia-smi output
    try:
        p2 = subprocess.run([smi], capture_output=True, text=True, timeout=10, check=False)
        for token in p2.stdout.split():
            pass
        import re

        m = re.search(r"CUDA Version:\s*([0-9.]+)", p2.stdout)
        if m:
            cuda_ver = m.group(1)
    except Exception:
        pass

    return {
        "available": len(gpus) > 0,
        "driver_version": driver_ver,
        "cuda_driver_version": cuda_ver,
        "gpus": gpus,
    }


def _probe_packages() -> Dict[str, Dict[str, Any]]:
    pkg_names = [
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
        "accelerate",
        "datasets",
        "trl",
        "vllm",
        "llama_cpp",
        "xgrammar",
        "outlines",
        "modelscope",
        "huggingface_hub",
        "safetensors",
        "numpy",
        "scipy",
        "pandas",
        "yaml",
        "pydantic",
    ]
    results: Dict[str, Dict[str, Any]] = {}
    for name in pkg_names:
        spec = importlib.util.find_spec(name)
        if spec is None:
            results[name] = {"installed": False, "version": None}
        else:
            try:
                mod = importlib.import_module(name)
                ver = getattr(mod, "__version__", "installed")
                results[name] = {"installed": True, "version": str(ver)}
            except Exception as exc:
                results[name] = {"installed": True, "version": f"import_error: {exc}"}
    return results


def _probe_torch_cuda(packages: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not packages["torch"]["installed"]:
        return {
            "torch_installed": False,
            "torch_version": None,
            "cuda_built_version": None,
            "cuda_available": False,
            "bf16_runtime_supported": False,
            "cpu_only_build": False,
        }
    import torch

    ver = str(torch.__version__)
    cuda_built = getattr(torch.version, "cuda", None)
    cuda_avail = bool(torch.cuda.is_available())
    bf16_ok = bool(cuda_avail and torch.cuda.is_bf16_supported())
    return {
        "torch_installed": True,
        "torch_version": ver,
        "cuda_built_version": cuda_built,
        "cuda_available": cuda_avail,
        "bf16_runtime_supported": bf16_ok,
        "cpu_only_build": (cuda_built is None) or ("+cpu" in ver),
        "device_count": int(torch.cuda.device_count()) if cuda_avail else 0,
    }


def build_env_report(config_path: Path) -> Dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    nvidia = _query_nvidia_smi()
    packages = _probe_packages()
    torch_info = _probe_torch_cuda(packages)
    du = shutil.disk_usage(str(WORKSPACE_ROOT))
    c_free_gb: Optional[float] = None
    if os.name == "nt" and Path("C:/").exists():
        try:
            c_free_gb = round(shutil.disk_usage("C:/").free / (1024 ** 3), 2)
        except Exception:
            c_free_gb = None

    max_vram_gb = max((g["vram_total_gb"] for g in nvidia.get("gpus", [])), default=0.0)
    hw_bf16 = any(g.get("hardware_bf16_capable", False) for g in nvidia.get("gpus", []))

    missing_training_pkgs = [
        p for p in ("transformers", "peft", "bitsandbytes", "accelerate", "datasets", "trl") if not packages[p]["installed"]
    ]
    missing_serving_pkgs = [p for p in ("vllm", "llama_cpp") if not packages[p]["installed"]]

    remediation_steps: List[str] = []
    if max_vram_gb >= 16.0:
        recommended_profile = "hp_p900_workstation_bf16_dora"
        readiness = "PRODUCTION_WORKSTATION_READY" if (torch_info["cuda_available"] and not missing_training_pkgs) else "CUDA_OR_DEPS_INSTALL_REQUIRED"
    elif max_vram_gb >= 7.5:
        recommended_profile = "rtx_4060_8gb_nf4_qlora"
        readiness = "LOCAL_8GB_SMOKE_READY" if (torch_info["cuda_available"] and not missing_training_pkgs) else "GPU_DETECTED_NEEDS_CUDA_WHEEL_AND_LLM_DEPS"
    else:
        recommended_profile = "hp_p900_workstation_bf16_dora"
        readiness = "NO_LOCAL_GPU_OFFLOAD_TO_HP_P900"

    if nvidia["available"] and torch_info.get("cpu_only_build"):
        remediation_steps.append(
            "Detected NVIDIA GPU via nvidia-smi, but PyTorch is currently a CPU-only wheel "
            f"({torch_info['torch_version']}). Install CUDA PyTorch wheel: "
            "pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124"
        )
    if missing_training_pkgs:
        remediation_steps.append(
            "Install Qwen3.5-4B fine-tuning stack: pip install " + " ".join(missing_training_pkgs) + " safetensors modelscope"
        )
    if c_free_gb is not None and c_free_gb < 50.0:
        remediation_steps.append(
            f"System drive C: has only {c_free_gb} GB free while workspace drive has {round(du.free / (1024 ** 3), 2)} GB free. "
            "MUST redirect HF_HOME, MODELSCOPE_CACHE, and TORCH_HOME to E:\\智能投顾系统\\01_基础模型 before downloading Qwen3.5-4B (~8-16 GB)."
        )
    if len(missing_serving_pkgs) == 2:
        remediation_steps.append(
            "Install local air-gapped inference engine (zero external LLM dependency): "
            "pip install llama-cpp-python (Windows/Edge) or pip install vllm xgrammar (Linux/HP P900 Workstation)"
        )

    profile_spec = cfg["hardware_profiles"][recommended_profile]
    return {
        "schema_version": "2.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "locked_base_model": cfg["base_model"]["canonical_name"],
        "system": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "python_executable": sys.executable,
            "cpu_logical_cores": os.cpu_count(),
            "system_ram_gb": _get_system_ram_gb(),
            "workspace_drive_free_gb": round(du.free / (1024 ** 3), 2),
            "workspace_drive_total_gb": round(du.total / (1024 ** 3), 2),
            "system_c_drive_free_gb": c_free_gb,
        },
        "nvidia_hardware": nvidia,
        "torch_cuda_runtime": torch_info,
        "packages": packages,
        "recommendation": {
            "readiness_status": readiness,
            "recommended_profile_id": recommended_profile,
            "recommended_profile_name": profile_spec["display_name"],
            "production_target_profile_id": "hp_p900_workstation_bf16_dora",
            "detected_max_vram_gb": max_vram_gb,
            "hardware_bf16_capable": hw_bf16,
            "estimated_peak_vram_gb": profile_spec["optimization"]["estimated_peak_vram_gb"],
            "precision_mode": "NF4_QLoRA_BF16_Compute" if profile_spec["precision"]["load_in_4bit"] else "BF16_DoRA_FullPrecision",
            "deprecated_raw_int8_lora": True,
            "missing_training_packages": missing_training_pkgs,
            "remediation_steps": remediation_steps,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 01: Local GPU/CUDA/VRAM/BF16 & Package Diagnostics")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG), help="Path to qwen35_4b_enterprise.yaml")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="Path to write env_report.json")
    args = parser.parse_args()

    report = build_env_report(Path(args.config))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "status": "OK",
        "output_report": str(out_path),
        "locked_base_model": report["locked_base_model"],
        "gpus": [
            f"{g['name']} ({g['vram_total_gb']} GB, CC {g['compute_capability']}, BF16={g['hardware_bf16_capable']})"
            for g in report["nvidia_hardware"].get("gpus", [])
        ],
        "cuda_driver_version": report["nvidia_hardware"].get("cuda_driver_version"),
        "torch_version": report["torch_cuda_runtime"].get("torch_version"),
        "torch_cuda_available": report["torch_cuda_runtime"].get("cuda_available"),
        "recommended_profile": report["recommendation"]["recommended_profile_id"],
        "readiness_status": report["recommendation"]["readiness_status"],
        "workspace_free_gb": report["system"]["workspace_drive_free_gb"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

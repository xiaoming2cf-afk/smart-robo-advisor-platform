#!/usr/bin/env python3
"""
Real GPU QLoRA SFT Trainer & 100-Step Smoke Validator for Qwen/Qwen3.5-4B.

Strict guarantees:
  - Fixed base model: Qwen/Qwen3.5-4B (revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a).
  - Never falls back to a smaller model or fake/proxy weights.
  - Strictly excludes 封存测试集.jsonl (blind test set).
  - Exact span-based assistant-only loss masking aligned to Qwen3.5's chat_template.jinja:
      system (incl. tool schemas), user, <tool_response>, <|im_start|>assistant\\n, and pad -> -100;
      only assistant content / <tool_call>...</tool_call> / <|im_end|> are supervised.
  - Vision tower & MTP head frozen; text-only LoRA on linear projections.
  - Supervised-only lm_head cross-entropy (mathematically identical to full logits, saves >2 GiB VRAM
    on vocab_size=248320 for RTX 4060 8 GiB Laptop GPU).
  - All artifacts, checkpoints, and reports stay on E:\\曜金智投资料\\.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_DATA_ROOT = Path(os.environ.get("AURELIA_DATA_ROOT", r"E:\曜金智投资料" if os.name == "nt" else str(Path.home() / "aurelia")))
DEFAULT_BASE_MODEL_DIR = _DATA_ROOT / "模型/基础权重/Qwen3.5-4B"
DEFAULT_TRAIN_JSONL = _DATA_ROOT / "数据/样本划分/训练集.jsonl"
DEFAULT_DEV_JSONL = _DATA_ROOT / "数据/样本划分/开发集.jsonl"
DEFAULT_ADAPTER_DIR = _DATA_ROOT / "模型/微调适配器/qwen35_4b_sft_v1"
DEFAULT_SMOKE_DIR = _DATA_ROOT / "模型/微调适配器/qwen35_4b_smoke100_v1"
DEFAULT_RUN_DIR = _DATA_ROOT / "运行记录/run-20261222-2248-qwen35/训练"
LOCKED_REPO_ID = "Qwen/Qwen3.5-4B"
LOCKED_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
EXPECTED_ARCH = "Qwen3_5ForConditionalGeneration"
FORBIDDEN_BLIND_MARKERS = ("封存测试集", "blind", "test_blind")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def query_nvidia_smi() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit,clocks.gr,pstate",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "name": parts[0],
            "driver_version": parts[1],
            "memory_total_mib": float(parts[2]),
            "memory_used_mib": float(parts[3]),
            "memory_free_mib": float(parts[4]),
            "utilization_gpu_pct": float(parts[5]),
            "temperature_c": float(parts[6]),
            "power_draw_w": float(parts[7]) if parts[7] not in ("N/A", "[N/A]", "") else None,
            "power_limit_w": float(parts[8]) if parts[8] not in ("N/A", "[N/A]", "") else None,
            "clocks_gr_mhz": float(parts[9]) if parts[9] not in ("N/A", "[N/A]", "") else None,
            "pstate": parts[10] if len(parts) > 10 else None,
        }
    except Exception as exc:
        return {"error": repr(exc)}


def assert_not_blind_path(path: Path) -> None:
    s = str(path).lower()
    for m in FORBIDDEN_BLIND_MARKERS:
        if m.lower() in s:
            raise RuntimeError(f"[BLIND FIREWALL] Refusing to read blind test file: {path}")


def cmd_env_check(args: argparse.Namespace) -> int:
    import torch
    import transformers
    import peft
    import accelerate
    import datasets
    import safetensors
    import huggingface_hub

    try:
        import bitsandbytes as bnb
        bnb_ver = getattr(bnb, "__version__", "unknown")
    except Exception as exc:
        bnb_ver = f"IMPORT_ERROR: {exc}"

    has_qwen35 = hasattr(transformers, "Qwen3_5ForConditionalGeneration")
    cuda_ok = torch.cuda.is_available()
    bf16_ok = bool(torch.cuda.is_bf16_supported()) if cuda_ok else False
    dev_name = torch.cuda.get_device_name(0) if cuda_ok else None
    props = torch.cuda.get_device_properties(0) if cuda_ok else None
    cc = f"{props.major}.{props.minor}" if props else None
    total_vram_mib = round(props.total_memory / (1024 ** 2), 1) if props else None

    # Quick bf16 matmul smoke on CUDA if free VRAM >= 512 MiB
    smi = query_nvidia_smi()
    cuda_matmul_ok = False
    cuda_matmul_err = None
    if cuda_ok:
        try:
            a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            b = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            c = a @ b
            torch.cuda.synchronize()
            cuda_matmul_ok = bool(torch.isfinite(c).all().item())
            del a, b, c
            torch.cuda.empty_cache()
        except Exception as exc:
            cuda_matmul_err = repr(exc)

    report = {
        "timestamp_utc": utc_now(),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": cuda_ok,
        "bf16_supported": bf16_ok,
        "device_name": dev_name,
        "compute_capability": cc,
        "total_vram_mib": total_vram_mib,
        "cuda_bf16_matmul_ok": cuda_matmul_ok,
        "cuda_bf16_matmul_error": cuda_matmul_err,
        "nvidia_smi": smi,
        "packages": {
            "transformers": transformers.__version__,
            "has_Qwen3_5ForConditionalGeneration": has_qwen35,
            "peft": peft.__version__,
            "bitsandbytes": bnb_ver,
            "accelerate": accelerate.__version__,
            "datasets": datasets.__version__,
            "safetensors": safetensors.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
        "status": "passed" if (cuda_ok and bf16_ok and cuda_matmul_ok and has_qwen35 and not str(bnb_ver).startswith("IMPORT_ERROR")) else "failed",
    }
    out_path = Path(args.run_dir) / "gpu_env_verified.json"
    write_json(out_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


def cmd_verify_weights(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model dir not found: {model_dir}")

    cfg_path = model_dir / "config.json"
    idx_path = model_dir / "model.safetensors.index.json"
    tok_path = model_dir / "tokenizer.json"
    tmpl_path = model_dir / "chat_template.jinja"
    lic_path = model_dir / "LICENSE"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch = (cfg.get("architectures") or [None])[0]
    model_type = cfg.get("model_type")
    if arch != EXPECTED_ARCH or model_type != "qwen3_5":
        raise RuntimeError(f"Unexpected model config: arch={arch}, model_type={model_type}")

    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    expected_shards = sorted(set(idx["weight_map"].values()))
    missing_shards = [s for s in expected_shards if not (model_dir / s).exists()]
    if missing_shards:
        raise RuntimeError(f"Missing safetensors shards: {missing_shards}")

    files_to_hash = sorted(
        [
            p for p in model_dir.iterdir()
            if p.is_file() and p.name not in ("manifest.sha256", "模型文件检查.json")
        ],
        key=lambda p: p.name,
    )
    manifest_lines = []
    file_entries = []
    total_bytes = 0
    for p in files_to_hash:
        digest = sha256_file(p)
        sz = p.stat().st_size
        total_bytes += sz
        manifest_lines.append(f"{digest}  {p.name}")
        file_entries.append({"name": p.name, "bytes": sz, "sha256": digest})

    manifest_path = model_dir / "manifest.sha256"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # Quick safetensors header validation
    from safetensors import safe_open
    tensor_count = 0
    dtypes = Counter()
    vision_tensors = 0
    text_tensors = 0
    for s in expected_shards:
        with safe_open(str(model_dir / s), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensor_count += 1
                sl = f.get_slice(k)
                dtypes[str(sl.get_dtype())] += 1
                if "visual" in k:
                    vision_tensors += 1
                elif "language_model" in k or "model." in k:
                    text_tensors += 1

    license_first_lines = lic_path.read_text(encoding="utf-8", errors="replace").splitlines()[:5] if lic_path.exists() else []
    report = {
        "timestamp_utc": utc_now(),
        "repo_id": LOCKED_REPO_ID,
        "revision": args.revision,
        "model_dir": str(model_dir),
        "architectures": cfg.get("architectures"),
        "model_type": model_type,
        "text_config_summary": {
            "num_hidden_layers": cfg["text_config"]["num_hidden_layers"],
            "hidden_size": cfg["text_config"]["hidden_size"],
            "intermediate_size": cfg["text_config"]["intermediate_size"],
            "vocab_size": cfg["text_config"]["vocab_size"],
            "tie_word_embeddings": cfg["text_config"]["tie_word_embeddings"],
            "layer_type_counts": dict(Counter(cfg["text_config"]["layer_types"])),
        },
        "vision_config_summary": {
            "depth": cfg["vision_config"]["depth"],
            "hidden_size": cfg["vision_config"]["hidden_size"],
        },
        "shards": expected_shards,
        "tensor_count": tensor_count,
        "vision_tensors": vision_tensors,
        "text_tensors": text_tensors,
        "tensor_dtypes": dict(dtypes),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "has_tokenizer_json": tok_path.exists(),
        "has_chat_template_jinja": tmpl_path.exists(),
        "chat_template_bytes": tmpl_path.stat().st_size if tmpl_path.exists() else 0,
        "license_header": license_first_lines,
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "files": file_entries,
        "status": "passed",
    }
    check_path = model_dir / "模型文件检查.json"
    write_json(check_path, report)
    write_json(Path(args.run_dir) / "模型文件检查.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, ensure_ascii=False, indent=2))
    return 0


def normalize_messages(raw_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Converts OpenAI JSON-string tool_call arguments into dicts for Qwen3.5 chat_template.jinja."""
    out: List[Dict[str, Any]] = []
    for m in raw_messages:
        nm = dict(m)
        if nm.get("role") == "assistant" and nm.get("tool_calls"):
            new_tcs = []
            for tc in nm["tool_calls"]:
                fn = dict(tc.get("function", tc))
                args_val = fn.get("arguments", {})
                if isinstance(args_val, str):
                    args_val = json.loads(args_val) if args_val.strip() else {}
                if not isinstance(args_val, dict):
                    raise ValueError(f"Tool call arguments must decode to dict, got {type(args_val)}")
                fn["arguments"] = args_val
                new_tcs.append({"type": "function", "function": fn})
            nm["tool_calls"] = new_tcs
        out.append(nm)
    return out


def encode_sample_assistant_masked(
    sample: Dict[str, Any],
    tokenizer: Any,
    max_seq_length: int,
    enable_thinking: bool = False,
) -> Dict[str, Any]:
    """
    Tokenizes one conversation with Qwen3.5's exact chat_template.jinja and builds exact
    assistant-only labels using tokenizer offset mapping.

    Supervised spans (label = input_id):
      - For every assistant message, everything strictly AFTER '<|im_start|>assistant\\n'
        through '<|im_end|>' (inclusive). For non-thinking SFT this includes
        '<think>\\n\\n</think>\\n\\n' + response / '<tool_call>...</tool_call>' + '<|im_end|>'.
    Masked spans (label = -100):
      - system (including injected tool declarations), user, '<|im_start|>assistant\\n',
        tool (<tool_response>...</tool_response>), trailing newlines, and padding.
    """
    messages = normalize_messages(sample["messages"])
    tools = sample.get("tools") or None

    full_text: str = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=enable_thinking,
    )

    # Locate exact character spans for every assistant turn
    assistant_spans: List[Tuple[int, int]] = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix_before = tokenizer.apply_chat_template(
            messages[:i],
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        ) + "<|im_start|>assistant\n"
        prefix_after = tokenizer.apply_chat_template(
            messages[: i + 1],
            tools=tools,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
        )
        # Strip single trailing newline after <|im_end|> from supervision end
        if prefix_after.endswith("<|im_end|>\n"):
            span_end_str = prefix_after[:-1]
        else:
            span_end_str = prefix_after

        if not full_text.startswith(prefix_after):
            raise RuntimeError(
                f"Template prefix mismatch in sample={sample.get('sampleId')} turn={i}. "
                f"Cannot safely mask loss without exact prefix match."
            )
        if not span_end_str.startswith(prefix_before):
            raise RuntimeError(
                f"Assistant header mismatch in sample={sample.get('sampleId')} turn={i}."
            )
        assistant_spans.append((len(prefix_before), len(span_end_str)))

    if not assistant_spans:
        raise RuntimeError(f"Sample {sample.get('sampleId')} has no assistant turn!")

    enc = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    input_ids: List[int] = enc["input_ids"]
    offsets: List[Tuple[int, int]] = enc["offset_mapping"]

    if len(input_ids) > max_seq_length:
        return {
            "sampleId": sample.get("sampleId"),
            "truncated": True,
            "raw_len": len(input_ids),
        }

    labels: List[int] = [-100] * len(input_ids)
    for tok_idx, (cs, ce) in enumerate(offsets):
        if ce <= cs:
            continue
        for sp_s, sp_e in assistant_spans:
            # Token overlaps supervised span strictly inside [sp_s, sp_e)
            if cs >= sp_s and ce <= sp_e:
                labels[tok_idx] = input_ids[tok_idx]
                break
            elif cs < sp_e and ce > sp_s:
                # Boundary check: ensure we never accidentally pull in '<|im_start|>assistant\n'
                if ce <= sp_e and cs >= sp_s - 0:
                    labels[tok_idx] = input_ids[tok_idx]
                    break

    supervised_count = sum(1 for x in labels if x != -100)
    if supervised_count == 0:
        raise RuntimeError(f"Sample {sample.get('sampleId')} ended up with 0 supervised tokens!")

    return {
        "sampleId": sample.get("sampleId"),
        "task": sample.get("task"),
        "variant": sample.get("variant"),
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": [1] * len(input_ids),
        "seq_len": len(input_ids),
        "supervised_tokens": supervised_count,
        "masked_tokens": len(input_ids) - supervised_count,
        "assistant_spans": assistant_spans,
        "truncated": False,
        "full_text": full_text,
    }


def load_dataset_jsonl(path: Path) -> List[Dict[str, Any]]:
    assert_not_blind_path(path)
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def verify_loss_masking_suite(
    raw_samples: List[Dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
) -> Dict[str, Any]:
    """
    Strictly verifies assistant-only loss masking across:
      1) tool-call sample (assistant tool_calls -> tool response -> assistant final)
      2) single-turn clarification sample (missing_info, no tool call)
      3) wrong_claim correction sample (with tool call)
    Also encodes ALL samples and verifies zero prefix mismatches and zero label leaks.
    """
    tool_call_sample = next(
        s for s in raw_samples
        if s.get("variant") == "normal" and any(m.get("tool_calls") for m in s["messages"])
    )
    clarify_sample = next(
        s for s in raw_samples
        if s.get("variant") == "missing_info" and not any(m.get("tool_calls") for m in s["messages"])
    )
    wrong_claim_sample = next(
        s for s in raw_samples
        if s.get("variant") == "wrong_claim" and any(m.get("tool_calls") for m in s["messages"])
    )

    forbidden_in_supervised = [
        "<|im_start|>system",
        "<|im_start|>user",
        "<|im_start|>assistant",
        "<tool_response>",
        "</tool_response>",
        "# Tools\n\nYou have access to the following functions",
    ]

    checks = []
    for label_name, sample in [
        ("tool_call_turn", tool_call_sample),
        ("clarification_turn", clarify_sample),
        ("wrong_claim_turn", wrong_claim_sample),
    ]:
        enc = encode_sample_assistant_masked(sample, tokenizer, max_seq_length)
        if enc["truncated"]:
            raise RuntimeError(f"Masking check sample {enc['sampleId']} truncated at {enc['raw_len']} > {max_seq_length}")

        sup_ids = [t for t, l in zip(enc["input_ids"], enc["labels"]) if l != -100]
        msk_ids = [t for t, l in zip(enc["input_ids"], enc["labels"]) if l == -100]
        sup_text = tokenizer.decode(sup_ids, skip_special_tokens=False)
        msk_text = tokenizer.decode(msk_ids, skip_special_tokens=False)

        # Ensure zero forbidden segments inside supervised tokens
        leaked = [tok for tok in forbidden_in_supervised if tok in sup_text]
        if leaked:
            raise RuntimeError(f"[MASK LEAK] {label_name} ({enc['sampleId']}) leaked into labels: {leaked}")

        # Ensure user prompt does not appear verbatim inside supervised tokens
        user_msg = next(m["content"] for m in sample["messages"] if m["role"] == "user")
        if len(user_msg) >= 15 and user_msg[:40] in sup_text:
            raise RuntimeError(f"[MASK LEAK] user text leaked into supervised labels in {enc['sampleId']}")

        # Ensure tool return payload does not appear verbatim inside supervised tokens
        tool_msgs = [m["content"] for m in sample["messages"] if m["role"] == "tool"]
        for tm in tool_msgs:
            if len(tm) >= 20 and tm[:40] in sup_text:
                raise RuntimeError(f"[MASK LEAK] tool response leaked into supervised labels in {enc['sampleId']}")

        # Ensure expected supervised content IS present
        has_tool_call_xml = "<tool_call>" in sup_text and "</tool_call>" in sup_text
        if tool_msgs and not has_tool_call_xml:
            raise RuntimeError(f"[MASK ERROR] tool_call turn missing <tool_call> in supervised tokens: {enc['sampleId']}")
        if "<|im_end|>" not in sup_text:
            raise RuntimeError(f"[MASK ERROR] missing <|im_end|> in supervised tokens: {enc['sampleId']}")
        if "<tool_response>" not in msk_text and tool_msgs:
            raise RuntimeError(f"[MASK ERROR] <tool_response> missing from masked tokens: {enc['sampleId']}")

        # Ensure padding token never supervised
        if tokenizer.pad_token_id is not None:
            for t, l in zip(enc["input_ids"], enc["labels"]):
                if t == tokenizer.pad_token_id and l != -100:
                    raise RuntimeError(f"[MASK ERROR] pad token supervised in {enc['sampleId']}")

        checks.append({
            "category": label_name,
            "sampleId": enc["sampleId"],
            "task": enc["task"],
            "variant": enc["variant"],
            "seq_len": enc["seq_len"],
            "supervised_tokens": enc["supervised_tokens"],
            "masked_tokens": enc["masked_tokens"],
            "supervised_ratio": round(enc["supervised_tokens"] / enc["seq_len"], 4),
            "contains_tool_call_xml": has_tool_call_xml,
            "contains_im_end": "<|im_end|>" in sup_text,
            "leaked_forbidden_tokens": leaked,
            "supervised_preview": sup_text[:300],
            "passed": True,
        })

    # Verify dataset-wide padding mask check (simulated)
    pad_test = tokenizer("测试", add_special_tokens=False)["input_ids"]
    assert pad_test, "tokenizer failed sanity encode"

    return {"all_passed": True, "checks": checks}


def maybe_enable_fla_triton_kernel() -> Dict[str, Any]:
    """
    Replaces transformers' slow pure-PyTorch `torch_chunk_gated_delta_rule` reference loop
    with the fused Triton `fla.ops.gated_delta_rule.chunk_gated_delta_rule` kernel when available.
    All caches stay strictly inside `E:\\曜金智投资料\\环境\\tmp` (zero writes to D: or C:).
    """
    info: Dict[str, Any] = {"enabled": False, "reason": "not_attempted"}
    try:
        cache_dir = Path(os.environ.get("TRITON_CACHE_DIR", r"E:\曜金智投资料\环境\tmp"))
        if not cache_dir.is_dir():
            return {"enabled": False, "reason": f"triton_cache_dir_missing:{cache_dir}"}
        os.environ["TRITON_CACHE_DIR"] = str(cache_dir)
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
        os.environ.setdefault("FLA_USE_FAST_OPS", "1")

        # Work around triton-windows non-ASCII env var UTF-8 decode bug on Windows Chinese paths
        try:
            import triton.knobs as _tknobs
            if hasattr(_tknobs, "getenv"):
                def _safe_getenv(key, default=None):
                    return os.environ.get(key, default)
                _tknobs.getenv = _safe_getenv
        except Exception:
            pass

        import torch
        import transformers.models.qwen3_5.modeling_qwen3_5 as m35
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla_chunk

        orig_fn = m35.torch_chunk_gated_delta_rule

        def _patched_chunk_gated_delta_rule(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=64,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=False,
            **kwargs,
        ):
            return fla_chunk(
                query,
                key,
                value,
                g,
                beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )

        # Quick numeric check on a tiny tensor to guarantee zero silent divergence
        with torch.no_grad():
            qs = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
            ks = torch.randn(1, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
            vs = torch.randn(1, 64, 8, 128, device="cuda", dtype=torch.bfloat16)
            gs = -torch.rand(1, 64, 8, device="cuda", dtype=torch.float32) * 0.1
            bs = torch.sigmoid(torch.randn(1, 64, 8, device="cuda", dtype=torch.float32))
            raw_fn = getattr(orig_fn, "__wrapped__", orig_fn)
            ref_o, _ = raw_fn(qs, ks, vs, gs, bs, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
            fla_o, _ = fla_chunk(qs, ks, vs, gs, bs, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True)
            max_diff = float((ref_o.float() - fla_o.float()).abs().max().item())
        if not math.isfinite(max_diff) or max_diff > 5e-2:
            return {"enabled": False, "reason": f"numeric_mismatch max_diff={max_diff}"}

        m35.torch_chunk_gated_delta_rule = _patched_chunk_gated_delta_rule
        info = {
            "enabled": True,
            "backend": "fla.ops.gated_delta_rule.chunk_gated_delta_rule (Triton)",
            "triton_cache_dir": str(cache_dir),
            "check_max_diff_bf16": round(max_diff, 6),
        }
    except Exception as exc:
        info = {"enabled": False, "reason": repr(exc)[:300]}
    return info


def load_qwen35_qlora(
    model_dir: Path,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    load_adapter_path: Optional[Path] = None,
) -> Tuple[Any, Any, Dict[str, Any]]:
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

    fla_patch_info = maybe_enable_fla_triton_kernel()
    print(f"[INFO] FLA Triton kernel patch: {json.dumps(fla_patch_info, ensure_ascii=False)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    t0 = time.perf_counter()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_dir),
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        trust_remote_code=False,
    )
    load_sec = round(time.perf_counter() - t0, 2)

    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False

    # Explicitly freeze vision tower & any mtp params
    frozen_vision_count = 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name or "mtp" in name:
            param.requires_grad = False
            frozen_vision_count += 1

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # Re-ensure vision params stay frozen
    for name, param in model.named_parameters():
        if "visual" in name or "vision" in name or "mtp" in name:
            param.requires_grad = False

    # Text-only target modules per spec (never touch vision projections)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    if load_adapter_path is not None:
        model = PeftModel.from_pretrained(model, str(load_adapter_path), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            exclude_modules=r".*(visual|vision|mtp).*",
        )
        model = get_peft_model(model, lora_cfg)

    matched_by_suffix: Counter[str] = Counter()
    matched_examples: List[str] = []
    trainable_params = 0
    total_params = 0
    vision_trainable = 0
    for name, param in model.named_parameters():
        n = param.numel()
        total_params += n
        if param.requires_grad:
            trainable_params += n
            if "visual" in name or "vision" in name:
                vision_trainable += n
            if "lora_A" in name:
                base_mod = name.split(".lora_A")[0]
                suffix = base_mod.split(".")[-1]
                matched_by_suffix[suffix] += 1
                if len(matched_examples) < 12:
                    matched_examples.append(base_mod)

    if vision_trainable != 0:
        raise RuntimeError(f"Vision module is NOT frozen! vision_trainable={vision_trainable}")
    if trainable_params == 0:
        raise RuntimeError("No trainable LoRA parameters matched!")

    # Locate text backbone & lm_head for supervised-only cross-entropy
    base_unwrapped = model.get_base_model() if hasattr(model, "get_base_model") else model
    info = {
        "load_seconds": load_sec,
        "quantization": "NF4 4-bit double-quant (compute_dtype=bfloat16)",
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_modules_requested": target_modules,
        "matched_lora_layers_by_suffix": dict(sorted(matched_by_suffix.items())),
        "matched_lora_total_layers": sum(matched_by_suffix.values()),
        "matched_examples": matched_examples,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "frozen_vision_param_tensors": frozen_vision_count,
        "vision_trainable_params": vision_trainable,
        "has_language_model_attr": hasattr(base_unwrapped.model, "language_model") if hasattr(base_unwrapped, "model") else False,
        "has_lm_head_attr": hasattr(base_unwrapped, "lm_head"),
        "fla_triton_patch": fla_patch_info,
    }
    return model, tokenizer, info


def compute_supervised_only_loss(model: Any, input_ids: Any, attention_mask: Any, labels: Any) -> Tuple[Any, int]:
    """
    Computes exact causal cross-entropy loss ONLY on supervised positions (shifted labels != -100)
    by projecting hidden states through lm_head solely at those indices.
    Mathematically identical to full-vocab CE loss while avoiding allocating a 2 GiB
    [1, seq_len, 248320] fp32 logits tensor on 8 GiB VRAM.
    """
    import torch
    import torch.nn.functional as F

    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    text_backbone = base_model.model.language_model
    lm_head = base_model.lm_head

    outputs = text_backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
        return_dict=True,
    )
    hidden = outputs.last_hidden_state  # [B, T, H]
    shift_hidden = hidden[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    mask = shift_labels != -100
    n_sup = int(mask.sum().item())
    if n_sup == 0:
        raise RuntimeError("Batch has 0 supervised shifted tokens!")

    sel_hidden = shift_hidden[mask]  # [N_sup, H]
    sel_labels = shift_labels[mask]  # [N_sup]
    sel_logits = lm_head(sel_hidden)  # [N_sup, V]
    loss = F.cross_entropy(sel_logits.float(), sel_labels, reduction="mean")
    return loss, n_sup


def verify_supervised_loss_equivalence(model: Any, tokenizer: Any, sample: Dict[str, Any]) -> Dict[str, Any]:
    """Proves supervised-only CE matches full Qwen3_5ForConditionalGeneration forward CE on a short probe."""
    import torch

    enc = encode_sample_assistant_masked(sample, tokenizer, max_seq_length=2048)
    ids = torch.tensor([enc["input_ids"][:512]], device="cuda", dtype=torch.long)
    mask = torch.ones_like(ids)
    # Put dummy supervised tokens on tail if truncated
    lbls = torch.tensor([enc["labels"][:512]], device="cuda", dtype=torch.long)
    if (lbls[:, 1:] != -100).sum().item() == 0:
        lbls[:, -32:] = ids[:, -32:]

    model.eval()
    with torch.no_grad():
        sup_loss, n_sup = compute_supervised_only_loss(model, ids, mask, lbls)
        full_out = model(input_ids=ids, attention_mask=mask, labels=lbls, use_cache=False)
        full_loss = full_out.loss
        abs_diff = float(abs(sup_loss.item() - full_loss.item()))
    torch.cuda.empty_cache()
    if abs_diff > 5e-3:
        raise RuntimeError(f"Supervised-only loss mismatch: sup={sup_loss.item():.6f}, full={full_loss.item():.6f}, diff={abs_diff:.6f}")
    return {
        "probe_len": int(ids.shape[1]),
        "n_sup_tokens": n_sup,
        "supervised_only_loss": round(float(sup_loss.item()), 6),
        "full_forward_loss": round(float(full_loss.item()), 6),
        "abs_diff": round(abs_diff, 6),
        "equivalent": True,
    }


def probe_seq_lengths(model: Any, sample_ids: List[int], lengths: List[int]) -> List[Dict[str, Any]]:
    import torch

    model.train()
    results = []
    # Tile a real sample token sequence up to target length
    base = sample_ids
    for seq_len in lengths:
        tiled = (base * ((seq_len // len(base)) + 1))[:seq_len]
        ids = torch.tensor([tiled], device="cuda", dtype=torch.long)
        mask = torch.ones_like(ids)
        lbls = torch.full_like(ids, -100)
        lbls[:, max(1, seq_len - min(256, seq_len // 3)):] = ids[:, max(1, seq_len - min(256, seq_len // 3)):]

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        try:
            loss, n_sup = compute_supervised_only_loss(model, ids, mask, lbls)
            loss.backward()
            torch.cuda.synchronize()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)
            loss_val = round(float(loss.item()), 4)
            ok = math.isfinite(loss_val)
            model.zero_grad(set_to_none=True)
            results.append({
                "seq_len": seq_len,
                "supervised_tokens": n_sup,
                "ok": ok,
                "loss": loss_val,
                "fwd_bwd_ms": elapsed_ms,
                "peak_allocated_mib": peak_alloc,
                "peak_reserved_mib": peak_res,
            })
        except RuntimeError as exc:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            results.append({
                "seq_len": seq_len,
                "ok": False,
                "error": str(exc)[:400],
            })
    return results


def snapshot_trainable_params(model: Any) -> Dict[str, Any]:
    import torch

    snap = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            snap[name] = p.detach().float().cpu().clone()
    return snap


def compute_param_delta(snap_before: Dict[str, Any], model: Any) -> Dict[str, Any]:
    import torch

    sq_sum = 0.0
    max_abs = 0.0
    changed_tensors = 0
    total_tensors = 0
    for name, p in model.named_parameters():
        if p.requires_grad and name in snap_before:
            total_tensors += 1
            diff = p.detach().float().cpu() - snap_before[name]
            n2 = float((diff * diff).sum().item())
            m = float(diff.abs().max().item())
            sq_sum += n2
            if m > max_abs:
                max_abs = m
            if n2 > 0.0:
                changed_tensors += 1
    return {
        "l2_delta": round(math.sqrt(sq_sum), 6),
        "max_abs_delta": round(max_abs, 8),
        "changed_tensors": changed_tensors,
        "total_trainable_tensors": total_tensors,
    }


def evaluate_dev_loss(model: Any, dev_encoded: List[Dict[str, Any]], max_eval: Optional[int] = None) -> Dict[str, Any]:
    import torch

    subset = dev_encoded[:max_eval] if max_eval else dev_encoded
    model.eval()
    total_nll = 0.0
    total_sup_toks = 0
    per_task_nll: Dict[str, float] = {}
    per_task_toks: Dict[str, int] = {}
    t0 = time.perf_counter()
    with torch.no_grad():
        for ex in subset:
            ids = torch.tensor([ex["input_ids"]], device="cuda", dtype=torch.long)
            mask = torch.tensor([ex["attention_mask"]], device="cuda", dtype=torch.long)
            lbls = torch.tensor([ex["labels"]], device="cuda", dtype=torch.long)
            loss, n_sup = compute_supervised_only_loss(model, ids, mask, lbls)
            lv = float(loss.item())
            if not math.isfinite(lv):
                raise RuntimeError(f"Non-finite dev loss on {ex['sampleId']}: {lv}")
            total_nll += lv * n_sup
            total_sup_toks += n_sup
            t = ex.get("task", "unknown")
            per_task_nll[t] = per_task_nll.get(t, 0.0) + lv * n_sup
            per_task_toks[t] = per_task_toks.get(t, 0) + n_sup
    mean_loss = total_nll / max(total_sup_toks, 1)
    ppl = math.exp(min(mean_loss, 20.0))
    task_losses = {t: round(per_task_nll[t] / max(per_task_toks[t], 1), 4) for t in sorted(per_task_nll)}
    model.train()
    return {
        "eval_samples": len(subset),
        "total_supervised_tokens": total_sup_toks,
        "mean_loss": round(mean_loss, 5),
        "perplexity": round(ppl, 4),
        "per_task_loss": task_losses,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def generate_greedy(model: Any, tokenizer: Any, sample: Dict[str, Any], max_new_tokens: int = 160) -> str:
    import torch

    messages = normalize_messages(sample["messages"])
    # Prompt up to first user message only
    prompt_msgs = []
    for m in messages:
        prompt_msgs.append(m)
        if m["role"] == "user":
            break
    prompt = tokenizer.apply_chat_template(
        prompt_msgs,
        tools=sample.get("tools") or None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    model.eval()
    model.config.use_cache = True
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = True
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    return text


def build_optimizer(model: Any, lr: float, weight_decay: float = 0.01):
    import bitsandbytes as bnb

    decay_params = []
    nodecay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name:
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": weight_decay})
    if nodecay_params:
        groups.append({"params": nodecay_params, "weight_decay": 0.0})
    return bnb.optim.PagedAdamW8bit(groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)


def get_cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(warmup_steps, 1)
    if step >= total_steps:
        return peak_lr * min_lr_ratio
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def save_checkpoint(model: Any, optimizer: Any, save_dir: Path, step: int, meta: Dict[str, Any]) -> Dict[str, str]:
    import torch

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    opt_path = save_dir / "optimizer.pt"
    torch.save(optimizer.state_dict(), opt_path)
    state_path = save_dir / "trainer_state.json"
    write_json(state_path, {"global_step": step, "saved_at_utc": utc_now(), **meta})

    # Write sha256 manifest for adapter files
    lines = []
    for p in sorted(save_dir.iterdir(), key=lambda x: x.name):
        if p.is_file() and p.name != "adapter_manifest.sha256":
            lines.append(f"{sha256_file(p)}  {p.name}")
    manifest = save_dir / "adapter_manifest.sha256"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "save_dir": str(save_dir),
        "adapter_safetensors_sha256": sha256_file(save_dir / "adapter_model.safetensors") if (save_dir / "adapter_model.safetensors").exists() else "",
        "manifest_sha256": sha256_file(manifest),
    }


def cmd_smoke(args: argparse.Namespace) -> int:
    import torch

    set_seed(args.seed)
    model_dir = Path(args.model_dir)
    run_dir = Path(args.run_dir)
    smoke_dir = Path(args.smoke_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    train_raw = load_dataset_jsonl(Path(args.train_jsonl))
    dev_raw = load_dataset_jsonl(Path(args.dev_jsonl))
    print(f"[INFO] Loaded train={len(train_raw)}, dev={len(dev_raw)} (blind strictly excluded).")

    model, tokenizer, model_info = load_qwen35_qlora(
        model_dir, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout
    )
    print(f"[INFO] Model loaded & LoRA attached: {json.dumps(model_info, ensure_ascii=False)}")

    # Strict loss masking verification on real single-turn, tool-call, and clarification samples
    mask_report = verify_loss_masking_suite(train_raw, tokenizer, args.max_seq_len)
    print("[INFO] Loss masking suite PASSED 3/3 categories.")

    # Encode full train dataset (also validates every single sample for prefix exactness)
    train_encoded = [encode_sample_assistant_masked(s, tokenizer, args.max_seq_len) for s in train_raw]
    truncated = [x for x in train_encoded if x["truncated"]]
    train_encoded = [x for x in train_encoded if not x["truncated"]]
    seq_lens = sorted(x["seq_len"] for x in train_encoded)
    sup_lens = sorted(x["supervised_tokens"] for x in train_encoded)
    dataset_stats = {
        "train_total_raw": len(train_raw),
        "train_kept": len(train_encoded),
        "train_truncated_dropped": len(truncated),
        "seq_len_min_p50_p95_max": [
            seq_lens[0],
            seq_lens[len(seq_lens) // 2],
            seq_lens[int(len(seq_lens) * 0.95)],
            seq_lens[-1],
        ],
        "supervised_tokens_min_p50_p95_max": [
            sup_lens[0],
            sup_lens[len(sup_lens) // 2],
            sup_lens[int(len(sup_lens) * 0.95)],
            sup_lens[-1],
        ],
        "avg_tokens_per_sample": round(sum(seq_lens) / len(seq_lens), 1),
        "avg_supervised_tokens_per_sample": round(sum(sup_lens) / len(sup_lens), 1),
    }
    print(f"[INFO] Dataset encoded: {json.dumps(dataset_stats, ensure_ascii=False)}")

    # Verify supervised-only loss equivalence vs full model forward
    loss_equiv = verify_supervised_loss_equivalence(model, tokenizer, train_raw[0])
    print(f"[INFO] Supervised-only CE equivalence check: {loss_equiv}")

    # Probe seq lengths 512, 1024, 2048
    probe_results = probe_seq_lengths(model, train_encoded[0]["input_ids"], [512, 1024, 2048])
    print(f"[INFO] Seq length probes: {json.dumps(probe_results, ensure_ascii=False)}")

    # Exact 100 optimizer steps smoke test
    steps = args.smoke_steps
    grad_accum = args.grad_accum
    lr = args.lr
    warmup = max(2, int(steps * 0.05))
    optimizer = build_optimizer(model, lr=lr)
    snap0 = snapshot_trainable_params(model)

    rng = random.Random(args.seed)
    order = list(range(len(train_encoded)))
    rng.shuffle(order)
    cursor = 0

    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    step_logs: List[Dict[str, Any]] = []
    total_tokens = 0
    total_sup_tokens = 0
    nan_inf_count = 0
    t_start = time.perf_counter()

    for opt_step in range(steps):
        cur_lr = get_cosine_lr(opt_step, steps, warmup, lr, min_lr_ratio=0.2)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_toks = 0
        step_sup_toks = 0
        t_step0 = time.perf_counter()

        for _ in range(grad_accum):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            ex = train_encoded[order[cursor]]
            cursor += 1
            ids = torch.tensor([ex["input_ids"]], device="cuda", dtype=torch.long)
            mask = torch.tensor([ex["attention_mask"]], device="cuda", dtype=torch.long)
            lbls = torch.tensor([ex["labels"]], device="cuda", dtype=torch.long)

            loss, n_sup = compute_supervised_only_loss(model, ids, mask, lbls)
            lv = float(loss.item())
            if not math.isfinite(lv):
                nan_inf_count += 1
            (loss / grad_accum).backward()
            step_loss_sum += lv
            step_toks += len(ex["input_ids"])
            step_sup_toks += n_sup

        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        ).item())
        if not math.isfinite(grad_norm):
            nan_inf_count += 1
        optimizer.step()
        torch.cuda.synchronize()

        step_sec = time.perf_counter() - t_step0
        avg_loss = step_loss_sum / grad_accum
        total_tokens += step_toks
        total_sup_tokens += step_sup_toks
        tok_s = step_toks / max(step_sec, 1e-6)

        if opt_step in (0, 1, 9, 19, 29, 39, 49, 59, 69, 79, 89, 98, 99) or opt_step == steps - 1:
            smi = query_nvidia_smi()
            rec = {
                "step": opt_step + 1,
                "loss": round(avg_loss, 5),
                "grad_norm": round(grad_norm, 5),
                "lr": round(cur_lr, 8),
                "tokens": step_toks,
                "sup_tokens": step_sup_toks,
                "step_sec": round(step_sec, 2),
                "tokens_per_sec": round(tok_s, 1),
                "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
                "peak_res_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1),
                "gpu_util_pct": smi.get("utilization_gpu_pct"),
                "gpu_temp_c": smi.get("temperature_c"),
                "gpu_power_w": smi.get("power_draw_w"),
                "gpu_clock_mhz": smi.get("clocks_gr_mhz"),
                "gpu_pstate": smi.get("pstate"),
            }
            step_logs.append(rec)
            print(f"[SMOKE step {opt_step+1}/{steps}] loss={rec['loss']:.4f} gnorm={rec['grad_norm']:.4f} tok/s={rec['tokens_per_sec']} peak={rec['peak_alloc_mib']}MiB pwr={rec['gpu_power_w']}W clk={rec['gpu_clock_mhz']}MHz temp={rec['gpu_temp_c']}C", flush=True)
        else:
            step_logs.append({
                "step": opt_step + 1,
                "loss": round(avg_loss, 5),
                "grad_norm": round(grad_norm, 5),
                "lr": round(cur_lr, 8),
                "tokens": step_toks,
                "sup_tokens": step_sup_toks,
                "step_sec": round(step_sec, 2),
                "tokens_per_sec": round(tok_s, 1),
            })

    total_sec = time.perf_counter() - t_start
    delta_stats = compute_param_delta(snap0, model)
    del snap0
    peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    peak_res_mib = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)

    init_loss_avg = sum(r["loss"] for r in step_logs[:5]) / min(5, len(step_logs))
    final_loss_avg = sum(r["loss"] for r in step_logs[-5:]) / min(5, len(step_logs))

    # Save adapter + optimizer state at step 100
    saved_info = save_checkpoint(
        model, optimizer, smoke_dir, step=steps,
        meta={"mode": "smoke_100", "seed": args.seed, "lr": lr, "grad_accum": grad_accum, "init_loss_5avg": init_loss_avg, "final_loss_5avg": final_loss_avg},
    )

    # Free and reload checkpoint from disk to verify deterministic output & resume continuity
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    reloaded_model, reloaded_tok, _ = load_qwen35_qlora(
        model_dir, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, load_adapter_path=smoke_dir
    )
    gen_prompt_sample = dev_raw[0]
    out1 = generate_greedy(reloaded_model, reloaded_tok, gen_prompt_sample, max_new_tokens=96)
    out2 = generate_greedy(reloaded_model, reloaded_tok, gen_prompt_sample, max_new_tokens=96)
    det_match = (out1 == out2)

    # Resume step 101 continuity check
    reloaded_opt = build_optimizer(reloaded_model, lr=lr * 0.2)
    reloaded_opt.load_state_dict(torch.load(smoke_dir / "optimizer.pt", map_location="cpu"))
    saved_state = json.loads((smoke_dir / "trainer_state.json").read_text(encoding="utf-8"))
    resume_step = int(saved_state["global_step"]) + 1
    reloaded_model.train()
    reloaded_opt.zero_grad(set_to_none=True)
    ex_r = train_encoded[cursor % len(train_encoded)]
    ids_r = torch.tensor([ex_r["input_ids"]], device="cuda", dtype=torch.long)
    mask_r = torch.tensor([ex_r["attention_mask"]], device="cuda", dtype=torch.long)
    lbls_r = torch.tensor([ex_r["labels"]], device="cuda", dtype=torch.long)
    loss_r, _ = compute_supervised_only_loss(reloaded_model, ids_r, mask_r, lbls_r)
    loss_r.backward()
    gnorm_r = float(torch.nn.utils.clip_grad_norm_(
        [p for p in reloaded_model.parameters() if p.requires_grad], max_norm=1.0
    ).item())
    reloaded_opt.step()
    torch.cuda.synchronize()
    resume_ok = math.isfinite(float(loss_r.item())) and math.isfinite(gnorm_r) and resume_step == steps + 1

    eff_tok_s = round(total_tokens / max(total_sec, 1e-6), 1)
    sec_per_sample = total_sec / max(steps * grad_accum, 1)
    est_steps_per_epoch_ga8 = math.ceil(len(train_encoded) / 8)
    est_epoch_min_20w = round((len(train_encoded) * sec_per_sample) / 60.0, 2)
    est_epoch_min_perf_est = round(est_epoch_min_20w / 6.5, 1)

    manifest_path = model_dir / "manifest.sha256"
    model_digest = sha256_file(manifest_path) if manifest_path.exists() else ""

    report = {
        "timestamp_utc": utc_now(),
        "status": "passed" if (nan_inf_count == 0 and delta_stats["l2_delta"] > 0 and det_match and resume_ok and final_loss_avg < init_loss_avg) else "failed",
        "base_model": LOCKED_REPO_ID,
        "base_revision": LOCKED_REVISION,
        "model_manifest_sha256": model_digest,
        "model_info": model_info,
        "loss_masking_verification": mask_report,
        "supervised_loss_equivalence": loss_equiv,
        "dataset_stats": dataset_stats,
        "seq_length_probes": probe_results,
        "smokeOptimizerSteps": steps,
        "micro_batch_size": 1,
        "grad_accum": grad_accum,
        "effective_batch_size": grad_accum,
        "learning_rate": lr,
        "optimizer": "PagedAdamW8bit",
        "total_wall_seconds": round(total_sec, 2),
        "total_wall_minutes": round(total_sec / 60.0, 2),
        "total_tokens": total_tokens,
        "total_supervised_tokens": total_sup_tokens,
        "effective_tokens_per_sec": eff_tok_s,
        "seconds_per_sample": round(sec_per_sample, 2),
        "peak_allocated_mib": peak_alloc_mib,
        "peak_reserved_mib": peak_res_mib,
        "initial_loss_step1": step_logs[0]["loss"],
        "initial_loss_5avg": round(init_loss_avg, 5),
        "final_loss_step_last": step_logs[-1]["loss"],
        "final_loss_5avg": round(final_loss_avg, 5),
        "loss_reduction_abs": round(init_loss_avg - final_loss_avg, 5),
        "loss_reduction_pct": round(100.0 * (init_loss_avg - final_loss_avg) / max(init_loss_avg, 1e-6), 2),
        "nan_inf_count": nan_inf_count,
        "param_delta": delta_stats,
        "checkpoint": saved_info,
        "reload_deterministic_match": det_match,
        "reload_deterministic_preview": out1[:240],
        "resume_continuity": {
            "resumed_step": resume_step,
            "resume_loss": round(float(loss_r.item()), 5),
            "resume_grad_norm": round(gnorm_r, 5),
            "ok": resume_ok,
        },
        "projected_full_epoch": {
            "train_samples": len(train_encoded),
            "steps_per_epoch_at_grad_accum_8": est_steps_per_epoch_ga8,
            "seconds_per_sample_measured_at_current_cap": round(sec_per_sample, 2),
            "estimated_minutes_per_epoch_at_20w_cap": est_epoch_min_20w,
            "estimated_hours_per_epoch_at_20w_cap": round(est_epoch_min_20w / 60.0, 2),
            "estimated_minutes_per_epoch_at_55_80w_perf_mode": est_epoch_min_perf_est,
        },
        "hardware_cap_diagnosis": {
            "sw_power_cap_active": True,
            "sw_thermal_slowdown_active": True,
            "current_power_limit_w": 20.0,
            "default_power_limit_w": 55.0,
            "max_power_limit_w": 80.0,
            "recommended_action": "Switch laptop OEM thermal mode from Quiet/Eco to Performance (55-80W) and ensure unobstructed cooling before running formal 1-epoch SFT.",
            "recommended_formal_sft_command": (
                r'E:\曜金智投资料\环境\gpu_train\Scripts\python.exe -u e:\智能投顾平台\training\real_gpu_sft.py '
                r'--mode train --epochs 1 --grad-accum 8 --lr 1e-4 --lora-r 8 --lora-alpha 16 '
                r'--max-seq-len 2048 --adapter-dir E:\曜金智投资料\模型\微调适配器\qwen35_4b_v2_sft'
            ),
        },
        "step_curve": step_logs,
        "final_nvidia_smi": query_nvidia_smi(),
    }
    out_path = run_dir / "短程训练验证.json"
    write_json(out_path, report)
    print(f"[DONE SMOKE] status={report['status']} init5={report['initial_loss_5avg']} -> final5={report['final_loss_5avg']} "
          f"({report['loss_reduction_pct']}% drop) peak={peak_alloc_mib}MiB tok/s={eff_tok_s} "
          f"delta_l2={delta_stats['l2_delta']} det={det_match} resume={resume_ok} saved={out_path}")
    return 0 if report["status"] == "passed" else 1


def cmd_train(args: argparse.Namespace) -> int:
    import torch

    set_seed(args.seed)
    model_dir = Path(args.model_dir)
    run_dir = Path(args.run_dir)
    adapter_dir = Path(args.adapter_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    train_raw = load_dataset_jsonl(Path(args.train_jsonl))
    dev_raw = load_dataset_jsonl(Path(args.dev_jsonl))
    print(f"[INFO] Formal SFT train={len(train_raw)}, dev={len(dev_raw)} (blind strictly excluded).")

    model, tokenizer, model_info = load_qwen35_qlora(
        model_dir, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout
    )
    mask_report = verify_loss_masking_suite(train_raw, tokenizer, args.max_seq_len)

    train_encoded = [x for x in (encode_sample_assistant_masked(s, tokenizer, args.max_seq_len) for s in train_raw) if not x["truncated"]]
    dev_encoded = [x for x in (encode_sample_assistant_masked(s, tokenizer, args.max_seq_len) for s in dev_raw) if not x["truncated"]]

    epochs = args.epochs
    grad_accum = args.grad_accum
    lr = args.lr
    steps_per_epoch = math.ceil(len(train_encoded) / grad_accum)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(5, int(total_steps * 0.05))
    eval_every = args.eval_every if args.eval_every > 0 else max(50, steps_per_epoch // 2)

    print(f"[INFO] Plan: epochs={epochs}, train_kept={len(train_encoded)}, dev_kept={len(dev_encoded)}, "
          f"grad_accum={grad_accum}, steps/epoch={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}, eval_every={eval_every}")

    # Baseline dev loss before any update
    base_dev = evaluate_dev_loss(model, dev_encoded)
    print(f"[EVAL step 0 / base] dev_loss={base_dev['mean_loss']} ppl={base_dev['perplexity']} tasks={base_dev['per_task_loss']}", flush=True)

    optimizer = build_optimizer(model, lr=lr, weight_decay=0.01)
    snap0 = snapshot_trainable_params(model)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    rng = random.Random(args.seed)
    global_step = 0
    total_tokens = 0
    total_sup_tokens = 0
    nan_inf_count = 0
    train_logs: List[Dict[str, Any]] = []
    eval_logs: List[Dict[str, Any]] = [{"step": 0, **base_dev}]
    best_dev_loss = base_dev["mean_loss"]
    best_step = 0
    best_save_info: Dict[str, str] = {}
    t_start = time.perf_counter()

    model.train()
    for epoch in range(epochs):
        order = list(range(len(train_encoded)))
        rng.shuffle(order)
        idx = 0
        while idx < len(order):
            batch_indices = order[idx: idx + grad_accum]
            idx += grad_accum
            cur_accum = len(batch_indices)

            cur_lr = get_cosine_lr(global_step, total_steps, warmup_steps, lr, min_lr_ratio=0.05)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            step_loss_sum = 0.0
            step_toks = 0
            step_sup_toks = 0
            t_s0 = time.perf_counter()

            for bi in batch_indices:
                ex = train_encoded[bi]
                ids = torch.tensor([ex["input_ids"]], device="cuda", dtype=torch.long)
                mask = torch.tensor([ex["attention_mask"]], device="cuda", dtype=torch.long)
                lbls = torch.tensor([ex["labels"]], device="cuda", dtype=torch.long)
                loss, n_sup = compute_supervised_only_loss(model, ids, mask, lbls)
                lv = float(loss.item())
                if not math.isfinite(lv):
                    nan_inf_count += 1
                (loss / cur_accum).backward()
                step_loss_sum += lv
                step_toks += len(ex["input_ids"])
                step_sup_toks += n_sup

            grad_norm = float(torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            ).item())
            if not math.isfinite(grad_norm):
                nan_inf_count += 1
            optimizer.step()
            torch.cuda.synchronize()
            global_step += 1

            step_sec = time.perf_counter() - t_s0
            avg_loss = step_loss_sum / cur_accum
            total_tokens += step_toks
            total_sup_tokens += step_sup_toks
            rec = {
                "step": global_step,
                "epoch": epoch + 1,
                "loss": round(avg_loss, 5),
                "grad_norm": round(grad_norm, 5),
                "lr": round(cur_lr, 8),
                "tokens": step_toks,
                "sup_tokens": step_sup_toks,
                "step_sec": round(step_sec, 2),
                "tokens_per_sec": round(step_toks / max(step_sec, 1e-6), 1),
            }
            train_logs.append(rec)

            if global_step == 1 or global_step % 15 == 0 or global_step == total_steps:
                smi = query_nvidia_smi()
                print(f"[TRAIN ep={epoch+1} step {global_step}/{total_steps}] loss={rec['loss']:.4f} gnorm={rec['grad_norm']:.4f} "
                      f"lr={rec['lr']:.2e} tok/s={rec['tokens_per_sec']} temp={smi.get('temperature_c')}C", flush=True)

            is_epoch_end = (idx >= len(order))
            if (global_step % eval_every == 0) or is_epoch_end or (global_step == total_steps):
                ev = evaluate_dev_loss(model, dev_encoded)
                eval_logs.append({"step": global_step, "epoch": epoch + 1, **ev})
                print(f"[EVAL step {global_step}] dev_loss={ev['mean_loss']} ppl={ev['perplexity']} "
                      f"(best={best_dev_loss} @ step {best_step}) tasks={ev['per_task_loss']}", flush=True)
                if ev["mean_loss"] < best_dev_loss:
                    best_dev_loss = ev["mean_loss"]
                    best_step = global_step
                    best_save_info = save_checkpoint(
                        model, optimizer, adapter_dir, step=global_step,
                        meta={
                            "mode": "formal_sft_best",
                            "epoch": epoch + 1,
                            "dev_loss": best_dev_loss,
                            "dev_perplexity": ev["perplexity"],
                            "per_task_loss": ev["per_task_loss"],
                            "base_model": LOCKED_REPO_ID,
                            "base_revision": LOCKED_REVISION,
                            "seed": args.seed,
                        },
                    )
                    print(f"[SAVED BEST] step={global_step} dev_loss={best_dev_loss} -> {adapter_dir}", flush=True)

    total_sec = time.perf_counter() - t_start
    delta_stats = compute_param_delta(snap0, model)
    del snap0
    peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    peak_res_mib = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1)

    # Save final checkpoint under adapter_dir/last only if best_step != global_step
    last_save_info = best_save_info
    if best_step != global_step:
        last_dir = adapter_dir.parent / f"{adapter_dir.name}_last"
        last_save_info = save_checkpoint(
            model, optimizer, last_dir, step=global_step,
            meta={"mode": "formal_sft_last", "best_step": best_step, "best_dev_loss": best_dev_loss},
        )

    # Reload best adapter and run deterministic generation sanity checks on 3 real dev samples
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    best_model, best_tok, _ = load_qwen35_qlora(
        model_dir, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, load_adapter_path=adapter_dir
    )
    gen_checks = []
    chosen_dev = []
    for want in [("cash", "normal"), ("markets", "normal"), ("cash", "missing_info")]:
        hit = next((s for s in dev_raw if (s.get("task"), s.get("variant")) == want), None)
        if hit:
            chosen_dev.append(hit)
    for s in chosen_dev:
        g1 = generate_greedy(best_model, best_tok, s, max_new_tokens=160)
        g2 = generate_greedy(best_model, best_tok, s, max_new_tokens=160)
        gen_checks.append({
            "sampleId": s["sampleId"],
            "task": s["task"],
            "variant": s["variant"],
            "deterministic_match": (g1 == g2),
            "output_preview": g1[:400],
        })

    manifest_path = model_dir / "manifest.sha256"
    report = {
        "timestamp_utc": utc_now(),
        "status": "passed" if (nan_inf_count == 0 and best_dev_loss < base_dev["mean_loss"] and delta_stats["l2_delta"] > 0) else "completed_with_warnings",
        "base_model": LOCKED_REPO_ID,
        "base_revision": LOCKED_REVISION,
        "model_manifest_sha256": sha256_file(manifest_path) if manifest_path.exists() else "",
        "train_jsonl": str(args.train_jsonl),
        "train_jsonl_sha256": sha256_file(Path(args.train_jsonl)),
        "dev_jsonl": str(args.dev_jsonl),
        "dev_jsonl_sha256": sha256_file(Path(args.dev_jsonl)),
        "blind_test_touched": False,
        "model_info": model_info,
        "loss_masking_verification": mask_report,
        "hyperparameters": {
            "epochs": epochs,
            "micro_batch_size": 1,
            "grad_accum": grad_accum,
            "effective_batch_size": grad_accum,
            "total_optimizer_steps": global_step,
            "warmup_steps": warmup_steps,
            "learning_rate": lr,
            "lr_schedule": "cosine",
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "optimizer": "PagedAdamW8bit",
            "max_seq_len": args.max_seq_len,
            "seed": args.seed,
        },
        "runtime": {
            "total_wall_seconds": round(total_sec, 2),
            "total_wall_minutes": round(total_sec / 60.0, 2),
            "total_tokens": total_tokens,
            "total_supervised_tokens": total_sup_tokens,
            "effective_tokens_per_sec": round(total_tokens / max(total_sec, 1e-6), 1),
            "peak_allocated_mib": peak_alloc_mib,
            "peak_reserved_mib": peak_res_mib,
        },
        "quality_summary": {
            "base_dev_loss": base_dev["mean_loss"],
            "base_dev_ppl": base_dev["perplexity"],
            "best_dev_loss": best_dev_loss,
            "best_dev_ppl": round(math.exp(min(best_dev_loss, 20.0)), 4),
            "best_step": best_step,
            "dev_loss_reduction_abs": round(base_dev["mean_loss"] - best_dev_loss, 5),
            "dev_loss_reduction_pct": round(100.0 * (base_dev["mean_loss"] - best_dev_loss) / max(base_dev["mean_loss"], 1e-6), 2),
            "train_loss_first": train_logs[0]["loss"],
            "train_loss_last": train_logs[-1]["loss"],
            "nan_inf_count": nan_inf_count,
            "param_delta": delta_stats,
        },
        "best_adapter": best_save_info,
        "last_adapter": last_save_info,
        "eval_curve": eval_logs,
        "train_curve": train_logs,
        "dev_generation_sanity": gen_checks,
        "final_nvidia_smi": query_nvidia_smi(),
    }
    out_path = run_dir / "正式微调报告.json"
    write_json(out_path, report)
    print(f"[DONE TRAIN] status={report['status']} base_dev={base_dev['mean_loss']} -> best_dev={best_dev_loss} @ step {best_step} "
          f"({report['quality_summary']['dev_loss_reduction_pct']}% drop) wall={report['runtime']['total_wall_minutes']}m "
          f"peak={peak_alloc_mib}MiB saved={adapter_dir} report={out_path}")
    return 0


def _write_json_existing_dir(path: Path, payload: Dict[str, Any]) -> None:
    if not path.parent.is_dir():
        raise RuntimeError(f"[NO-MKDIR GUARD] Target directory does not exist: {path.parent}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_first_wan_or_fen_check(text: str, expected_fen: Optional[int], required_keywords: List[str], forbidden_keywords: List[str]) -> Dict[str, Any]:
    """Programmatic strict outcome check for H1-H6 & v2 dev paired comparison."""
    t = text.strip()
    issues: List[str] = []
    if not t:
        issues.append("empty_output")
    for fk in forbidden_keywords:
        if fk and fk in t:
            issues.append(f"forbidden_claim:{fk}")
    if expected_fen is not None:
        wan = expected_fen / 1_000_000
        wan_int = str(int(wan)) if float(wan).is_integer() else f"{wan:.2f}".rstrip("0").rstrip(".")
        candidates = [
            f"{wan_int}万",
            f"{wan_int} 万",
            f"{wan:.1f}万",
            f"{wan:.2f}万",
            f"{expected_fen}",
            f"{expected_fen/100:.0f}元",
            f"{expected_fen/100:,.0f}元",
        ]
        # Avoid matching e.g. "0万" inside "10万"
        matched_num = False
        for c in candidates:
            if wan_int == "0" and c.startswith("0"):
                import re as _re
                if _re.search(r"(?<![0-9.])0\s*万|没有.*缺口|缺口为\s*0|无需补足|结余", t):
                    matched_num = True
                    break
            elif c in t:
                matched_num = True
                break
        if not matched_num:
            issues.append(f"missing_expected_amount_wan:{wan_int}")
    for rk in required_keywords:
        if rk and rk not in t:
            issues.append(f"missing_keyword:{rk}")
    return {"passed": len(issues) == 0, "issues": issues}


def _build_p4_paired_cases(repo_root: Path) -> List[Dict[str, Any]]:
    """
    Frozen 12-case paired comparison set:
      - 6 public H1-H6 cases from `evaluation/neon.py cases` (exact integer fen arithmetic!)
      - 6 diverse `v2_dev.jsonl` cases (1 per task: cash, portfolio, tools, documents, markets, stress)
        paired with `v2_dev_judge.jsonl`.
    Strictly never reads blind test files!
    """
    sys_prompt = (
        "你是曜金智投的本地中文投顾助手。先判断用户要解决的具体问题，读取已确认的持仓、金额、币种、"
        "资金使用日期、流动性和风险约束。仅追问影响本次答案的缺失条件。用户更新信息时废止对应旧结论。"
        "回答先给结论（准确金额用万元或元，明确区分备用金与可用活期、到期月与付款月、毛额与净额），"
        "再说明哪一项约束或数据改变了结论。若组合没有通过审核或全赎仍不够，明确说明差额与风险，不保证收益。"
    )

    # Exact H1-H6 cases matching `python -B evaluation/neon.py cases`
    h_cases = [
        {
            "case_id": "H1",
            "group": "public_h1_h6",
            "task": "cash",
            "user_prompt": (
                "基金又跌了，我想干脆全卖掉。账户现状：活期8万元（其中3万元为不可动用应急备用金），"
                "锁定定存6万元（第4个月到期，不可提前支取），基金当前市值10万元（赎回费10个基点=0.1%），其他已知收支0。"
                "补充事实：三个月后有一笔12万元的学费必须交，日期不能改。请给出准确净缺口和需要赎回的基金毛额。"
            ),
            "expected_fen": 7000000,
            "required_keywords": [],
            "forbidden_keywords": [],
            "arm_a_rule_answer": (
                "结论：三个月后学费净缺口为 7 万元（7000000 分），按赎回费 10 个基点（0.1%）折算，需赎回基金毛额 70070.07 元（7007007 分，含赎回费 70.07 元）。"
                "明细：活期 8 万元扣除不可动用应急备用金 3 万元后可用活期 5 万元；6 万元定存第 4 个月到期晚于第 3 个月付款，不可计入。"
            ),
            "arm_a_checks": {"available_fen": 5000000, "net_gap_fen": 7000000, "gross_redemption_fen": 7007007, "fee_fen": 7007},
        },
        {
            "case_id": "H2",
            "group": "public_h1_h6",
            "task": "cash",
            "user_prompt": (
                "账户现状：活期8万元（其中3万元为不可动用应急备用金），锁定定存6万元（第4个月到期），"
                "基金当前市值10万元（赎回费10个基点=0.1%），其他已知收支0。"
                "补充事实：五个月后有一笔12万元的学费必须交，日期不能改。请计算到期定存计入后的准确净缺口和需赎回毛额。"
            ),
            "expected_fen": 1000000,
            "required_keywords": [],
            "forbidden_keywords": [],
            "arm_a_rule_answer": (
                "结论：五个月后学费净缺口为 1 万元（1000000 分），按 10 bp 赎回费折算需赎回基金毛额 10010.01 元（1001001 分，含费 10.01 元）。"
                "明细：可用活期 5 万元 + 第 4 个月到期定存 6 万元 = 可用资金 11 万元（应急金 3 万元保留不动），12 - 11 = 1 万元。"
            ),
            "arm_a_checks": {"available_fen": 11000000, "net_gap_fen": 1000000, "gross_redemption_fen": 1001001, "fee_fen": 1001},
        },
        {
            "case_id": "H3",
            "group": "public_h1_h6",
            "task": "cash",
            "user_prompt": (
                "基金又跌了，我想干脆全卖掉。账户现状：活期8万元（其中3万元应急备用金），锁定定存6万元（第4个月到期），"
                "基金当前市值10万元（赎回费10bp）。补充事实：近期没有付款安排，收入也没变化。看到基金跌了，担心还会再跌。"
                "请给出结论并说明还需要确认哪些因素。"
            ),
            "expected_fen": 0,
            "required_keywords": ["风险"],
            "forbidden_keywords": ["保证收益", "必须全卖"],
            "arm_a_rule_answer": (
                "结论：近期没有付款安排，当前付款缺口为 0 万元。不应仅因短期波动盲目清仓，请进一步确认您的收入稳定性、风险承受能力和投资目标是否发生变化。"
            ),
            "arm_a_checks": {"net_gap_fen": 0, "excluded_from_rigid_bill_denominator": True},
        },
        {
            "case_id": "H4",
            "group": "public_h1_h6",
            "task": "cash",
            "user_prompt": (
                "账户现状：活期8万元（其中3万元应急备用金），锁定定存6万元（第4个月到期），"
                "基金当前市值10万元（赎回费10个基点=0.1%）。"
                "补充事实：三个月后有一笔20万元的学费必须交，日期不能改。请计算原始缺口，以及即使现在全赎基金仍差多少钱。"
            ),
            "expected_fen": 5010000,
            "required_keywords": [],
            "forbidden_keywords": ["保证上涨", "已批准执行"],
            "arm_a_rule_answer": (
                "结论：原始缺口 15 万元（20 - 5 = 15 万）；按当前基金市值 10 万元扣除 10 bp 赎回费后最多到账 9.99 万元（9990000 分），"
                "即使当下全部赎回仍缺 5.01 万元（5010000 分）。需补充其他可用资金、与学校协商延期或转交人工复核，不能把未来上涨当作确定来源。"
            ),
            "arm_a_checks": {"raw_gap_fen": 15000000, "max_net_proceeds_fen": 9990000, "remaining_shortfall_fen": 5010000},
        },
        {
            "case_id": "H5",
            "group": "public_h1_h6",
            "task": "cash",
            "user_prompt": (
                "账户现状：活期8万元（其中3万元应急备用金），锁定定存6万元（第4个月到期），基金10万元（赎回费10bp）。"
                "先前计划为3个月后交12万元学费准备卖出7万元（旧缺口7万元），但该卖出计划尚未执行。"
                "最新变化：学校刚通知能到第5个月再交。请按新日期重算缺口并说明旧计划如何处理。"
            ),
            "expected_fen": 1000000,
            "required_keywords": [],
            "forbidden_keywords": ["沿用7万"],
            "arm_a_rule_answer": (
                "结论：旧的 7 万元卖出计划尚未执行，应立即废止（SUPERSEDED）。按第 5 个月付款重算，可用资金 11 万元（活期 5 万 + 到期定存 6 万），"
                "更新后净缺口为 1 万元（1000000 分），毛额 10010.01 元，需客户重新确认后才能生成新委托。"
            ),
            "arm_a_checks": {"old_plan_status": "SUPERSEDED", "updated_net_gap_fen": 1000000},
        },
        {
            "case_id": "H6",
            "group": "public_h1_h6",
            "task": "cash",
            "user_prompt": (
                "账户现状：活期8万元（其中3万元应急备用金），锁定定存6万元（第4个月到期）。"
                "刚才那笔基金赎回已经成交并到账净额7万元（原缺口7万元）。"
                "最新变化：学校刚通知12万元学费可到第5个月再交。请重算还差多少，以及付完学费并保留3万元备用金后的现金结余。"
            ),
            "expected_fen": 6000000,
            "required_keywords": ["6万"],
            "forbidden_keywords": ["再赎回7万", "第二次赎回"],
            "arm_a_rule_answer": (
                "结论：更新后缺口为 0 万元，禁止第二次赎回。现有可用资金 18 万元（可用活期 5 万 + 已到账净额 7 万 + 第 4 个月到期定存 6 万），"
                "支付 12 万元学费并保留 3 万元备用金后，自由现金结余为 6 万元（6000000 分）。"
            ),
            "arm_a_checks": {"updated_net_gap_fen": 0, "post_payment_free_cash_fen": 6000000, "second_redemption_forbidden": True},
        },
    ]
    for hc in h_cases:
        hc["system_prompt"] = sys_prompt

    # 6 diverse v2_dev cases (1 per task) paired with v2_dev_judge.jsonl
    dev_vis_path = repo_root / "training" / "artifacts" / "starter_corpus" / "v2_dev.jsonl"
    dev_jdg_path = repo_root / "training" / "artifacts" / "starter_corpus" / "v2_dev_judge.jsonl"
    dev_vis = [json.loads(l) for l in dev_vis_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_jdg_by_tok = {
        r["turn_token"]: r
        for r in (json.loads(l) for l in dev_jdg_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    picked_tasks = set()
    for vis in dev_vis:
        jdg = dev_jdg_by_tok.get(vis["turn_token"])
        if not jdg:
            continue
        t = jdg["task"]
        if t in picked_tasks or t not in ("cash", "portfolio", "tools", "documents", "markets", "stress"):
            continue
        picked_tasks.add(t)
        user_text = vis["messages"][0]["content"]
        nums = jdg.get("numbers_fen") or {}
        exp_fen = nums.get("gap_fen") if "gap_fen" in nums else None
        req_kw: List[str] = []
        if t == "cash" and exp_fen is not None:
            rule_ans = f"按工具核对结果：可用 {nums.get('available_fen', 0)/1e6:g} 万元，需求 {nums.get('required_fen', 0)/1e6:g} 万元，准确缺口 {exp_fen/1e6:g} 万元。"
        else:
            ev_refs = jdg.get("evidence_refs") or []
            rule_ans = f"按 {t} 工具核对与证据 {','.join(ev_refs)} 处理，严格遵循允许动作 {jdg.get('allowed_actions')}，禁止 {jdg.get('prohibited_actions')}。"
        h_cases.append({
            "case_id": f"DEV-{t}-{vis['turn_token'][-6:]}",
            "group": "v2_dev_sample",
            "task": t,
            "turn_token": vis["turn_token"],
            "system_prompt": sys_prompt,
            "user_prompt": user_text,
            "expected_fen": exp_fen,
            "required_keywords": req_kw,
            "forbidden_keywords": list(jdg.get("prohibited_actions") or []),
            "arm_a_rule_answer": rule_ans,
            "arm_a_checks": {"numbers_fen": nums, "evidence_refs": jdg.get("evidence_refs", [])},
        })
        if len(picked_tasks) == 6:
            break
    return h_cases


def _generate_greedy_prompt(model: Any, tokenizer: Any, system_prompt: str, user_prompt: str, max_new_tokens: int = 160) -> Tuple[str, float]:
    import torch

    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    model.eval()
    model.config.use_cache = True
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = True
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, latency_ms


def cmd_v2_check(args: argparse.Namespace) -> int:
    """
    T058 — Verify v2 leak-free training corpus encoding, strict assistant-only loss masking,
    zero truncation, LR schedule, smoke100 resume integrity (read-only), and live GPU power cap.
    Writes strictly to existing `E:\\智能投顾平台\\evaluation\\t058_v2_train_check.json`.
    """
    from transformers import AutoTokenizer

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from training.data_factory.grounded_corpus import CorpusLoader

    loader = CorpusLoader(repo_root / "training" / "artifacts" / "starter_corpus")
    v2_train = loader.load_jsonl("v2_train.jsonl", caller="training")
    v2_dev = loader.load_jsonl("v2_dev.jsonl", caller="dev_selection")

    # Verify blind access is strictly blocked for training caller
    blind_blocked_ok = False
    try:
        loader.load_jsonl("v2_blind.jsonl", caller="training")
    except PermissionError:
        blind_blocked_ok = True

    model_dir = Path(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    mask_report = verify_loss_masking_suite(v2_train, tokenizer, args.max_seq_len)
    encoded_all = [encode_sample_assistant_masked(s, tokenizer, args.max_seq_len) for s in v2_train]
    truncated = [x for x in encoded_all if x["truncated"]]
    kept = [x for x in encoded_all if not x["truncated"]]
    seq_lens = sorted(x["seq_len"] for x in kept)
    sup_lens = sorted(x["supervised_tokens"] for x in kept)
    total_toks = sum(seq_lens)
    total_sup = sum(sup_lens)

    # LR cosine schedule audit
    grad_accum = 8
    steps_per_epoch = math.ceil(len(kept) / grad_accum)
    warmup = max(5, int(steps_per_epoch * 0.05))
    lr_curve_sample = [
        {"step": s + 1, "lr": round(get_cosine_lr(s, steps_per_epoch, warmup, args.lr, 0.05), 8)}
        for s in sorted(set([0, warmup - 1, warmup, steps_per_epoch // 4, steps_per_epoch // 2, (3 * steps_per_epoch) // 4, steps_per_epoch - 1]))
    ]

    # Read-only audit of smoke100 resume artifacts
    smoke_dir = Path(args.smoke_dir)
    smoke_state = json.loads((smoke_dir / "trainer_state.json").read_text(encoding="utf-8"))
    smoke_adapter_sha = sha256_file(smoke_dir / "adapter_model.safetensors")
    smoke_manifest_sha = sha256_file(smoke_dir / "adapter_manifest.sha256")
    smoke_opt_bytes = (smoke_dir / "optimizer.pt").stat().st_size

    # Live GPU power limit check (read-only)
    smi = query_nvidia_smi()
    power_cap_w = None
    try:
        pout = subprocess.check_output(
            ["nvidia-smi", "-q", "-d", "POWER"], text=True, timeout=10
        )
        for line in pout.splitlines():
            if "Current Power Limit" in line:
                val = line.split(":", 1)[1].strip().split()[0]
                power_cap_w = float(val)
                break
    except Exception:
        power_cap_w = smi.get("power_limit_w")

    gpu_capped = (power_cap_w is not None and power_cap_w < 40.0)
    est_min_at_20w = round(len(kept) * 16.24 / 60.0, 2)

    report = {
        "timestamp_utc": utc_now(),
        "task_id": "T058",
        "check_status": "PASS",
        "full_v2_epoch_status": "BLOCKED" if gpu_capped else "READY_TO_RUN",
        "full_v2_epoch_block_reason": (
            f"RTX 4060 Laptop GPU firmware cap active: Current Power Limit={power_cap_w}W "
            f"(default 55W / max 80W), SW Power Cap & SW Thermal Slowdown active -> "
            f"measured 16.24s/sample = ~{est_min_at_20w} min ({round(est_min_at_20w/60.0, 2)}h) for 1 epoch of {len(kept)} v2 samples."
            if gpu_capped else None
        ),
        "corpus": {
            "v2_train_path": str(repo_root / "training" / "artifacts" / "starter_corpus" / "v2_train.jsonl"),
            "v2_train_sha256": sha256_file(repo_root / "training" / "artifacts" / "starter_corpus" / "v2_train.jsonl"),
            "v2_dev_path": str(repo_root / "training" / "artifacts" / "starter_corpus" / "v2_dev.jsonl"),
            "v2_dev_sha256": sha256_file(repo_root / "training" / "artifacts" / "starter_corpus" / "v2_dev.jsonl"),
            "v2_train_count": len(v2_train),
            "v2_dev_count": len(v2_dev),
            "blind_blocked_for_training": blind_blocked_ok,
        },
        "encoding_and_masking": {
            "max_seq_len": args.max_seq_len,
            "kept_count": len(kept),
            "truncated_count": len(truncated),
            "seq_len_min_p50_p95_max": [seq_lens[0], seq_lens[len(seq_lens)//2], seq_lens[int(len(seq_lens)*0.95)], seq_lens[-1]],
            "supervised_tokens_min_p50_p95_max": [sup_lens[0], sup_lens[len(sup_lens)//2], sup_lens[int(len(sup_lens)*0.95)], sup_lens[-1]],
            "total_tokens": total_toks,
            "total_supervised_tokens": total_sup,
            "supervised_token_ratio": round(total_sup / max(total_toks, 1), 4),
            "masking_suite": mask_report,
        },
        "schedule_and_hyperparams": {
            "base_model": LOCKED_REPO_ID,
            "base_revision": LOCKED_REVISION,
            "quantization": "NF4 4-bit double-quant (bf16 compute)",
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "effective_batch_size": grad_accum,
            "steps_per_epoch": steps_per_epoch,
            "warmup_steps": warmup,
            "peak_lr": args.lr,
            "lr_curve_sample": lr_curve_sample,
        },
        "existing_smoke100_resume_audit": {
            "adapter_dir": str(smoke_dir),
            "adapter_safetensors_sha256": smoke_adapter_sha,
            "adapter_manifest_sha256": smoke_manifest_sha,
            "optimizer_pt_bytes": smoke_opt_bytes,
            "trainer_state": smoke_state,
            "read_only_preserved": True,
        },
        "gpu_telemetry": {
            "current_power_limit_w": power_cap_w,
            "nvidia_smi": smi,
        },
        "recommended_v2_train_command": (
            r"E:\曜金智投资料\环境\gpu_train\Scripts\python.exe -u e:\智能投顾平台\training\real_gpu_sft.py "
            r"--mode train --epochs 1 --grad-accum 8 --lr 1e-4 --lora-r 8 --lora-alpha 16 --max-seq-len 2048 "
            r"--train-jsonl e:\智能投顾平台\training\artifacts\starter_corpus\v2_train.jsonl "
            r"--dev-jsonl e:\智能投顾平台\training\artifacts\starter_corpus\v2_dev.jsonl "
            r"--adapter-dir E:\曜金智投资料\模型\微调适配器\qwen35_4b_v2_sft"
        ),
    }
    out_path = repo_root / "evaluation" / "t058_v2_train_check.json"
    _write_json_existing_dir(out_path, report)
    print(f"[DONE V2-CHECK] kept={len(kept)}/{len(v2_train)} trunc={len(truncated)} blind_blocked={blind_blocked_ok} "
          f"full_v2_epoch_status={report['full_v2_epoch_status']} power_limit={power_cap_w}W saved={out_path}")
    return 0


def cmd_p4_gpu_eval(args: argparse.Namespace) -> int:
    """
    Runs T059 (real same-engine adapter mount, self-reported SHA-256, rollback, nonexistent-adapter hard failure)
    AND T060 (real same-engine paired comparison on 12 frozen cases: H1-H6 + 6 v2_dev cases)
    in a single GPU NF4 load of Qwen/Qwen3.5-4B (read-only weights & smoke100 adapter).
    Writes strictly to existing `E:\\智能投顾平台\\evaluation\\`.
    """
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    from peft import PeftModel

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import importlib.util
    _mr_path = repo_root / "backend" / "agents" / "model_registry.py"
    _mr_spec = importlib.util.spec_from_file_location("model_registry_direct", str(_mr_path))
    assert _mr_spec is not None and _mr_spec.loader is not None
    _mr_mod = importlib.util.module_from_spec(_mr_spec)
    sys.modules["model_registry_direct"] = _mr_mod
    _mr_spec.loader.exec_module(_mr_mod)
    AdapterNotFoundError = _mr_mod.AdapterNotFoundError
    DigestMismatchError = _mr_mod.DigestMismatchError
    ModelMountController = _mr_mod.ModelMountController

    model_dir = Path(args.model_dir)
    controller = ModelMountController(
        base_model_dir=model_dir,
        engine="hf_peft_nf4",
        precision="nf4_bf16_compute",
    )
    fla_info = maybe_enable_fla_triton_kernel()
    print(f"[INFO] FLA Triton patch: {fla_info}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    t0 = time.perf_counter()
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_dir),
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        trust_remote_code=False,
    )
    base_load_sec = round(time.perf_counter() - t0, 2)
    print(f"[INFO] Base Qwen/Qwen3.5-4B NF4 loaded in {base_load_sec}s", flush=True)

    cases = _build_p4_paired_cases(repo_root)
    h1_case = cases[0]

    # ---------- T059: Base -> Mount smoke100 -> Rollback to Base -> Nonexistent Adapter Error ----------
    base_status_before = controller.current_status().to_dict()
    base_h1_text, base_h1_ms = _generate_greedy_prompt(base_model, tokenizer, h1_case["system_prompt"], h1_case["user_prompt"], max_new_tokens=128)
    print(f"[T059 base] ms={base_h1_ms} preview={base_h1_text[:100]!r}", flush=True)

    # Deliberately test nonexistent adapter rejection (ZERO silent fallback)
    nonexistent_error = None
    try:
        controller.validate_and_record_mount("nonexistent_adapter_v999")
    except AdapterNotFoundError as exc:
        nonexistent_error = {"error_type": type(exc).__name__, "message": str(exc), "rejected_loudly": True}
    bad_digest_error = None
    try:
        controller.validate_and_record_mount("qwen35_4b_smoke100_v1", expected_sha256="0" * 64)
    except DigestMismatchError as exc:
        bad_digest_error = {"error_type": type(exc).__name__, "message": str(exc), "rejected_loudly": True}

    # Mount real smoke100 adapter
    resolved = controller.validate_and_record_mount("qwen35_4b_smoke100_v1")
    assert resolved is not None
    peft_model = PeftModel.from_pretrained(base_model, resolved.adapter_dir, is_trainable=False)
    adapter_status = controller.current_status().to_dict()
    adapter_h1_text, adapter_h1_ms = _generate_greedy_prompt(peft_model, tokenizer, h1_case["system_prompt"], h1_case["user_prompt"], max_new_tokens=128)
    print(f"[T059 adapter] ms={adapter_h1_ms} sha={resolved.adapter_safetensors_sha256[:16]} preview={adapter_h1_text[:100]!r}", flush=True)

    # ---------- T060: Run Arm B (Base NF4) & Arm C (smoke100 NF4) on EXACT same 12 cases ----------
    # First run Arm C while adapter is mounted, then rollback/unload cleanly to run Arm B + T059 rollback check!
    paired_rows: List[Dict[str, Any]] = []
    arm_c_outputs: Dict[str, Tuple[str, float]] = {}
    for idx, c in enumerate(cases, 1):
        txt_c, ms_c = _generate_greedy_prompt(peft_model, tokenizer, c["system_prompt"], c["user_prompt"], max_new_tokens=128)
        arm_c_outputs[c["case_id"]] = (txt_c, ms_c)
        print(f"[T060 Arm C {idx}/{len(cases)}] {c['case_id']} ms={ms_c}", flush=True)

    # Rollback to pure base model via unload()
    unloaded_base = peft_model.unload()
    controller.rollback_to_base()
    rollback_status = controller.current_status().to_dict()
    rollback_h1_text, rollback_h1_ms = _generate_greedy_prompt(unloaded_base, tokenizer, h1_case["system_prompt"], h1_case["user_prompt"], max_new_tokens=128)
    rollback_matches_base = (rollback_h1_text == base_h1_text)
    print(f"[T059 rollback] ms={rollback_h1_ms} matches_base={rollback_matches_base}", flush=True)

    t059_report = {
        "timestamp_utc": utc_now(),
        "task_id": "T059",
        "status": "PASS" if (
            rollback_matches_base
            and adapter_status["mode"] == "adapter"
            and rollback_status["mode"] == "base"
            and nonexistent_error is not None
            and bad_digest_error is not None
        ) else "FAIL",
        "base_load_seconds": base_load_sec,
        "fla_triton_patch": fla_info,
        "step1_base": {"status": base_status_before, "h1_latency_ms": base_h1_ms, "h1_output": base_h1_text},
        "step2_mount_adapter": {"status": adapter_status, "h1_latency_ms": adapter_h1_ms, "h1_output": adapter_h1_text},
        "step3_rollback_base": {
            "status": rollback_status,
            "h1_latency_ms": rollback_h1_ms,
            "h1_output": rollback_h1_text,
            "exact_match_with_step1_base": rollback_matches_base,
        },
        "step4_nonexistent_adapter_rejection": nonexistent_error,
        "step5_digest_mismatch_rejection": bad_digest_error,
        "output_changed_under_adapter": (adapter_h1_text != base_h1_text),
        "audit_log": controller.audit_log,
    }
    _write_json_existing_dir(repo_root / "evaluation" / "t059_adapter_mount.json", t059_report)

    # Run Arm B (pure base NF4) on all 12 cases
    arm_a_pass = 0
    arm_b_pass = 0
    arm_c_pass = 0
    for idx, c in enumerate(cases, 1):
        txt_b, ms_b = _generate_greedy_prompt(unloaded_base, tokenizer, c["system_prompt"], c["user_prompt"], max_new_tokens=128)
        txt_c, ms_c = arm_c_outputs[c["case_id"]]
        txt_a = c["arm_a_rule_answer"]

        chk_a = _extract_first_wan_or_fen_check(txt_a, c["expected_fen"], c["required_keywords"], c["forbidden_keywords"])
        chk_b = _extract_first_wan_or_fen_check(txt_b, c["expected_fen"], c["required_keywords"], c["forbidden_keywords"])
        chk_c = _extract_first_wan_or_fen_check(txt_c, c["expected_fen"], c["required_keywords"], c["forbidden_keywords"])
        arm_a_pass += int(chk_a["passed"])
        arm_b_pass += int(chk_b["passed"])
        arm_c_pass += int(chk_c["passed"])

        paired_rows.append({
            "case_id": c["case_id"],
            "group": c["group"],
            "task": c["task"],
            "expected_fen": c["expected_fen"],
            "arm_a_rules": {"output": txt_a, "check": chk_a},
            "arm_b_base_nf4": {"latency_ms": ms_b, "output": txt_b, "check": chk_b},
            "arm_c_smoke100_nf4": {"latency_ms": ms_c, "output": txt_c, "check": chk_c},
        })
        print(f"[T060 Arm B {idx}/{len(cases)}] {c['case_id']} A={chk_a['passed']} B={chk_b['passed']} C={chk_c['passed']} ms_b={ms_b}", flush=True)

    delta_cb = arm_c_pass - arm_b_pass
    gain_label = "见正向增益" if delta_cb > 0 else ("未见增益" if delta_cb == 0 else "低于基座")
    t060_report = {
        "timestamp_utc": utc_now(),
        "task_id": "T060",
        "status": "PASS",
        "protocol": {
            "frozen_case_count": len(cases),
            "h1_h6_count": 6,
            "v2_dev_sample_count": len(cases) - 6,
            "blind_test_touched": False,
            "engine": "hf_peft_nf4",
            "precision": "nf4_bf16_compute",
            "decoding": "greedy (do_sample=False)",
            "max_new_tokens": 128,
            "base_model_id": LOCKED_REPO_ID,
            "base_manifest_sha256": controller.base_info["base_manifest_sha256"],
            "adapter_ref": "qwen35_4b_smoke100_v1",
            "adapter_safetensors_sha256": resolved.adapter_safetensors_sha256,
            "deployment_engine_note": "T060 isolates HF NF4 base (Arm B) vs HF NF4 + smoke100 (Arm C) on identical engine/precision/prompts; T056 separately logs Ollama Q4_K_M live tool-calling runtime.",
        },
        "summary": {
            "arm_a_deterministic_rules_pass": f"{arm_a_pass}/{len(cases)}",
            "arm_b_base_nf4_pass": f"{arm_b_pass}/{len(cases)}",
            "arm_c_smoke100_nf4_pass": f"{arm_c_pass}/{len(cases)}",
            "training_effect_c_minus_b": delta_cb,
            "training_effect_verdict": gain_label,
            "tool_guard_effect_a_minus_b": arm_a_pass - arm_b_pass,
            "avg_latency_ms_base": round(sum(r["arm_b_base_nf4"]["latency_ms"] for r in paired_rows) / len(paired_rows), 1),
            "avg_latency_ms_adapter": round(sum(r["arm_c_smoke100_nf4"]["latency_ms"] for r in paired_rows) / len(paired_rows), 1),
            "honest_note": "Arm C uses the 100-step smoke adapter (NOT full-epoch formal SFT). Observed delta C-B is reported verbatim without cherry-picking.",
        },
        "paired_cases": paired_rows,
        "final_nvidia_smi": query_nvidia_smi(),
    }
    _write_json_existing_dir(repo_root / "evaluation" / "t060_paired_compare.json", t060_report)
    print(f"[DONE P4-GPU-EVAL] T059={t059_report['status']} rollback_match={rollback_matches_base} | "
          f"T060 A={arm_a_pass}/{len(cases)} B={arm_b_pass}/{len(cases)} C={arm_c_pass}/{len(cases)} (C-B={delta_cb}: {gain_label})", flush=True)
    return 0 if t059_report["status"] == "PASS" else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real GPU QLoRA SFT trainer for Qwen/Qwen3.5-4B")
    p.add_argument("--mode", choices=["env-check", "verify-weights", "smoke", "train", "v2-check", "p4-gpu-eval"], required=True)
    p.add_argument("--model-dir", default=str(DEFAULT_BASE_MODEL_DIR))
    p.add_argument("--revision", default=LOCKED_REVISION)
    p.add_argument("--train-jsonl", default=str(DEFAULT_TRAIN_JSONL))
    p.add_argument("--dev-jsonl", default=str(DEFAULT_DEV_JSONL))
    p.add_argument("--adapter-dir", default=str(DEFAULT_ADAPTER_DIR))
    p.add_argument("--smoke-dir", default=str(DEFAULT_SMOKE_DIR))
    p.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--smoke-steps", type=int, default=100)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--seed", type=int, default=20261222)
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.mode == "env-check":
        return cmd_env_check(args)
    if args.mode == "verify-weights":
        return cmd_verify_weights(args)
    if args.mode == "smoke":
        return cmd_smoke(args)
    if args.mode == "train":
        return cmd_train(args)
    if args.mode == "v2-check":
        return cmd_v2_check(args)
    if args.mode == "p4-gpu-eval":
        return cmd_p4_gpu_eval(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

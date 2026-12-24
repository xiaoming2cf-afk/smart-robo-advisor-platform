#!/usr/bin/env python3
"""Continue the saved T058 adapter in the original sample order using repaired v2 rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections import Counter
from pathlib import Path

import real_gpu_sft as sft


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_TRAIN = ROOT / "training/artifacts/starter_corpus/v2_train.jsonl"
REPAIRED_TRAIN = ROOT / "训练集/03_remediated_v2/v2_remediated_train.jsonl"
REPORT = ROOT / "evaluation/t058_v2_train_check.json"
SOURCE = sft.DEFAULT_ADAPTER_DIR.parent / "qwen35_4b_v2_sft"
MILESTONES = {72, 84, 96, 108, 120}
EVAL_MILESTONES = {84, 120}
SEED = 20261223
SOURCE_STEP = 60
MAX_SEQ_LEN = 2048


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        scratch = Path(handle.name)
        handle.write(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8"))
    try:
        os.replace(scratch, path)
    finally:
        scratch.unlink(missing_ok=True)


def verify_manifest(checkpoint):
    manifest = checkpoint / "adapter_manifest.sha256"
    names = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if Path(name).name != name or name in names:
            raise RuntimeError(f"Invalid checkpoint manifest entry {name}")
        if sft.sha256_file(checkpoint / name) != expected:
            raise RuntimeError(f"Checkpoint file changed: {checkpoint / name}")
        names.add(name)
    required = {"trainer_state.json", "optimizer.pt", "adapter_model.safetensors", "adapter_config.json"}
    if not required <= names:
        raise RuntimeError(f"Incomplete checkpoint: {required - names}")
    return names


def ordered_v2(rows):
    families = sorted({row["familyId"] for row in rows})
    rng = random.Random(SEED)
    rng.shuffle(families)
    heldout = set(families[:18])
    pool = []
    legacy_eval = {}
    for row in rows:
        if row["familyId"] in heldout:
            legacy_eval.setdefault(row["familyId"], row)
        else:
            pool.append(row)
    rng.shuffle(pool)
    return pool, list(legacy_eval.values())


def sequence_signature(row):
    turns = [message for message in row["messages"] if message["role"] in {"user", "assistant"}]
    return hashlib.sha256(json.dumps(turns, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def build_plan(old_report, tokenizer):
    original = sft.load_dataset_jsonl(ORIGINAL_TRAIN)
    repaired = sft.load_dataset_jsonl(REPAIRED_TRAIN)
    by_original = {row["original_sample_id"]: row for row in repaired}
    if len(by_original) != len(repaired):
        raise RuntimeError("Repaired corpus contains duplicate original IDs")
    pool, history_eval = ordered_v2(original)
    if len(pool) != 1128 or len(history_eval) != 18:
        raise RuntimeError("Original T058 family split changed")

    def encode(row):
        record = dict(row, sampleId=row.get("sample_id") or row.get("sampleId"))
        result = sft.encode_sample_assistant_masked(record, tokenizer, MAX_SEQ_LEN)
        if result["truncated"]:
            raise RuntimeError(f"Sequence exceeds T058 context limit: {record['sampleId']}")
        return result

    history_keys = ("task", "variant", "tokens", "sup_tokens")
    actual_history = [encode(row) for row in pool[:SOURCE_STEP]]
    expected_history = [tuple(row[key] for key in history_keys) for row in old_report["step_curve"]]
    observed_history = [(row["task"], row["variant"], row["seq_len"], row["supervised_tokens"]) for row in actual_history]
    if observed_history != expected_history:
        raise RuntimeError("Recovered T058 order disagrees with the report's 60 step fingerprints")

    repaired_eval = [by_original[row["sampleId"]] for row in history_eval]
    heldout_families = {row["familyId"] for row in history_eval}
    blocked = pool[:SOURCE_STEP] + history_eval + repaired_eval
    blocked += [by_original[row["sampleId"]] for row in pool[:SOURCE_STEP] if row["sampleId"] in by_original]
    signatures = {sequence_signature(row) for row in blocked}
    plan, encoded, skipped = [], [], []
    action_counts = Counter()
    for rank, original_row in enumerate(pool[SOURCE_STEP:], SOURCE_STEP + 1):
        original_id = original_row["sampleId"]
        row = by_original.get(original_id)
        if row is None:
            skipped.append({"original_rank": rank, "original_sample_id": original_id, "reason": "absent_after_remediation"})
            continue
        if row["split"] != "train" or row["family_id"] != original_row["familyId"] or row["family_id"] in heldout_families:
            raise RuntimeError(f"Repaired sample crosses the training partition: {original_id}")
        signature = sequence_signature(row)
        if signature in signatures:
            skipped.append({"original_rank": rank, "original_sample_id": original_id, "reason": "duplicate_user_assistant_trajectory"})
            continue
        if row["independent_recalc_verified"] is not True:
            raise RuntimeError(f"Independent recalculation missing: {original_id}")
        signatures.add(signature)
        action_counts.update(row["remediation_actions"])
        encoded.append(encode(row))
        plan.append({
            "step": SOURCE_STEP + len(plan) + 1, "original_rank": rank,
            "original_sample_id": original_id, "sample_id": row["sample_id"],
            "family_id": row["family_id"], "task": row["task"], "variant": row["variant"],
            "remediation_actions": row["remediation_actions"],
        })
        if len(plan) == max(MILESTONES) - SOURCE_STEP:
            break
    if len(plan) != max(MILESTONES) - SOURCE_STEP:
        raise RuntimeError("Insufficient repaired rows for scheduled milestones")

    details = {
        "historical_steps_reproduced": len(observed_history), "training_rows": plan,
        "skipped_rows": skipped, "remediation_action_counts": dict(action_counts),
        "holdout": [
            {"family_id": old["familyId"], "original_sample_id": old["sampleId"], "repaired_sample_id": new["sample_id"], "task": old["task"]}
            for old, new in zip(history_eval, repaired_eval, strict=True)
        ],
    }
    evaluations = {"original_t058": list(map(encode, history_eval)), "repaired_v2": list(map(encode, repaired_eval))}
    return details, encoded, evaluations


def continual_eval(model, datasets, step, run_dir):
    path = run_dir / f"eval-step-{step:06d}.json"
    if path.exists():
        return read_json(path)
    result = {"global_step": step, "timestamp_utc": sft.utc_now(), "datasets": {}}
    for label, encoded in datasets.items():
        print(f"[EVAL] step={step} dataset={label} rows={len(encoded)}", flush=True)
        result["datasets"][label] = sft.evaluate_dev_loss(model, encoded)
    atomic_json(path, result)
    print(f"[EVAL] {json.dumps(result, ensure_ascii=False)}", flush=True)
    return result


def save(model, optimizer, step, args, meta):
    import torch

    destination = args.output_dir / f"step-{step:06d}"
    if destination.exists():
        raise FileExistsError(destination)
    stage = Path(tempfile.mkdtemp(dir=args.output_dir, prefix=f".step-{step:06d}-"))
    torch.save({"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()}, stage / "rng.pt")
    hashes = sft.save_checkpoint(model, optimizer, stage, step, meta)
    verify_manifest(stage)
    stage.rename(destination)
    return {**hashes, "save_dir": str(destination), "global_step": step}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, default=SOURCE)
    parser.add_argument("--target-step", type=int, choices=sorted(MILESTONES), default=120)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    report = read_json(REPORT)
    source_manifest = read_json(REPAIRED_TRAIN.parent / "remediation_manifest.json")
    data_hashes = {
        "original_sha256": sft.sha256_file(ORIGINAL_TRAIN),
        "repaired_sha256": sft.sha256_file(REPAIRED_TRAIN),
        "base_manifest_sha256": sft.sha256_file(sft.DEFAULT_BASE_MODEL_DIR / "manifest.sha256"),
    }
    expected = {
        "original_sha256": report["corpus"]["v2_train_sha256"],
        "repaired_sha256": source_manifest["outputs"][REPAIRED_TRAIN.name]["sha256"],
        "base_manifest_sha256": report["model_manifest_sha256"],
    }
    if data_hashes != expected:
        raise RuntimeError(f"Source hashes changed: {data_hashes!r}")
    source_names = verify_manifest(args.resume_from)
    state = read_json(args.resume_from / "trainer_state.json")
    start = int(state["global_step"])
    if not SOURCE_STEP <= start < args.target_step:
        raise RuntimeError(f"Invalid resume step {start} for target {args.target_step}")
    if start == SOURCE_STEP:
        if sft.sha256_file(args.resume_from / "adapter_manifest.sha256") != report["checkpoint"]["manifest_sha256"]:
            raise RuntimeError("Resume source does not match the original T058 checkpoint")

    tokenizer = AutoTokenizer.from_pretrained(str(sft.DEFAULT_BASE_MODEL_DIR), trust_remote_code=False, local_files_only=True)
    plan, rows, evaluations = build_plan(report, tokenizer)
    plan.update(data_hashes)
    path = args.run_dir / "sample_plan.json"
    if path.exists() and read_json(path) != plan:
        raise RuntimeError("Run already has a different sample plan")
    atomic_json(path, plan)
    plan_sha = sft.sha256_file(path)
    if start != SOURCE_STEP and (state.get("plan_sha256") != plan_sha or "rng.pt" not in source_names):
        raise RuntimeError("Resume checkpoint does not match the run plan or lacks RNG state")
    print(f"[PLAN] recovered={SOURCE_STEP}, resume={start}, target={args.target_step}, skipped={len(plan['skipped_rows'])}, sha256={plan_sha}", flush=True)
    if args.preflight:
        return

    import torch

    print(f"[LOAD] pid={os.getpid()} model={sft.DEFAULT_BASE_MODEL_DIR} adapter={args.resume_from}", flush=True)
    sft.set_seed(SEED)
    model, _, model_info = sft.load_qwen35_qlora(sft.DEFAULT_BASE_MODEL_DIR, load_adapter_path=args.resume_from)
    if not model_info["fla_triton_patch"]["enabled"]:
        raise RuntimeError(f"T058 FLA backend unavailable: {model_info['fla_triton_patch']}")
    optimizer = sft.build_optimizer(model, lr=1e-4)
    optimizer.load_state_dict(torch.load(args.resume_from / "optimizer.pt", map_location="cpu", weights_only=True))
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer_steps = {int(value["step"]) for value in optimizer.state.values()}
    if optimizer_steps != {start} or len(optimizer.state) != len(trainable):
        raise RuntimeError(f"Optimizer does not cover all trainable tensors at step {start}: {optimizer_steps}")
    learning_rates = {group["lr"] for group in optimizer.param_groups}
    if len(learning_rates) != 1:
        raise RuntimeError("Inconsistent stored learning rate")
    lr = learning_rates.pop()
    snapshot = sft.snapshot_trainable_params(model)
    if start == SOURCE_STEP or start in EVAL_MILESTONES:
        continual_eval(model, evaluations, start, args.run_dir)
    if "rng.pt" in source_names:
        rng_state = torch.load(args.resume_from / "rng.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng_state["cpu"])
        torch.cuda.set_rng_state(rng_state["cuda"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    print(f"[RESTORED] optimizer={type(optimizer).__name__} step={start} tensors={len(trainable)} lr={lr:.10g}", flush=True)
    phase = []
    for step in range(start + 1, args.target_step + 1):
        row = rows[step - SOURCE_STEP - 1]
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        inputs = [torch.tensor([row[key]], device="cuda", dtype=torch.long) for key in ("input_ids", "attention_mask", "labels")]
        loss, supervised = sft.compute_supervised_only_loss(model, *inputs)
        loss_value = float(loss.item())
        if not math.isfinite(loss_value):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss_value}")
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        del loss, inputs
        metrics = {
            **plan["training_rows"][step - SOURCE_STEP - 1],
            "loss": round(loss_value, 6), "grad_norm": round(norm, 6), "lr": lr,
            "tokens": row["seq_len"], "supervised_tokens": supervised,
            "step_seconds": round(time.perf_counter() - started, 3),
        }
        with (args.run_dir / "training_steps.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
        phase.append(metrics)
        print(f"[STEP] {step}/{args.target_step} rank={metrics['original_rank']} {row['task']} loss={loss_value:.5f} grad={norm:.4f} sec={metrics['step_seconds']}", flush=True)
        if step in MILESTONES:
            checkpoint = save(model, optimizer, step, args, {
                "plan_sha256": plan_sha, "source_step": start, "seed": SEED,
                "learning_rate": lr, "grad_accum": 1, "base_revision": sft.LOCKED_REVISION,
                "original_rank": metrics["original_rank"], "run_dir": str(args.run_dir),
            })
            atomic_json(args.run_dir / "latest_checkpoint.json", checkpoint)
            print(f"[SAVED] {json.dumps(checkpoint, ensure_ascii=False)}", flush=True)
        if step in EVAL_MILESTONES:
            continual_eval(model, evaluations, step, args.run_dir)

    result = {
        "status": "completed", "timestamp_utc": sft.utc_now(), "checkpoint": checkpoint,
        "start_step": start, "target_step": args.target_step, "steps_this_process": len(phase),
        "base_revision": sft.LOCKED_REVISION, "model_info": model_info, "plan_sha256": plan_sha,
        "learning_rate_policy": "constant at the saved step-60 optimizer learning rate", "learning_rate": lr,
        "initial_cuda_rng": "restored" if "rng.pt" in source_names else "reseeded; the original T058 checkpoint had no RNG state",
        "training_tokens_this_process": sum(row["tokens"] for row in phase),
        "supervised_tokens_this_process": sum(row["supervised_tokens"] for row in phase),
        "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "parameter_delta_from_process_start": sft.compute_param_delta(snapshot, model),
        "initial_t058_recorded_loss": report["quality"]["post_heldout_loss"],
        "evaluation_files": sorted(path.name for path in args.run_dir.glob("eval-step-*.json")),
    }
    atomic_json(args.run_dir / "result.json", result)


if __name__ == "__main__":
    main()

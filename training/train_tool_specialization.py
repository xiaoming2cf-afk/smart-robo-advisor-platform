#!/usr/bin/env python3
"""Resume step 120 on the registry-grounded, family-separated tool curriculum."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter, deque
from pathlib import Path

import real_gpu_sft as sft
from continue_t058 import (
    ORIGINAL_TRAIN, REPAIRED_TRAIN, atomic_json, ordered_v2, read_json, save, verify_manifest,
)

SOURCE_STEP = 120
SOURCE = sft.DEFAULT_ADAPTER_DIR.parent / "qwen35_4b_v2_sft_continue_s120" / "step-000120"
SOURCE_SHA = "050c70948427787c87e1b16c72d700bb502c29322a2dc444eb0a289ad4937b00"
SOURCE_MANIFEST_SHA = "b67c456a870767f1575d2d67641f4068eb9e7276dfb39572ed9d3c1b8e1cb85a"
STARTER_RUN = SOURCE.parents[3] / "运行记录" / "t058-v2-continue-s120"
MILESTONES = (144, 168, 192, 216)
EVAL_STEPS = (120, 168, 216)
SEED = 20261226
MAX_LENGTH = 3200
CASH, REDEMPTION, TRADE, STRESS = "cash", "redemption", "trade_cost", "stress"
PROFILES = {
    "balanced": {CASH: 5, REDEMPTION: 5, TRADE: 5, STRESS: 5},
    "cash-and-fees": {CASH: 6, REDEMPTION: 5, TRADE: 5, STRESS: 4},
    "cash-and-stress": {CASH: 7, REDEMPTION: 3, TRADE: 3, STRESS: 7},
}
ASSISTANT_SPAN = re.compile(r"<\|im_start\|>assistant\n(.*?<\|im_end\|>)", re.S)


def encode(row, tokenizer):
    messages = sft.normalize_messages(row["messages"])
    for message in messages:
        if any(marker in (message.get("content") or "") for marker in ("<|im_start|>", "<|im_end|>", "<tool_response>")):
            raise RuntimeError(f"A message contains an injected template delimiter in {row['sampleId']}")
    rendered = tokenizer.apply_chat_template(messages, tools=row.get("tools") or None, tokenize=False,
                                              add_generation_prompt=False, enable_thinking=False)
    spans = [match.span(1) for match in ASSISTANT_SPAN.finditer(rendered)]
    if len(spans) != sum(message["role"] == "assistant" for message in messages):
        raise RuntimeError(f"Unexpected number of assistant spans in {row['sampleId']}")
    tokens = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = tokens["input_ids"], tokens["offset_mapping"]
    labels = [token if end > start and any(a <= start and end <= b for a, b in spans) else -100
              for token, (start, end) in zip(ids, offsets, strict=True)]
    if len(ids) > MAX_LENGTH or not any(label != -100 for label in labels):
        raise RuntimeError(f"Unusable sequence {row['sampleId']}, length={len(ids)}")
    return {"sampleId": row["sampleId"], "task": row["task"], "input_ids": ids, "labels": labels,
            "attention_mask": [1] * len(ids), "seq_len": len(ids)}


def curriculum(train, profile, manifest):
    rng = random.Random(SEED)
    allowed = shuffled_groups(train, rng)
    historical, legacy_eval = ordered_v2(sft.load_dataset_jsonl(ORIGINAL_TRAIN))
    repaired = {row["original_sample_id"]: row for row in sft.load_dataset_jsonl(REPAIRED_TRAIN)}
    history = read_json(STARTER_RUN / "sample_plan.json")
    old_original_sha = sft.sha256_file(ORIGINAL_TRAIN)
    old_repaired_sha = sft.sha256_file(REPAIRED_TRAIN)
    if history["original_sha256"] != old_original_sha or history["repaired_sha256"] != old_repaired_sha:
        raise RuntimeError("Previous corpus checksums differ from the validated continuation")
    excludes = {row["sampleId"] for row in historical[:60]}
    excludes.update(row["original_sample_id"] for row in history["training_rows"])
    def repaired_view(row):
        return dict(row, sampleId=row["sample_id"], familyId=row["family_id"])
    legacy_items = [repaired_view(repaired[row["sampleId"]]) for row in legacy_eval]
    heldout_families = {row["familyId"] for row in legacy_eval}
    replay = [repaired_view(row) for row in repaired.values() if row["original_sample_id"] not in excludes and row["family_id"] not in heldout_families]
    rng.shuffle(replay)
    replay_tasks = sorted({row["task"] for row in replay})
    replay_by_task = {task: deque(row for row in replay if row["task"] == task) for task in replay_tasks}
    usage = Counter()
    families = set()
    selected = []
    for block in range(len(MILESTONES)):
        order = [task for task, count in PROFILES[profile].items() for _ in range(count)]
        rng.shuffle(order)
        batch = []
        for task in order:
            variants = ("direct", "clarification", "revision", "chain" if (task, "chain") in allowed else "direct")
            if (task, "no_payment") in allowed:
                variants += ("no_payment", "cancel_previous")
            variant = variants[usage[task] % len(variants)]
            usage[task] += 1
            candidates = allowed[task, variant]
            while candidates[0]["familyId"] in families:
                candidates.popleft()
            row = candidates.popleft()
            families.add(row["familyId"])
            batch.append(("specialization", row))
        for i in range(4):
            task = replay_tasks[(block * 4 + i) % len(replay_tasks)]
            candidates = replay_by_task[task]
            while candidates[0]["familyId"] in families:
                candidates.popleft()
            row = candidates.popleft()
            families.add(row["familyId"])
            batch.append(("retention", row))
        rng.shuffle(batch)
        selected.extend(batch)
    entries = [{"step": SOURCE_STEP + i, "sampleId": row["sampleId"], "familyId": row["familyId"],
                "task": row["task"], "variant": row["variant"], "track": track}
               for i, (track, row) in enumerate(selected, 1)]
    plan = {"source_step": SOURCE_STEP, "source_adapter_sha256": SOURCE_SHA, "source_manifest_sha256": SOURCE_MANIFEST_SHA,
            "corpora": manifest["files"], "original_train_sha256": old_original_sha, "repaired_train_sha256": old_repaired_sha,
            "profile": profile, "seed": SEED, "entries": entries, "legacy_holdout": [row["sampleId"] for row in legacy_items]}
    return plan, [row for _, row in selected], legacy_items


def shuffled_groups(rows, rng):
    keys = sorted({(row["task"], row["variant"]) for row in rows})
    grouped = {key: [] for key in keys}
    for row in rows:
        grouped[row["task"], row["variant"]].append(row)
    for group in grouped.values():
        rng.shuffle(group)
    return {key: deque(group) for key, group in grouped.items()}


def evaluate(model, data, step, run):
    path = run / f"loss-step-{step:06d}.json"
    if path.exists():
        return read_json(path)
    scores = {}
    for label, rows in data.items():
        print(f"[EVAL] step={step} split={label} cases={len(rows)}", flush=True)
        scores[label] = sft.evaluate_dev_loss(model, rows)
    result = {"step": step, "utc": sft.utc_now(), "metrics": scores}
    atomic_json(path, result)
    print(f"[EVAL] {json.dumps(result, ensure_ascii=False)}", flush=True)
    return result


def load_inputs(args):
    from transformers import AutoTokenizer

    manifest = read_json(args.data / "specialization_manifest.json")
    training_file = args.data / "specialization_train.jsonl"
    heldout_file = args.data / "specialization_dev.jsonl"
    for split, path in (("train", training_file), ("dev", heldout_file)):
        if sft.sha256_file(path) != manifest["files"][split]["sha256"]:
            raise RuntimeError(f"Unexpected data digest for {path}")
    training = sft.load_dataset_jsonl(training_file)
    heldout = sft.load_dataset_jsonl(heldout_file)
    plan, selected, replay_eval = curriculum(training, args.profile, manifest)
    if {row["familyId"] for row in selected} & {row["familyId"] for row in heldout + replay_eval}:
        raise RuntimeError("Curriculum and evaluation families overlap")
    tokenizer = AutoTokenizer.from_pretrained(str(sft.DEFAULT_BASE_MODEL_DIR), local_files_only=True, trust_remote_code=False)
    encoded = [encode(row, tokenizer) for row in selected]
    behavior_holdout = heldout[:12]
    sets = {"specialization": [encode(row, tokenizer) for row in heldout[12:]],
            "previous_repaired": [encode(row, tokenizer) for row in replay_eval]}
    plan["behavior_holdout_families"] = [row["familyId"] for row in behavior_holdout]
    path = args.run_dir / "plan.json"
    if path.exists() and read_json(path) != plan:
        raise RuntimeError("Run directory already contains a different sample plan")
    atomic_json(path, plan)
    plan_sha = sft.sha256_file(path)
    print(f"[PLAN] {len(encoded)} optimizer steps scheduled, max train length={max(row['seq_len'] for row in encoded)}, sha256={plan_sha}", flush=True)
    if args.preflight:
        lengths = [encode(row, tokenizer)["seq_len"] for row in training]
        single = next(row for row in training if row["variant"] == "direct")
        if encode(single, tokenizer)["labels"] != sft.encode_sample_assistant_masked(single, tokenizer, MAX_LENGTH)["labels"]:
            raise RuntimeError("Single-turn masking differs from the existing SFT implementation")
        atomic_json(args.run_dir / "preflight.json", {"all_train_rows_encoded": len(lengths), "max_full_train_seq_len": max(lengths),
                   "loss_heldout_rows_encoded": len(sets["specialization"]), "behavior_heldout_families": len(behavior_holdout),
                   "heldout_old_repaired_rows_encoded": len(replay_eval), "plan_sha256": plan_sha})
    return plan, plan_sha, encoded, sets


def train(args, plan, plan_sha, rows, sets):
    import torch

    source_names = verify_manifest(args.resume_from)
    state = read_json(args.resume_from / "trainer_state.json")
    start = int(state["global_step"])
    if not SOURCE_STEP <= start < args.target_step or "rng.pt" not in source_names:
        raise RuntimeError(f"Invalid resume checkpoint for requested target: {args.resume_from}")
    if start == SOURCE_STEP:
        if (sft.sha256_file(args.resume_from / "adapter_manifest.sha256") != SOURCE_MANIFEST_SHA
                or sft.sha256_file(args.resume_from / "adapter_model.safetensors") != SOURCE_SHA):
            raise RuntimeError("The requested step-120 source does not match the audited checkpoint")
    elif state.get("plan_sha256") != plan_sha:
        raise RuntimeError("Checkpoint plan is different from this run plan")

    print(f"[LOAD] pid={os.getpid()}, restoring adapter and optimizer at step {start}", flush=True)
    model, _, info = sft.load_qwen35_qlora(sft.DEFAULT_BASE_MODEL_DIR, load_adapter_path=args.resume_from)
    if not info["fla_triton_patch"]["enabled"]:
        raise RuntimeError(f"Triton backend unavailable: {info['fla_triton_patch']}")
    snapshot = sft.snapshot_trainable_params(model)
    optimizer = sft.build_optimizer(model, lr=1e-5)
    optimizer.load_state_dict(torch.load(args.resume_from / "optimizer.pt", map_location="cpu", weights_only=True))
    trainable = [p for p in model.parameters() if p.requires_grad]
    if len(optimizer.state) != len(trainable) or {int(item["step"]) for item in optimizer.state.values()} != {start}:
        raise RuntimeError("Optimizer state coverage or counter is inconsistent with the resume checkpoint")
    rng = torch.load(args.resume_from / "rng.pt", map_location="cpu", weights_only=True)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    baseline = evaluate(model, sets, SOURCE_STEP, args.run_dir) if start == SOURCE_STEP else read_json(args.run_dir / "loss-step-000120.json")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    print(f"[RESTORED] optimizer={type(optimizer).__name__} state_tensors={len(optimizer.state)} cursor={start} rng=cpu,cuda", flush=True)

    log = args.run_dir / "steps.jsonl"
    checkpoint = None
    stopped = None
    for step in range(start + 1, args.target_step + 1):
        index = step - SOURCE_STEP - 1
        row = rows[index]
        tick = time.perf_counter()
        phase_steps = max(MILESTONES) - SOURCE_STEP
        lr = 1e-5 + 1.5e-5 * ((index + 1) / 8 if index < 8 else (phase_steps - index) / (phase_steps - 8))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        inputs = [torch.tensor([row[key]], device="cuda", dtype=torch.long) for key in ("input_ids", "attention_mask", "labels")]
        loss, supervised = sft.compute_supervised_only_loss(model, *inputs)
        value = float(loss.item())
        if not math.isfinite(value):
            raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        del loss, inputs
        item = {**plan["entries"][index], "loss": round(value, 6), "grad_norm": round(gradient, 6), "lr": lr,
                "sequence_tokens": row["seq_len"], "supervised_tokens": supervised, "seconds": round(time.perf_counter()-tick, 3)}
        with log.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"[STEP] {step}/{args.target_step} {item['track']} {item['task']} {item['variant']} loss={value:.5f} seconds={item['seconds']}", flush=True)
        if step in MILESTONES:
            checkpoint = save(model, optimizer, step, args, {"plan_sha256": plan_sha, "source_step": start,
                              "base_revision": sft.LOCKED_REVISION, "learning_rate": lr, "profile": args.profile})
            atomic_json(args.run_dir / "latest_checkpoint.json", checkpoint)
            print(f"[SAVED] {json.dumps(checkpoint, ensure_ascii=False)}", flush=True)
        if step in EVAL_STEPS:
            result = evaluate(model, sets, step, args.run_dir)
            anchor = baseline["metrics"]["previous_repaired"]["mean_loss"]
            retention = result["metrics"]["previous_repaired"]["mean_loss"]
            if step < args.target_step and retention - anchor > max(0.035, anchor * 0.5):
                stopped = {"step": step, "reason": "previous_repaired_loss_increased", "baseline": anchor, "observed": retention}
                break
    result = {"status": "completed" if stopped is None else "early_stopped", "final_checkpoint": checkpoint,
              "early_stop": stopped, "optimizer_steps_this_process": step - start, "start_step": start,
              "last_step": step, "requested_target_step": args.target_step, "plan_sha256": plan_sha,
              "peak_gpu_allocated_mib": round(torch.cuda.max_memory_allocated()/2**20, 1),
              "parameter_delta_from_process_start": sft.compute_param_delta(snapshot, model),
              "eval_files": sorted(path.name for path in args.run_dir.glob("loss-step-*.json"))}
    atomic_json(args.run_dir / "training_result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, default=SOURCE)
    parser.add_argument("--profile", choices=PROFILES, default="cash-and-fees")
    parser.add_argument("--target-step", choices=MILESTONES, type=int, default=216)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if not args.preflight:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(args)
    if not args.preflight:
        train(args, *inputs)


if __name__ == "__main__":
    main()

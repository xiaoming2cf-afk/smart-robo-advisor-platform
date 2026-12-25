"""Resume either audited start on the same frozen second-round optimization plan."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import real_gpu_sft as sft
from continue_t058 import atomic_json, read_json, save, verify_manifest
from train_tool_specialization import SOURCE, SOURCE_SHA, SOURCE_MANIFEST_SHA, encode, evaluate

SOURCES = {
    120: (SOURCE, SOURCE_SHA, SOURCE_MANIFEST_SHA),
    220: (
        SOURCE.parent.parent / "qwen35_4b_agent_capabilities" / "step-000220",
        "5e4ed797048d904960afeab7966bc365428347f75982caf12de5092b3c020f3d",
        "b38396eeba7def04bf106748176ce67511890189291bb803af444fa05033eee9",
    ),
}


def prepare(data):
    from transformers import AutoTokenizer

    plan_path = data / "plan.json"
    plan = read_json(plan_path)
    digest = sft.sha256_file(plan_path)
    assert sft.sha256_file(data / "ordered_train.jsonl") == plan["ordered_train_sha256"]
    assert sft.sha256_file(data / "legacy_dev.jsonl") == plan["legacy_dev_sha256"]
    rows = sft.load_dataset_jsonl(data / "ordered_train.jsonl")
    assert [r["sampleId"] for r in rows] == [e["sampleId"] for e in plan["entries"]]
    assert len(rows) == 100
    tok = AutoTokenizer.from_pretrained(
        str(sft.DEFAULT_BASE_MODEL_DIR), local_files_only=True, trust_remote_code=False
    )
    encoded = [encode(row, tok) for row in rows]
    legacy = [encode(row, tok) for row in sft.load_dataset_jsonl(data / "legacy_dev.jsonl")]
    report = {
        "plan_sha256": digest,
        "max_train_sequence_tokens": max(r["seq_len"] for r in encoded),
        "sequence_tokens": sum(r["seq_len"] for r in encoded),
        "supervised_tokens": sum(sum(i != -100 for i in r["labels"]) for r in encoded),
        "tracks": dict(Counter(e["track"] for e in plan["entries"])),
        "legacy_rows": len(legacy),
    }
    print(f"[PLAN] {json.dumps(report,ensure_ascii=False)}", flush=True)
    return plan, digest, encoded, legacy, report


def train(args, plan, digest, rows, legacy, report):
    import torch

    origin, sha, manifest_sha = SOURCES[args.source]
    assert sft.sha256_file(origin / "adapter_model.safetensors") == sha
    assert sft.sha256_file(origin / "adapter_manifest.sha256") == manifest_sha
    checkpoint_root = args.run_dir / "checkpoints"
    checkpoint_root.mkdir(exist_ok=True)
    args.output_dir = checkpoint_root
    resume = args.resume_from
    if resume is None:
        checkpoints = sorted(checkpoint_root.glob("step-*"))
        resume = checkpoints[-1] if checkpoints else origin
    names = verify_manifest(resume)
    state = read_json(resume / "trainer_state.json")
    start = int(state["global_step"])
    target = args.source + 100
    if start == args.source:
        assert resume == origin
    else:
        assert state["plan_sha256"] == digest and state["origin_step"] == args.source
    assert args.source <= start <= target and "rng.pt" in names
    if start == target and (args.run_dir / "training_result.json").exists():
        print(f"[ALREADY COMPLETE] {resume}", flush=True)
        return
    print(
        f"[LOAD] pid={os.getpid()} source_step={args.source} resume_step={start} target={target}", flush=True
    )
    model, _, info = sft.load_qwen35_qlora(sft.DEFAULT_BASE_MODEL_DIR, load_adapter_path=resume)
    assert info["fla_triton_patch"]["enabled"]
    snapshot = sft.snapshot_trainable_params(model)
    optimizer = sft.build_optimizer(model, lr=1e-5)
    optimizer.load_state_dict(torch.load(resume / "optimizer.pt", map_location="cpu", weights_only=True))
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(optimizer.state) == len(trainable) and {int(v["step"]) for v in optimizer.state.values()} == {
        start
    }
    rng = torch.load(resume / "rng.pt", map_location="cpu", weights_only=True)
    atomic_json(
        args.run_dir / "restore-state.json",
        {
            "source": str(origin),
            "resume": str(resume),
            "start_step": start,
            "origin_step": args.source,
            "source_adapter_sha256": sha,
            "source_manifest_sha256": manifest_sha,
            "optimizer_states": len(optimizer.state),
            "optimizer_step": start,
            "rng_cpu_cuda_restored": True,
            "resume_rng_sha256": sft.sha256_file(resume / "rng.pt"),
            "plan_sha256": digest,
            "preflight": report,
        },
    )
    if start == args.source:
        evaluate(model, {"previous_repaired": legacy}, start, args.run_dir)
    torch.set_rng_state(rng["cpu"])
    torch.cuda.set_rng_state(rng["cuda"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.train()
    print(f"[RESTORED] optimizer={len(optimizer.state)} states step={start} RNG CPU/CUDA", flush=True)

    # A retried process may have uncommitted step log entries after the latest durable checkpoint.
    log = args.run_dir / "steps.jsonl"
    if log.exists():
        history = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        committed = [entry for entry in history if entry["global_step"] <= start]
        log.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in committed), encoding="utf-8")
        assert [r["global_step"] for r in committed] == list(range(args.source + 1, start + 1))
    elif start != args.source:
        raise RuntimeError(
            "A continuation checkpoint without its committed optimization log cannot be audited."
        )
    checkpoint = None
    start_time = time.perf_counter()
    for step in range(start + 1, target + 1):
        update = step - args.source
        index = update - 1
        row = rows[index]
        tick = time.perf_counter()
        lr = 1e-5 + 5e-6 * update / 8 if update <= 8 else 8e-6 + 7e-6 * (101 - update) / 92
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        inputs = [
            torch.tensor([row[k]], device="cuda", dtype=torch.long)
            for k in ("input_ids", "attention_mask", "labels")
        ]
        loss, count = sft.compute_supervised_only_loss(model, *inputs)
        value = float(loss.item())
        assert math.isfinite(value)
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        del loss, inputs
        record = {
            **plan["entries"][index],
            "global_step": step,
            "loss": round(value, 6),
            "grad_norm": round(norm, 6),
            "lr": lr,
            "sequence_tokens": row["seq_len"],
            "supervised_tokens": count,
            "seconds": round(time.perf_counter() - tick, 3),
        }
        with log.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(
            f"[STEP] {step}/{target} update={update} {record['track']} {record['task']} loss={value:.5f} sec={record['seconds']}",
            flush=True,
        )
        if update % 25 == 0:
            checkpoint = save(
                model,
                optimizer,
                step,
                args,
                {
                    "plan_sha256": digest,
                    "origin_step": args.source,
                    "source_step": start,
                    "base_revision": sft.LOCKED_REVISION,
                    "learning_rate": lr,
                    "shared_curriculum_round2": True,
                },
            )
            atomic_json(args.run_dir / "latest_checkpoint.json", checkpoint)
            print(f"[SAVED] {json.dumps(checkpoint,ensure_ascii=False)}", flush=True)
    if checkpoint is None:
        checkpoint = read_json(args.run_dir / "latest_checkpoint.json")
    assert {int(v["step"]) for v in optimizer.state.values()} == {target}
    evaluate(model, {"previous_repaired": legacy}, target, args.run_dir)
    result = {
        "status": "completed",
        "source_step": args.source,
        "resume_step": start,
        "last_step": target,
        "optimizer_steps": 100,
        "optimizer_steps_this_process": target - start,
        "final_optimizer_state_count": len(optimizer.state),
        "final_checkpoint": checkpoint,
        "plan_sha256": digest,
        "program_elapsed_seconds": round(time.perf_counter() - start_time, 2),
        "peak_gpu_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "parameter_delta_from_process_start": sft.compute_param_delta(snapshot, model),
    }
    atomic_json(args.run_dir / "training_result.json", result)
    print(f"[DONE] {json.dumps(result,ensure_ascii=False)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--source", type=int, choices=SOURCES, required=True)
    p.add_argument("--resume-from", type=Path)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    a.run_dir.mkdir(parents=True, exist_ok=True)
    payload = prepare(a.data)
    atomic_json(a.run_dir / "preflight.json", payload[-1])
    if not a.prepare:
        train(a, *payload)


if __name__ == "__main__":
    main()

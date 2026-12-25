"""Correct Qwen inference-prefix alignment on the frozen second-round optimization plan."""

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
from train_tool_specialization import SOURCE, SOURCE_SHA, SOURCE_MANIFEST_SHA, MAX_LENGTH, ASSISTANT_SPAN, encode, evaluate

SOURCE_STEP = 120
TARGET_STEP = 220
EOS = "<|im_end|>"
THINK = "<think>\n\n</think>\n\n"


def token_ids(tokenizer, text):
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def corrected_encode(row, tokenizer):
    original = encode(row, tokenizer)
    original_supervised = [x for x in original["labels"] if x != -100]
    eos_id = token_ids(tokenizer, EOS)
    assert len(eos_id) == 1
    messages = sft.normalize_messages(row["messages"])
    rendered = tokenizer.apply_chat_template(
        messages, tools=row.get("tools") or None, tokenize=False,
        add_generation_prompt=False, enable_thinking=False,
    )
    old_spans = [match.group(1) for match in ASSISTANT_SPAN.finditer(rendered)]
    old_targets = []
    old_think = 0
    for span in old_spans:
        ids = token_ids(tokenizer, span)
        if span.startswith(THINK):
            think_ids = token_ids(tokenizer, THINK)
            assert ids[:len(think_ids)] == think_ids
            old_think += len(think_ids)
            ids = ids[len(think_ids):]
        assert ids[-1:] == eos_id
        old_targets.append(ids)
    assert sum(len(ids) for ids in old_targets) + old_think == len(original_supervised)
    old_body = sum(len(ids) - 1 for ids in old_targets)
    old_masked_prefix = original["seq_len"] - len(original_supervised)
    if row.get("tools"):
        report = {
            "sampleId": row["sampleId"],
            "encoding": "unchanged_tool_replay",
            "original_sequence_tokens": original["seq_len"],
            "new_sequence_tokens": original["seq_len"],
            "original_supervised_tokens": len(original_supervised),
            "new_supervised_tokens": len(original_supervised),
            "original_body_tokens": old_body,
            "new_body_tokens": old_body,
            "original_masked_prefix_tokens": old_masked_prefix,
            "new_masked_prefix_tokens": old_masked_prefix,
            "original_supervised_think_tokens": old_think,
            "new_supervised_think_tokens": old_think,
            "original_eos_tokens": original_supervised.count(eos_id[0]),
            "new_eos_tokens": original_supervised.count(eos_id[0]),
            "mask_consistent": True,
            "unchanged": True,
        }
        return [original], report

    turns = []
    details = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        assert index and messages[index - 1]["role"] == "user"
        assert not message.get("tool_calls")
        body = message["content"]
        assert isinstance(body, str) and body and not any(x in body for x in ("<think>", "</think>", EOS))
        history = messages[:index]
        template_args = dict(add_generation_prompt=True, enable_thinking=False)
        prefix = tokenizer.apply_chat_template(history, tokenize=False, **template_args)
        generation_tokens = tokenizer.apply_chat_template(history, tokenize=True, **template_args)
        prefix_ids = token_ids(tokenizer, prefix)
        if isinstance(generation_tokens, dict) or hasattr(generation_tokens, "input_ids"):
            generation_tokens = generation_tokens["input_ids"]
        assert prefix_ids == generation_tokens and prefix.endswith(THINK), (type(generation_tokens), repr(prefix[-80:]), prefix_ids[-10:], generation_tokens[-10:])
        ids = token_ids(tokenizer, prefix + body + EOS)
        body_ids = token_ids(tokenizer, body)
        assert ids == prefix_ids + body_ids + eos_id, row["sampleId"]
        assert body_ids + eos_id == old_targets[len(turns)], row["sampleId"]
        labels = [-100] * len(prefix_ids) + body_ids + eos_id
        assert len(ids) <= MAX_LENGTH and labels[-1] == eos_id[0]
        assert all(x == -100 for x in labels[:len(prefix_ids)])
        assert ids[len(prefix_ids):] == labels[len(prefix_ids):]
        turns.append({"sampleId": row["sampleId"], "task": row["task"],
                      "input_ids": ids, "labels": labels,
                      "attention_mask": [1] * len(ids), "seq_len": len(ids)})
        details.append({"turn": len(turns), "generation_prefix_tokens": len(prefix_ids),
                        "new_masked_think_tokens": len(token_ids(tokenizer, THINK)),
                        "original_body_tokens": len(old_targets[len(turns)-1]) - 1,
                        "new_body_tokens": len(body_ids), "new_eos_tokens": 1,
                        "generation_prefix_matches": True, "mask_consistent": True})
    assert turns
    body_count = sum(d["new_body_tokens"] for d in details)
    eos_count = len(turns)
    original_eos = original_supervised.count(eos_id[0])
    assert original_eos == eos_count
    new_count = body_count + eos_count
    report = {"sampleId": row["sampleId"], "encoding": "per_turn_inference_prefix",
              "original_sequence_tokens": original["seq_len"],
              "new_sequence_tokens": sum(t["seq_len"] for t in turns),
              "original_supervised_tokens": len(original_supervised),
              "new_supervised_tokens": new_count,
              "original_body_tokens": old_body, "new_body_tokens": body_count,
              "original_masked_prefix_tokens": original["seq_len"] - len(original_supervised),
              "new_masked_prefix_tokens": sum(d["generation_prefix_tokens"] for d in details),
              "original_supervised_think_tokens": old_think,
              "new_supervised_think_tokens": 0,
              "original_eos_tokens": original_eos, "new_eos_tokens": eos_count,
              "mask_consistent": True, "turns": details}
    assert old_body == body_count
    assert old_think + new_count == len(original_supervised)
    return turns, report


def prepare(data, encoding_dir):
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
    prepared = [corrected_encode(row, tok) for row in rows]
    encoded, audits = map(list, zip(*prepared))
    legacy = [encode(row, tok) for row in sft.load_dataset_jsonl(data / "legacy_dev.jsonl")]
    counts = Counter(a["encoding"] for a in audits)
    assert counts == {"per_turn_inference_prefix": 80, "unchanged_tool_replay": 20}
    report = {
        "plan_sha256": digest,
        "ordered_train_sha256": plan["ordered_train_sha256"],
        "encoding_counts": dict(counts),
        "max_train_sequence_tokens": max(t["seq_len"] for r in encoded for t in r),
        "sequence_tokens": sum(t["seq_len"] for r in encoded for t in r),
        "supervised_tokens": sum(sum(i != -100 for i in t["labels"]) for r in encoded for t in r),
        "tracks": dict(Counter(e["track"] for e in plan["entries"])),
        "legacy_rows": len(legacy),
        "optimizer_updates": len(encoded),
        "token_totals": {
            key: sum(a[key] for a in audits)
            for key in audits[0] if key.startswith(("original_", "new_")) and key.endswith("_tokens")
        },
        "per_turn_forward_backward": True,
        "mask_consistent": all(a["mask_consistent"] for a in audits),
    }
    atomic_json(encoding_dir / "encoding_audit.json", audits)
    report["encoding_audit_sha256"] = sft.sha256_file(encoding_dir / "encoding_audit.json")
    atomic_json(encoding_dir / "preflight.json", report)
    print(f"[PLAN] {json.dumps(report,ensure_ascii=False)}", flush=True)
    return plan, digest, encoded, legacy, report


def train(args, plan, digest, rows, legacy, report):
    import torch

    origin, sha, manifest_sha = SOURCE, SOURCE_SHA, SOURCE_MANIFEST_SHA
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
    target = TARGET_STEP
    if start == args.source:
        assert resume == origin
    else:
        assert state["plan_sha256"] == digest and state["origin_step"] == args.source
        assert state["encoding_audit_sha256"] == report["encoding_audit_sha256"]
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
    if start > args.source:
        checkpoint = {
            "save_dir": str(resume),
            "global_step": start,
            "adapter_safetensors_sha256": sft.sha256_file(resume / "adapter_model.safetensors"),
            "manifest_sha256": sft.sha256_file(resume / "adapter_manifest.sha256"),
        }
        atomic_json(args.run_dir / "latest_checkpoint.json", checkpoint)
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
        count = sum(sum(label != -100 for label in turn["labels"]) for turn in row)
        value = 0.0
        for turn in row:
            inputs = [
                torch.tensor([turn[k]], device="cuda", dtype=torch.long)
                for k in ("input_ids", "attention_mask", "labels")
            ]
            loss, turn_count = sft.compute_supervised_only_loss(model, *inputs)
            turn_value = float(loss.item())
            assert math.isfinite(turn_value)
            assert turn_count == sum(label != -100 for label in turn["labels"])
            weight = turn_count / count
            value += turn_value * weight
            (loss * weight).backward()
            del loss, inputs
        norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        record = {
            **plan["entries"][index],
            "global_step": step,
            "loss": round(value, 6),
            "grad_norm": round(norm, 6),
            "lr": lr,
            "sequence_tokens": sum(turn["seq_len"] for turn in row),
            "forward_backward_turns": len(row),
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
                    "encoding_audit_sha256": report["encoding_audit_sha256"],
                },
            )
            atomic_json(args.run_dir / "latest_checkpoint.json", checkpoint)
            atomic_json(args.run_dir / f"progress-step-{step:06d}.json", {
                "global_step": step,
                "checkpoint": checkpoint,
                "optimizer_state_count": len(optimizer.state),
                "parameter_delta_from_process_start": sft.compute_param_delta(snapshot, model),
                "encoding_audit_sha256": report["encoding_audit_sha256"],
            })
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
        "encoding_audit_sha256": report["encoding_audit_sha256"],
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
    p.add_argument("--encoding-dir", type=Path, required=True)
    p.add_argument("--resume-from", type=Path)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    a.source = SOURCE_STEP
    a.run_dir.mkdir(parents=True, exist_ok=True)
    a.encoding_dir.mkdir(parents=True, exist_ok=True)
    payload = prepare(a.data, a.encoding_dir)
    atomic_json(a.run_dir / "preflight.json", payload[-1])
    if not a.prepare:
        train(a, *payload)


if __name__ == "__main__":
    main()

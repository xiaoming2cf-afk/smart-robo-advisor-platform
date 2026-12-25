"""Four-arm, same-engine comparison after both independent 100-step continuations complete."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import real_gpu_sft as sft
from continue_t058 import atomic_json, read_json, verify_manifest
from train_tool_specialization import encode
from train_agent_capabilities_round2 import SOURCES
from compare_tool_specialization import generate

ARMS = ("source120", "from120plus100", "source220", "from220plus100")
HOLDOUT_HASHES = {
    "behavior.jsonl": "e30aadf304c01e869d61fe6e2d5ddf75fc0e8112d886d22f79c2b73ee19f8e8b",
    "validation.jsonl": "4899b2c945b7663abeb03b88481a3d8a4fefd066731385859ff8781a8c7f2476",
}


def execute(model, tok, cases, budget):
    histories = [[row["messages"][0]] for row in cases]
    outputs = [[] for _ in cases]
    for turn_no in range(max(len(row["evaluation_turns"]) for row in cases)):
        active = [i for i, row in enumerate(cases) if turn_no < len(row["evaluation_turns"])]
        prompts = []
        for i in active:
            turn = cases[i]["evaluation_turns"][turn_no]
            histories[i].append({"role": "user", "content": turn["prompt"]})
            prompts.append(
                tok.apply_chat_template(
                    histories[i], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        tick = time.perf_counter()
        answers = generate(model, tok, prompts, budget)
        elapsed = round(time.perf_counter() - tick, 3)
        for i, answer in zip(active, answers, strict=True):
            histories[i].append({"role": "assistant", "content": answer["raw"]})
            outputs[i].append(
                {
                    **answer,
                    "new_tokens": answer["tokens"],
                    "batch_elapsed_seconds": elapsed,
                    "active_batch_size": len(active),
                    "turn": turn_no + 1,
                }
            )
    return [{"turns": turns} for turns in outputs]


def checkpoint_paths(run):
    paths = {}
    for step in (120, 220):
        paths[f"source{step}"] = SOURCES[step][0]
        arm = run / f"arm-s{step}"
        result = read_json(arm / "training_result.json")
        assert (
            result["status"] == "completed"
            and result["optimizer_steps"] == 100
            and result["last_step"] == step + 100
        )
        checkpoint = Path(result["final_checkpoint"]["save_dir"])
        assert (
            sft.sha256_file(checkpoint / "adapter_model.safetensors")
            == result["final_checkpoint"]["adapter_safetensors_sha256"]
        )
        paths[f"from{step}plus100"] = checkpoint
    for arm, path in paths.items():
        verify_manifest(path)
        if arm.startswith("source"):
            step = int(arm.removeprefix("source"))
            assert sft.sha256_file(path / "adapter_model.safetensors") == SOURCES[step][1]
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    paths = checkpoint_paths(args.run)
    holdout = args.run / "holdout_v3"
    manifest = read_json(holdout / "manifest.json")
    assert manifest["status"] == "frozen"
    for fname, expected in HOLDOUT_HASHES.items():
        assert manifest["files"][fname]["sha256"] == expected == sft.sha256_file(holdout / fname)
    cases = sft.load_dataset_jsonl(holdout / "behavior.jsonl")
    validation = sft.load_dataset_jsonl(holdout / "validation.jsonl")
    legacy = sft.load_dataset_jsonl(args.run / "data" / "legacy_dev.jsonl")
    for fname, rows in (("behavior.jsonl", cases), ("validation.jsonl", validation)):
        counts = manifest["files"][fname]
        assert (
            len(rows) == counts["families"]
            and sum(len(r["evaluation_turns"]) for r in rows) == counts["turns"]
        )
    destination = args.run / "four_arm_comparison.json"
    protocol = {
        "engine": "same local Qwen3.5-4B NF4 double quant BF16 HF/Peft",
        "decoding": "greedy",
        "max_new_tokens": args.budget,
        "batch_size": args.batch_size,
        "tools_available": False,
        "previous_answers_live": True,
        "behavior_score": "independent anonymized semantic review pending, no automatic rubric configured",
        "loss": "assistant-only token-weighted cross entropy over gold dialogues",
        "holdout_path": str(holdout),
        "loss_sets": ["independent_validation", "legacy_dev"],
    }
    adapter_digests = {arm: sft.sha256_file(paths[arm] / "adapter_model.safetensors") for arm in ARMS}
    loss_plan = read_json(args.run / "data" / "plan.json")
    assert loss_plan["legacy_dev_sha256"] == sft.sha256_file(args.run / "data" / "legacy_dev.jsonl")
    if destination.exists():
        report = read_json(destination)
        assert (
            report["protocol"] == protocol
            and report["adapter_digests"] == adapter_digests
            and report["holdout_hashes"] == HOLDOUT_HASHES
        )
        if report["status"] == "complete":
            return
    else:
        report = {
            "status": "running",
            "protocol": protocol,
            "manifest_sha256": sft.sha256_file(holdout / "manifest.json"),
            "holdout_hashes": HOLDOUT_HASHES,
            "legacy_dev_sha256": loss_plan["legacy_dev_sha256"],
            "adapter_digests": adapter_digests,
            "cases": [{k: r[k] for k in ("sampleId", "task", "role")} for r in cases],
            "losses": {},
            "results": {},
        }
        atomic_json(destination, report)
    from peft import PeftModel
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    print(f"[LOAD] {sft.maybe_enable_fla_triton_kernel()}", flush=True)
    tok = AutoTokenizer.from_pretrained(
        str(sft.DEFAULT_BASE_MODEL_DIR), local_files_only=True, trust_remote_code=False
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    sets = {
        "independent_validation": [encode(r, tok) for r in validation],
        "legacy_dev": [encode(r, tok) for r in legacy],
    }
    tok.padding_side = "left"
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(sft.DEFAULT_BASE_MODEL_DIR),
        quantization_config=quant,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(model, str(paths[ARMS[0]]), adapter_name=ARMS[0], is_trainable=False)
    for arm in ARMS[1:]:
        model.load_adapter(str(paths[arm]), adapter_name=arm, is_trainable=False)
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    for arm in ARMS:
        model.set_adapter(arm)
        for label, rows in sets.items():
            metrics = report["losses"].setdefault(arm, {})
            if label not in metrics:
                metrics[label] = sft.evaluate_dev_loss(model, rows)
                atomic_json(destination, report)
                print(f"[LOSS] {arm} {label} {metrics[label]}", flush=True)
    model.eval()
    model.config.use_cache = True
    model.config.text_config.use_cache = True
    for offset in range(0, len(cases), args.batch_size):
        batch = cases[offset : offset + args.batch_size]
        for arm in ARMS:
            if all(arm in report["results"].get(r["sampleId"], {}) for r in batch):
                continue
            model.set_adapter(arm)
            model.eval()
            results = execute(model, tok, batch, args.budget)
            for row, result in zip(batch, results, strict=True):
                report["results"].setdefault(row["sampleId"], {})[arm] = result
                print(f"[CASE] {arm} {row['sampleId']} {len(result['turns'])} turn(s)", flush=True)
            atomic_json(destination, report)
    report["status"] = "complete"
    report["summary"] = {}
    assert len(report["results"]) == len(cases)
    for arm in ARMS:
        all_turns = [t for row in cases for t in report["results"][row["sampleId"]][arm]["turns"]]
        assert len(all_turns) == manifest["files"]["behavior.jsonl"]["turns"]
        # Batch wall times are counted once for each actual batch/turn, not duplicated over families.
        batch_seconds = 0.0
        for offset in range(0, len(cases), args.batch_size):
            batch = cases[offset : offset + args.batch_size]
            for turn_index in range(max(len(row["evaluation_turns"]) for row in batch)):
                first = next(row for row in batch if turn_index < len(row["evaluation_turns"]))
                batch_seconds += report["results"][first["sampleId"]][arm]["turns"][turn_index][
                    "batch_elapsed_seconds"
                ]
        report["summary"][arm] = {
            "families": len(cases),
            "turns": len(all_turns),
            "eos_turns": sum(t["eos"] for t in all_turns),
            "generated_tokens": sum(t["tokens"] for t in all_turns),
            "generation_batch_seconds": round(batch_seconds, 3),
        }
    atomic_json(destination, report)
    print(f"[DONE] {json.dumps(report['summary'],ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()

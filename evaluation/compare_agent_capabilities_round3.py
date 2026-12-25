"""Factorized Qwen prompt, training-template and held-out behavior comparisons.

Use the same NF4 model, greedy decoder, batch boundaries and live history as round 2.
Only the literal system prompt + each user turn enter generation. No rubric, task
label, gold assistant turn or previous variant answer is passed to the model.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from compare_agent_capabilities_round2 import HOLDOUT_HASHES, checkpoint_paths, execute, sft
from continue_t058 import atomic_json, read_json, verify_manifest

HISTORY = "3d14a410416ba0eb4ab11f1bc29f77a37a06af4d4a5aa412602e8626ea4367d3"
FRESH = "4493a88839705fdef02e3e0b12dad26a2b1a7995d923af3d758a95b605c0335f"
CLAIM = "款项与费用已由程序核算。"
NEUTRAL = "仅在输入明确提供核算回执时，才能说明程序已经核算。"
SHORT = "每轮用简短中文给结论、依据及下一步。"
COMPLETE = (
    "用中文逐项回答本轮需要作出的决定，说明每项依据、缺失信息和下一步由谁核实什么。"
    "条件有变化时，说明撤回什么和哪些判断继续有效。不要为了简短而漏掉问题。"
)
BATCH = 4
BUDGET = 128


def digest_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def checked_cases(rows, variant):
    result = []
    for row in rows:
        system = row["messages"][0]
        if system["role"] != "system":
            raise ValueError("missing system message")
        text = system["content"]
        for kind, before, after in (("receipt", CLAIM, NEUTRAL), ("coverage", SHORT, COMPLETE)):
            if variant == kind:
                if text.count(before) != 1:
                    raise ValueError(f"controlled clause missing: {before}")
                text = text.replace(before, after)
        if variant not in {"original", "receipt", "coverage"}:
            raise ValueError(variant)
        result.append(
            {
                "sampleId": row["sampleId"],
                "messages": [{"role": "system", "content": text}],
                "evaluation_turns": [{"prompt": t["prompt"]} for t in row["evaluation_turns"]],
            }
        )
    return result


def plan(args):
    root = args.previous
    case_path = (args.run / "fresh" if args.study == "fresh" else root / "holdout_v3") / "behavior.jsonl"
    manifest = read_json(case_path.parent / "manifest.json")
    digest = sft.sha256_file(case_path)
    expected = (
        manifest["behavior_sha256"]
        if args.study == "fresh"
        else manifest["files"]["behavior.jsonl"]["sha256"]
    )
    if manifest["status"] != "frozen" or digest != expected:
        raise ValueError("unfrozen cases or changed file")
    if digest != (FRESH if args.study == "fresh" else HOLDOUT_HASHES["behavior.jsonl"]):
        raise ValueError("holdout changed")
    cases = sft.load_dataset_jsonl(case_path)
    ids = [r["sampleId"] for r in cases]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("missing or duplicate question family")
    paths = checkpoint_paths(root)
    history = root / "four_arm_comparison.json"
    if sft.sha256_file(history) != HISTORY:
        raise ValueError("round 2 outputs changed")
    prev = read_json(history)
    if not (
        prev["status"] == "complete"
        and prev["protocol"]["max_new_tokens"] == BUDGET
        and prev["protocol"]["batch_size"] == BATCH
        and prev["protocol"]["previous_answers_live"]
        and not prev["protocol"]["tools_available"]
        and prev["protocol"]["decoding"] == "greedy"
        and prev["holdout_hashes"]["behavior.jsonl"] == HOLDOUT_HASHES["behavior.jsonl"]
    ):
        raise ValueError("incompatible baseline")
    paths = {k: paths[k] for k in ("source120", "from120plus100", "from220plus100")}
    for key, folder in paths.items():
        if prev["adapter_digests"][key] != sft.sha256_file(folder / "adapter_model.safetensors"):
            raise ValueError("different starting weights")
    if args.study == "prompts":
        arms = [
            (key, clause)
            for clause in ("original", "receipt", "coverage")
            for key in ("source120", "from220plus100")
        ]
    else:
        result = read_json(args.run / "corrected-s120" / "training_result.json")
        corrected = args.run / "corrected-s120" / "checkpoints" / "step-000220"
        verify_manifest(corrected)
        if (
            result["status"] != "completed"
            or result["last_step"] != 220
            or (
                result["final_checkpoint"]["adapter_safetensors_sha256"]
                != sft.sha256_file(corrected / "adapter_model.safetensors")
            )
        ):
            raise ValueError("incomplete corrected training run")
        paths["corrected"] = corrected
        arms = [(key, "original") for key in ("source120", "from120plus100", "corrected", "base")]
    arms = {key + "_" + clause: (key, clause) for key, clause in arms}
    initial = {sid: {} for sid in ids}
    protocol = {
        "study": args.study,
        "base": sft.LOCKED_REVISION,
        "engine": prev["protocol"]["engine"],
        "decoding": "greedy",
        "batch_size": BATCH,
        "max_new_tokens": BUDGET,
        "tools_available": False,
        "live_history": True,
        "cached_from": HISTORY if args.study != "fresh" else None,
        "arms": {},
    }
    for name, (key, clause) in arms.items():
        cached = args.study != "fresh" and clause == "original" and key in prev["adapter_digests"]
        systems = [r["messages"][0]["content"] for r in checked_cases(cases, clause)]
        protocol["arms"][name] = {
            "adapter_sha256": (
                None if key == "base" else sft.sha256_file(paths[key] / "adapter_model.safetensors")
            ),
            "system_sha256": digest_text(json.dumps(systems, ensure_ascii=False)),
            "reused_round2_generations": cached,
            "clause": clause,
        }
        if cached:
            for sid in ids:
                initial[sid][name] = prev["results"][sid][key]
    return (
        cases,
        paths,
        arms,
        {"cases_sha256": digest, "protocol": protocol, "results": initial, "status": "running"},
    )


def load_models(paths, keys, *, stream_weights=False):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    patch = sft.maybe_enable_fla_triton_kernel()
    if not patch["enabled"]:
        raise RuntimeError(patch)
    print("[LOAD]", patch, flush=True)
    tok = AutoTokenizer.from_pretrained(
        str(sft.DEFAULT_BASE_MODEL_DIR), local_files_only=True, trust_remote_code=False
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_path = str(sft.DEFAULT_BASE_MODEL_DIR)
    options = {}
    if stream_weights:
        import os
        from round3_weight_reader import qwen_weight_slices

        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        options = {
            "config": Qwen3_5ForConditionalGeneration.config_class.from_pretrained(
                base_path, local_files_only=True
            ),
            "state_dict": qwen_weight_slices(sft.DEFAULT_BASE_MODEL_DIR),
        }
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        None if stream_weights else base_path,
        **options,
        quantization_config=quant,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_kernels=False,
        local_files_only=True,
    )
    first, *others = keys
    model = PeftModel.from_pretrained(model, str(paths[first]), adapter_name=first, is_trainable=False)
    for key in others:
        model.load_adapter(str(paths[key]), adapter_name=key, is_trainable=False)
    model.config.use_cache = True
    model.config.text_config.use_cache = True
    model.eval()
    return model, tok


def summarize(report, cases, arms):
    metrics = {}
    for name in arms:
        durations, answers = {}, []
        for i, case in enumerate(cases):
            turns = report["results"][case["sampleId"]][name]["turns"]
            if len(turns) != len(case["evaluation_turns"]):
                raise ValueError("incomplete turn sequence")
            for j, turn in enumerate(turns):
                durations[i // BATCH, j] = turn["batch_elapsed_seconds"]
                answers.append(turn)
        metrics[name] = {
            "families": len(cases),
            "turns": len(answers),
            "tokens": sum(t["tokens"] for t in answers),
            "eos": sum(t["eos"] for t in answers),
            "batch_seconds": round(sum(durations.values()), 3),
        }
    return metrics


def turn_losses(model, tok, previous):
    """Teacher forcing with gold history, with separate NLL for body vs end marker."""
    import torch

    path = previous / "holdout_v3/validation.jsonl"
    if sft.sha256_file(path) != HOLDOUT_HASHES["validation.jsonl"]:
        raise ValueError("validation file changed")
    rows = sft.load_dataset_jsonl(path)
    body_sum = end_sum = 0.0
    body_tokens = turns = 0
    base = model.get_base_model()
    with torch.no_grad():
        for row in rows:
            for i, msg in enumerate(row["messages"]):
                if msg["role"] != "assistant":
                    continue
                prefix = tok.apply_chat_template(
                    row["messages"][:i], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                context = tok.encode(prefix, add_special_tokens=False)
                body = tok.encode(msg["content"], add_special_tokens=False)
                expected = context + body + [tok.eos_token_id]
                if (
                    not body
                    or tok.encode(prefix + msg["content"] + tok.eos_token, add_special_tokens=False)
                    != expected
                ):
                    raise ValueError("unexpected response boundary")
                seq = torch.tensor([expected], device="cuda", dtype=torch.long)
                out = base.model.language_model(
                    input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False, return_dict=True
                )
                logits = base.lm_head(out.last_hidden_state[0, len(context) - 1 : -1])
                losses = torch.nn.functional.cross_entropy(
                    logits.float(), seq[0, len(context) :], reduction="none"
                )
                if not torch.isfinite(losses).all().item():
                    raise ValueError("non-finite token loss")
                body_sum += losses[:-1].sum().item()
                end_sum += losses[-1].item()
                body_tokens += len(body)
                turns += 1
                del out, logits, losses, seq
    return {
        "families": len(rows),
        "turns": turns,
        "body_tokens": body_tokens,
        "eos_tokens": turns,
        "body_loss": round(body_sum / body_tokens, 6),
        "eos_loss": round(end_sum / turns, 6),
        "combined_loss": round((body_sum + end_sum) / (body_tokens + turns), 6),
    }


def study(args, shared):
    cases, paths, arms, report = plan(args)
    args.run.mkdir(parents=True, exist_ok=True)
    output = args.run / (args.study + ".json")
    if output.exists():
        saved = read_json(output)
        if saved["protocol"] != report["protocol"] or saved["cases_sha256"] != report["cases_sha256"]:
            raise ValueError("incompatible resume record")
        for sid, entries in report["results"].items():
            if any(saved["results"][sid][k] != v for k, v in entries.items()):
                raise ValueError("cached reference changed")
        report = saved
        if report["status"] == "complete":
            if report["summary"] != summarize(report, cases, arms):
                raise ValueError("inconsistent summary")
            print(report["summary"])
            return
    atomic_json(output, report)
    live = [name for name in arms if not report["protocol"]["arms"][name]["reused_round2_generations"]]
    keys = list(dict.fromkeys(key for key, _ in arms.values() if key != "base"))
    if not shared:
        shared.extend(load_models(paths, keys))
    model, tok = shared
    if args.study == "encoding":
        scores = report.setdefault("gold_history_validation", {})
        for key, _ in arms.values():
            if key in scores:
                continue
            if key != "base":
                model.set_adapter(key)
            model.eval()
            with model.disable_adapter() if key == "base" else nullcontext():
                scores[key] = turn_losses(model, tok, args.previous)
            atomic_json(output, report)
            print("[LOSS]", key, scores[key], flush=True)
    tick = time.perf_counter()
    for name in live:
        key, clause = arms[name]
        requests = checked_cases(cases, clause)
        if key != "base":
            model.set_adapter(key)
        model.eval()
        for i in range(0, len(cases), BATCH):
            batch = requests[i : i + BATCH]
            if all(name in report["results"][r["sampleId"]] for r in batch):
                continue
            with model.disable_adapter() if key == "base" else nullcontext():
                answers = execute(model, tok, batch, BUDGET)
            for row, entry in zip(batch, answers, strict=True):
                report["results"][row["sampleId"]][name] = entry
            atomic_json(output, report)
            print(
                f"[BATCH] {name} {i+len(batch)}/{len(cases)} elapsed={time.perf_counter()-tick:.2f}s",
                flush=True,
            )
    report["summary"] = summarize(report, cases, arms)
    report["status"] = "complete"
    atomic_json(output, report)
    print("[DONE]", report["summary"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--study", required=True, choices=["prompts", "encoding", "fresh", "validation"])
    args = parser.parse_args()
    shared = []
    for selected in ["encoding", "fresh"] if args.study == "validation" else [args.study]:
        args.study = selected
        study(args, shared)


if __name__ == "__main__":
    main()

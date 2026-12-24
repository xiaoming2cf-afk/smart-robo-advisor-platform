#!/usr/bin/env python3
"""Compare two adapters on synthetic holdout families with model-selected real tool calls."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import unicodedata
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
from backend.advisory_checks import condition_issues
import real_gpu_sft as sft
from continue_t058 import atomic_json, verify_manifest

CALL = re.compile(r"<tool_call>\s*<function=([A-Za-z_][A-Za-z0-9_]*)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>\s*(.*?)\s*</parameter>", re.S)
CURRENCY = re.compile(r"(?<![\d.])([+−-]?\d[\d,，]*(?:\.\d+)?)\s*(万元|元|分)")
QUESTION = re.compile(r"[？?]|请|能否|可否|须先|先确认|需要|还需|尚需")
LOSS_WORDING = re.compile(r"(?:亏损|损失|下跌|减少|下降|负值)(?:金额)?(?:为|约|了|共)?\s*$")


def parse_call(text, tools):
    calls = CALL.findall(text)
    if len(calls) != 1 or text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        raise ValueError("expected one complete Qwen tool call")
    name, body = calls[0]
    schema = next((tool["function"]["parameters"] for tool in tools if tool["function"]["name"] == name), None)
    if schema is None:
        raise ValueError(f"unexpected tool {name}")
    raw = PARAM.findall(body)
    if PARAM.sub("", body).strip() or len(dict(raw)) != len(raw):
        raise ValueError("malformed or duplicate tool parameters")
    if not set(schema["required"]) <= dict(raw).keys() or not dict(raw).keys() <= schema["properties"].keys():
        raise ValueError("missing or unexpected tool parameters")
    parameters = {}
    for key, entry in raw:
        kind = schema["properties"][key]["type"]
        entry = entry.strip()
        if kind == "boolean" and entry.lower() in {"true", "false"}:
            value = entry.lower() == "true"
        else:
            value = json.loads(entry)
        expected = {"boolean": (bool,), "integer": (int,), "number": (int, float), "object": (dict,)}[kind]
        if type(value) not in expected:
            raise ValueError(f"wrong parameter type for {key}")
        parameters[key] = value
    return name, parameters


def final_amounts(text):
    units = {"万元": 1_000_000, "元": 100, "分": 1}
    text = unicodedata.normalize("NFKC", text or "")
    amounts = set()
    for match in CURRENCY.finditer(text):
        value, unit = match.groups()
        amount = Decimal(value.replace(",", "").replace("−", "-")) * units[unit]
        amounts.add(amount)
        if amount > 0 and LOSS_WORDING.search(text[max(0, match.start() - 12):match.start()]):
            amounts.add(-amount)
    return amounts


def normalized_arguments(call):
    arguments = dict(call["arguments"])
    if call["name"] == "calculate_cash_gap":
        arguments.setdefault("deposit_early_withdrawable", False)
    return arguments


def grade(turn, trace, final, eos):
    calls = [item for item in trace if "receipt" in item]
    expected = turn["calls"]
    route = [item["name"] for item in calls] == [item["name"] for item in expected]
    arguments = route and all(normalized_arguments(a) == normalized_arguments(b) for a, b in zip(calls, expected, strict=True))
    outputs = route and all(a["receipt"]["status"] == "ok" and all(a["receipt"]["data"].get(key) == value for key, value in b["result"].items())
                            for a, b in zip(calls, expected, strict=True))
    mentioned = final_amounts(final)
    amounts = all(value in mentioned for value in turn["amounts_fen"])
    required = turn["required_any"]
    keywords = all(any(term in (final or "") for term in group) for group in required)
    keywords = keywords and (not turn["needs_question"] or bool(QUESTION.search(final or "")))
    ok = bool(final and eos and route and arguments and outputs and amounts and keywords and all("error" not in item for item in trace))
    conditions = condition_issues(turn["prompt"], final or "", [
        (c["name"], c["arguments"]) for c in calls if c["receipt"].get("status") == "ok"
    ])
    return {"full_pass": ok and not conditions, "protocol_pass": ok, "condition_issues": conditions,
            "route_correct": route, "arguments_exact": arguments, "receipt_verified": outputs,
            "amounts_mentioned": amounts, "clarification_terms_present": keywords, "ended_with_eos": eos}


def generate(model, tokenizer, prompts, budget):
    import torch

    try:
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            decoded = model.generate(**inputs, max_new_tokens=budget, do_sample=False,
                                     pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        result = []
        for out in decoded[:, inputs["input_ids"].shape[1]:].tolist():
            ended = tokenizer.eos_token_id in out
            if ended:
                out = out[:out.index(tokenizer.eos_token_id) + 1]
            result.append({"raw": tokenizer.decode(out, skip_special_tokens=True).strip(), "tokens": len(out), "eos": ended})
        return result
    except torch.OutOfMemoryError:
        if len(prompts) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(prompts) // 2
    return generate(model, tokenizer, prompts[:half], budget) + generate(model, tokenizer, prompts[half:], budget)


def execute(bridge, model, tokenizer, rows, budget):
    histories = [[row["messages"][0]] for row in rows]
    observations = [[] for _ in rows]
    for index in range(max(len(row["evaluation_turns"]) for row in rows)):
        open_turns = {i: row["evaluation_turns"][index] for i, row in enumerate(rows) if index < len(row["evaluation_turns"])}
        traces = {i: [] for i in open_turns}
        answers = {}
        for i, turn in open_turns.items():
            histories[i].append({"role": "user", "content": turn["prompt"]})
        for call_no in range(3):
            active = [i for i in open_turns if i not in answers]
            if not active:
                break
            prompts = [tokenizer.apply_chat_template(histories[i], tools=rows[i]["tools"], tokenize=False,
                        add_generation_prompt=True, enable_thinking=False) for i in active]
            for i, item in zip(active, generate(model, tokenizer, prompts, budget), strict=True):
                row, history = rows[i], histories[i]
                traces[i].append(item)
                raw, eos = item["raw"], item["eos"]
                if not any(marker in raw for marker in ("<tool_call>", "</tool_call>", "<function=")):
                    answers[i] = (raw, eos)
                    history.append({"role": "assistant", "content": raw})
                    continue
                try:
                    if call_no == 2 or not eos:
                        raise ValueError("truncated call or tool call limit reached")
                    name, call = parse_call(raw, row["tools"])
                except ValueError as exc:
                    item["error"] = str(exc)
                    answers[i] = (None, False)
                    continue
                request = {"name": name, "arguments": call, "request_id": f"{row['sampleId']}-{index + 1}-{call_no}"}
                bridge.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                bridge.stdin.flush()
                response = bridge.stdout.readline()
                if not response:
                    raise RuntimeError("The CPU tool registry bridge closed during evaluation")
                receipt = json.loads(response)
                item.update(name=name, arguments=call, receipt=receipt)
                history.append({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": call}}]})
                history.append({"role": "tool", "content": json.dumps(receipt, ensure_ascii=False)})
        for i, turn in open_turns.items():
            final, eos = answers[i]
            observations[i].append({"trace": traces[i], "final": final, "checks": grade(turn, traces[i], final, eos)})
    return [{"turns": turns, "family_pass": all(turn["checks"]["full_pass"] for turn in turns)} for turns in observations]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--specialized", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--bridge-python", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=3)
    args = parser.parse_args()

    from peft import PeftModel
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    cases = sft.load_dataset_jsonl(args.dev)[:12]
    for checkpoint in (args.baseline, args.specialized):
        verify_manifest(checkpoint)
    report = {"status": "running", "device": "CUDA NF4/BF16", "decoding": "greedy with native Qwen XML and real registry callbacks",
              "max_new_tokens_per_stage": args.budget, "heldout_sha256": sft.sha256_file(args.dev),
              "greedy_batch_size": args.batch_size,
              "automatic_pass_definition": "v2: exact calls, arguments, receipt values, amount or decision terms, EOS, and consistency of explicit reserve-month and fee claims",
              "baseline_sha256": sft.sha256_file(args.baseline / "adapter_model.safetensors"),
              "specialized_sha256": sft.sha256_file(args.specialized / "adapter_model.safetensors"),
              "cases": [{"sampleId": row["sampleId"], "task": row["task"], "variant": row["variant"]} for row in cases], "results": {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out, report)
    print(f"[LOAD] {sft.maybe_enable_fla_triton_kernel()}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(sft.DEFAULT_BASE_MODEL_DIR), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(sft.DEFAULT_BASE_MODEL_DIR), quantization_config=quant,
                device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False, local_files_only=True)
    model = PeftModel.from_pretrained(model, str(args.baseline), adapter_name="step120", is_trainable=False)
    model.load_adapter(str(args.specialized), adapter_name="specialized", is_trainable=False)
    model.eval()
    model.config.use_cache = True
    model.config.text_config.use_cache = True
    bridge_path = ROOT / "training" / "build_tool_specialization.py"
    environment = dict(os.environ, PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="-1")
    with subprocess.Popen([str(args.bridge_python), "-B", "-u", str(bridge_path), "--serve"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=environment) as bridge:
        for offset in range(0, len(cases), args.batch_size):
            batch = cases[offset:offset + args.batch_size]
            for arm in ("step120", "specialized"):
                model.set_adapter(arm)
                for row, outcome in zip(batch, execute(bridge, model, tokenizer, batch, args.budget), strict=True):
                    report["results"].setdefault(row["sampleId"], {})[arm] = outcome
                    print(f"[CASE] {row['sampleId']} {arm} pass={outcome['family_pass']}", flush=True)
                atomic_json(args.out, report)
        bridge.stdin.close()
    report["status"] = "complete"
    report["summary"] = {arm: {"families": len(cases), "families_passed": sum(per_case[arm]["family_pass"] for per_case in report["results"].values()),
                                "turns_passed": sum(t["checks"]["full_pass"] for per_case in report["results"].values() for t in per_case[arm]["turns"])}
                          for arm in ("step120", "specialized")}
    atomic_json(args.out, report)
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

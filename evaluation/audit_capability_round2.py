"""Read-only CPU audit of round-two advisory training artifacts.

Never loads a model or accesses sealed evaluation sets. Run after both arms finish.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

STARTS = {
    "arm-s120": Path("模型/微调适配器/qwen35_4b_v2_sft_continue_s120/step-000120"),
    "arm-s220": Path("模型/微调适配器/qwen35_4b_agent_capabilities/step-000220"),
}
EXPECTED = {
    "arm-s120": "050c70948427787c87e1b16c72d700bb502c29322a2dc444eb0a289ad4937b00",
    "arm-s220": "5e4ed797048d904960afeab7966bc365428347f75982caf12de5092b3c020f3d",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint(path, step):
    manifest = {}
    for line in (path / "adapter_manifest.sha256").read_text(encoding="utf-8-sig").splitlines():
        expected, name = line.split("  ", 1)
        if Path(name).name != name or name in manifest:
            raise ValueError(f"Invalid manifest entry: {name}")
        if sha(path / name) != expected:
            raise ValueError(f"Checksum mismatch: {path / name}")
        manifest[name] = expected
    required = {
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "rng.pt",
        "trainer_state.json",
    }
    if not required <= manifest.keys():
        raise ValueError(f"Incomplete checkpoint: {path}")
    state = read(path / "trainer_state.json")
    if state["global_step"] != step:
        raise ValueError(f"Wrong global step: {path}")
    import torch

    optimizer = torch.load(path / "optimizer.pt", map_location="cpu", weights_only=True)
    opt_steps = Counter(int(x["step"]) for x in optimizer["state"].values())
    if opt_steps != {step: 256}:
        raise ValueError(f"Unexpected optimizer steps: {path}: {opt_steps}")
    rng = torch.load(path / "rng.pt", map_location="cpu", weights_only=True)
    if not all(isinstance(rng.get(k), torch.Tensor) and rng[k].numel() for k in ("cpu", "cuda")):
        raise ValueError(f"Invalid RNG: {path}")
    return {
        "step": step,
        "files_verified": len(manifest),
        "adapter_sha256": manifest["adapter_model.safetensors"],
        "manifest_sha256": sha(path / "adapter_manifest.sha256"),
        "optimizer_states": sum(opt_steps.values()),
        "rng_readable_on_cpu": True,
        "state": state,
    }


def check_explanations(train):
    checked = 0
    for row in train:
        if row["task"] != "explain" or row["track"] != "specialization":
            continue
        prompt = next(m["content"] for m in row["messages"] if m["role"] == "user")
        answer = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
        need = int(re.search(r"需(\d+)元", prompt).group(1))
        deadline = int(re.search(r"第(\d+)天付款", prompt).group(1))
        options = {}
        for name, amount, fee, day in re.findall(r"([甲乙])净额(\d+)元、费用(\d+)元、第(\d+)天到账", prompt):
            options[name] = (int(amount), int(fee), int(day))
        if len(options) != 2:
            raise ValueError(f"Cannot parse explanation case {row['sampleId']}")
        feasible = {k: v for k, v in options.items() if v[0] >= need and v[2] <= deadline}
        priority = re.search(r"客户优先目标：([^。]+)", prompt).group(1)
        if priority == "成本":
            best = min(feasible, key=lambda k: feasible[k][1])
        elif priority == "到账速度":
            best = min(feasible, key=lambda k: feasible[k][2])
        else:
            best = next(iter(feasible))
        if not answer.startswith("建议" + best):
            raise ValueError(f"Explanation recommendation mismatch: {row['sampleId']}")
        for name, (amount, fee, day) in options.items():
            if not all(str(n) in answer for n in (amount, fee, day)):
                raise ValueError(f"Explanation numeric detail mismatch: {row['sampleId']}")
        checked += 1
    return checked


def check_holdout_arithmetic(holdout):
    facts = {
        r["sampleId"]: r["evaluation_turns"]
        for file in ("validation.jsonl", "behavior.jsonl")
        for r in rows(holdout / file)
    }

    def f(key, turn=0):
        return facts[key][turn]["business_facts"]

    checks = [
        lambda: f("r2-u03")["月投入"] * f("r2-u03")["期限月"] + f("r2-u03")["零收益缺口"] == 36000,
        lambda: f("r2-r02", 1)["已成交"] + f("r2-r02", 1)["剩余可撤"] == f("r2-r02")["委托份数"],
        lambda: f("r2-k01")["医疗"] + f("r2-k01")["房租"] - f("r2-k01")["可用"] == f("r2-k01")["缺口"],
        lambda: f("r2-k02")["资产前"] - f("r2-k02")["资产后"] == 14000,
        lambda: f("r2-k02")["独立现金"] - f("r2-k02")["支出"] == 5000,
        lambda: f("r2-k03")["6日付款"] - f("r2-k03")["可用"] == 2000,
        lambda: f("r2-c02")["甲股票"] > f("r2-c02")["股票上限"] >= f("r2-c02")["乙股票"],
        lambda: f("r2-v07")["月付合计"] - f("r2-v07")["年付"] == 1200,
        lambda: f("r2-v07")["可用现金"] - f("r2-v07")["年付"] < f("r2-v07")["底线"],
        lambda: f("r2-e01")["甲费用"] - f("r2-e01")["乙费用"] == 600,
        lambda: f("r2-e02")["甲自由现金"] < f("r2-e02")["底线"] <= f("r2-e02")["乙自由现金"],
        lambda: f("r2-e03")["乙成本"] - f("r2-e03")["甲成本"] == 350,
    ]
    for index, check in enumerate(checks):
        if not check():
            raise ValueError(f"Holdout arithmetic mismatch at check {index}")
    return len(checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True, help="Local data library root")
    parser.add_argument(
        "--root", type=Path, help="Round directory, defaults to the round under the data library"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--token-audit", action="store_true", help="Re-tokenize local data on CPU")
    parser.add_argument(
        "--public-summary", type=Path, help="Write a path-free summary after complete verification"
    )
    args = parser.parse_args()
    if args.root is None:
        args.root = args.base / "agent_capabilities_round2_20261224"
    report = {"starts": {}, "blind_accessed": False}
    for arm, path in STARTS.items():
        step = 120 if arm == "arm-s120" else 220
        report["starts"][arm] = checkpoint(args.base / path, step)
        if report["starts"][arm]["adapter_sha256"] != EXPECTED[arm]:
            raise ValueError(f"Unexpected starting adapter: {arm}")
    audit_round(args, report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.public_summary:
        write_public_summary(report, args.public_summary)


def audit_round(args, report):
    holdout = args.root / "holdout_v3"
    manifest = read(holdout / "manifest.json")
    if manifest["status"] != "frozen" or manifest["blind_accessed"]:
        raise ValueError("Unexpected holdout status")
    validation = {}
    for name in ("validation.jsonl", "behavior.jsonl"):
        info = manifest["files"][name]
        if sha(holdout / name) != info["sha256"]:
            raise ValueError(f"Holdout checksum mismatch: {name}")
        data = rows(holdout / name)
        if len(data) != info["families"] or len({r["familyId"] for r in data}) != len(data):
            raise ValueError(f"Holdout family count mismatch: {name}")
        tasks = Counter(r["task"] for r in data)
        turns = sum(len(r["evaluation_turns"]) for r in data)
        if tasks != info["directions"] or turns != info["turns"]:
            raise ValueError(f"Holdout distribution mismatch: {name}")
        for row in data:
            for turn in row["evaluation_turns"]:
                if not all(k in turn for k in ("prompt", "reference", "business_facts", "semantic_criteria")):
                    raise ValueError(f"Incomplete evaluation turn: {name}")
        validation[name] = {
            "families": len(data),
            "turns": turns,
            "directions": dict(tasks),
            "sha256": info["sha256"],
            "family_ids": {r["familyId"] for r in data},
        }
    if validation["validation.jsonl"]["family_ids"] & validation["behavior.jsonl"]["family_ids"]:
        raise ValueError("Validation and behavior family collision")
    holdout_ids = set.union(*(v.pop("family_ids") for v in validation.values()))
    report["holdout"] = validation
    report["holdout_arithmetic_checks"] = check_holdout_arithmetic(holdout)
    overlap = read(holdout / "full_overlap_audit.json")
    for filename, info in overlap["inputs"].items():
        if sha(Path(filename)) != info["sha256"]:
            raise ValueError("Overlap audit input changed")
    for item in [*overlap["comparisons"].values(), overlap["between_new_splits"]]:
        if any(
            value != 0
            for key, value in item.items()
            if key in ("user_exact", "user_masked", "assistant_exact", "assistant_masked")
        ):
            raise ValueError("Exact or number-masked overlap")
    report["overlap_audit"] = {
        "inputs_verified": len(overlap["inputs"]),
        "comparisons": len(overlap["comparisons"]),
        "exact_and_number_masked_collisions": 0,
        "semantic_novelty_proven": False,
    }
    if args.preflight:
        report["status"] = "preflight_verified"
    else:
        audit_training(args, report, holdout_ids)


def audit_training(args, report, holdout_ids):
    data = args.root / "data"
    plan = read(data / "plan.json")
    if sha(data / "ordered_train.jsonl") != plan["ordered_train_sha256"]:
        raise ValueError("Ordered training hash mismatch")
    if sha(data / "legacy_dev.jsonl") != plan["legacy_dev_sha256"]:
        raise ValueError("Legacy validation hash mismatch")
    train = rows(data / "ordered_train.jsonl")
    entries = plan["entries"]
    if len(train) != 100 or len(entries) != 100 or [e["update"] for e in entries] != list(range(1, 101)):
        raise ValueError("Invalid training schedule")
    for row, entry in zip(train, entries, strict=True):
        if any(row.get(k) != entry.get(k) for k in ("sampleId", "familyId", "task", "role", "track")):
            raise ValueError("Training row differs from schedule")
    family_ids = {r["familyId"] for r in train}
    legacy = rows(data / "legacy_dev.jsonl")
    if len(family_ids) != 100 or family_ids & (holdout_ids | {r["familyId"] for r in legacy}):
        raise ValueError("Training family duplication or validation leakage")
    if holdout_ids & {r["familyId"] for r in legacy}:
        raise ValueError("New and legacy validation family collision")
    counts = Counter(r["track"] for r in train)
    new = [r for r in train if r["track"] == "specialization"]
    replay = [r for r in train if r["track"] == "retention"]
    if counts != {"specialization": 80, "retention": 20}:
        raise ValueError("Unexpected training track counts")
    if (
        Counter(r["task"] for r in new) != plan["new_counts"]
        or Counter(r["task"] for r in replay) != plan["replay_counts"]
    ):
        raise ValueError("Unexpected task allocation")
    answers = [m["content"] for r in new for m in r["messages"] if m["role"] == "assistant"]
    if len(answers) != plan["new_answer_turns"] or len(set(answers)) != plan["new_unique_answers"]:
        raise ValueError("Unexpected new answer duplication")
    report["plan"] = {
        "sha256": sha(data / "plan.json"),
        "training_sha256": plan["ordered_train_sha256"],
        "seed": plan["seed"],
        "tracks": dict(counts),
        "new_tasks": plan["new_counts"],
        "replay_tasks": plan["replay_counts"],
        "unique_new_answers": len(set(answers)),
        "new_answer_turns": len(answers),
        "legacy_validation_rows": len(legacy),
        "family_collisions": 0,
    }
    report["plan"]["explanation_numeric_and_selection_checks"] = check_explanations(train)
    if args.token_audit:
        report["token_audit"] = audit_tokens(args.root, train, legacy)
    report["arms"] = {}
    token_schedules = {}
    for arm, start in (("arm-s120", 120), ("arm-s220", 220)):
        folder = args.root / arm
        result_file = folder / "training_result.json"
        if not result_file.exists():
            report["arms"][arm] = {"status": "pending"}
            continue
        result = read(result_file)
        steps = rows(folder / "steps.jsonl")
        if (
            result["status"] != "completed"
            or result["source_step"] != start
            or result["last_step"] != start + 100
        ):
            raise ValueError(f"Unexpected arm endpoints: {arm}")
        if result["optimizer_steps"] != 100 or len(steps) != 100:
            raise ValueError(f"Incomplete training: {arm}")
        if result["plan_sha256"] != report["plan"]["sha256"]:
            raise ValueError(f"Wrong training plan digest: {arm}")
        restore = read(folder / "restore-state.json")
        if (
            restore["origin_step"] != start
            or restore["source_adapter_sha256"] != EXPECTED[arm]
            or restore["source_manifest_sha256"] != report["starts"][arm]["manifest_sha256"]
            or not start <= restore["optimizer_step"] <= start + 100
            or restore["optimizer_states"] != 256
            or not restore["rng_cpu_cuda_restored"]
            or restore["plan_sha256"] != report["plan"]["sha256"]
        ):
            raise ValueError(f"Wrong restored state: {arm}")
        if (
            restore["optimizer_step"] == start
            and sha(args.base / STARTS[arm] / "rng.pt") != restore["resume_rng_sha256"]
        ):
            raise ValueError(f"Wrong restored RNG: {arm}")
        for row, entry in zip(steps, entries, strict=True):
            if row["global_step"] != start + entry["update"] or any(
                row.get(k) != entry.get(k)
                for k in ("update", "sampleId", "familyId", "task", "role", "track")
            ):
                raise ValueError(f"Schedule mismatch: {arm}")
            if not math.isfinite(row["loss"]) or not math.isfinite(row["grad_norm"]):
                raise ValueError(f"Non-finite training: {arm}")
            update = entry["update"]
            lr = 1e-5 + 5e-6 * update / 8 if update <= 8 else 8e-6 + 7e-6 * (101 - update) / 92
            if not math.isclose(row["lr"], lr, rel_tol=1e-10):
                raise ValueError(f"Learning rate mismatch: {arm}")
        token_schedules[arm] = [(row["sequence_tokens"], row["supervised_tokens"]) for row in steps]
        checkpoints = {
            str(start + i): checkpoint(folder / "checkpoints" / f"step-{start + i:06d}", start + i)
            for i in (25, 50, 75, 100)
        }
        final = checkpoints[str(start + 100)]
        if result["final_checkpoint"]["adapter_safetensors_sha256"] != final["adapter_sha256"]:
            raise ValueError(f"Final adapter hash mismatch: {arm}")
        for item in checkpoints.values():
            if (
                item["state"]["plan_sha256"] != report["plan"]["sha256"]
                or item["state"]["origin_step"] != start
            ):
                raise ValueError(f"Checkpoint provenance mismatch: {arm}")
        report["arms"][arm] = {
            "status": "verified",
            "steps": len(steps),
            "tracks": dict(Counter(r["track"] for r in steps)),
            "sequence_tokens": sum(r["sequence_tokens"] for r in steps),
            "supervised_tokens": sum(r["supervised_tokens"] for r in steps),
            "checkpoints": checkpoints,
        }
    report["status"] = (
        "training_verified"
        if all(a["status"] == "verified" for a in report["arms"].values())
        else "plan_verified_training_pending"
    )
    if report["status"] == "training_verified":
        if token_schedules["arm-s120"] != token_schedules["arm-s220"]:
            raise ValueError("Unequal per-update token budgets")
        left, right = report["arms"].values()
        for field in ("sequence_tokens", "supervised_tokens"):
            if left[field] != right[field]:
                raise ValueError(f"Unequal training token budgets: {field}")
        if "token_audit" in report:
            for arm in report["arms"].values():
                for field in ("sequence_tokens", "supervised_tokens"):
                    if arm[field] != report["token_audit"]["train"][field]:
                        raise ValueError(f"Training token audit mismatch: {field}")
    comparison = args.root / "four_arm_comparison.json"
    if comparison.exists():
        audit_comparison(comparison, args.root, report)


def audit_tokens(root, train, legacy):
    training_dir = Path(__file__).resolve().parents[1] / "training"
    sys.path.insert(0, str(training_dir))
    import real_gpu_sft as sft
    from train_tool_specialization import encode
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(sft.DEFAULT_BASE_MODEL_DIR), local_files_only=True, trust_remote_code=False
    )
    result = {}
    for label, data in (
        ("train", train),
        ("legacy_dev", legacy),
        ("independent_validation", rows(root / "holdout_v3/validation.jsonl")),
    ):
        encoded = [encode(row, tokenizer) for row in data]
        result[label] = {
            "samples": len(encoded),
            "sequence_tokens": sum(r["seq_len"] for r in encoded),
            "supervised_tokens": sum(sum(v != -100 for v in r["labels"][1:]) for r in encoded),
        }
    return result


def audit_comparison(path, root, report):
    comp = read(path)
    if comp["status"] != "complete":
        report["comparison"] = {"status": comp["status"]}
        return
    arms = ("source120", "from120plus100", "source220", "from220plus100")
    expected = {
        "source120": report["starts"]["arm-s120"]["adapter_sha256"],
        "source220": report["starts"]["arm-s220"]["adapter_sha256"],
    }
    for key, arm, step in (("from120plus100", "arm-s120", "220"), ("from220plus100", "arm-s220", "320")):
        expected[key] = report["arms"][arm]["checkpoints"][step]["adapter_sha256"]
    if comp["adapter_digests"] != expected:
        raise ValueError("Comparison uses wrong adapters")
    for name, digest in comp["holdout_hashes"].items():
        if name not in ("validation.jsonl", "behavior.jsonl") or sha(root / "holdout_v3" / name) != digest:
            raise ValueError("Comparison holdout hash mismatch")
    if len(comp["holdout_hashes"]) != 2 or comp["manifest_sha256"] != sha(root / "holdout_v3/manifest.json"):
        raise ValueError("Comparison manifest mismatch")
    if comp["legacy_dev_sha256"] != sha(root / "data/legacy_dev.jsonl"):
        raise ValueError("Comparison legacy hash mismatch")
    cases = rows(root / "holdout_v3/behavior.jsonl")
    if set(comp["results"]) != {r["sampleId"] for r in cases}:
        raise ValueError("Comparison case coverage mismatch")
    summary = {}
    for arm in arms:
        for label, count in (("independent_validation", 8), ("legacy_dev", 18)):
            loss = comp["losses"][arm][label]
            if (
                loss["eval_samples"] != count
                or not math.isfinite(loss["mean_loss"])
                or loss["total_supervised_tokens"] <= 0
            ):
                raise ValueError(f"Invalid loss coverage: {arm} {label}")
            if (
                "token_audit" in report
                and loss["total_supervised_tokens"] != report["token_audit"][label]["supervised_tokens"]
            ):
                raise ValueError(f"Evaluation token audit mismatch: {arm} {label}")
        turns = []
        for case in cases:
            result = comp["results"][case["sampleId"]][arm]["turns"]
            if len(result) != len(case["evaluation_turns"]):
                raise ValueError("Comparison turn coverage mismatch")
            turns.extend(result)
        observed = {
            "families": len(cases),
            "turns": len(turns),
            "eos_turns": sum(t["eos"] for t in turns),
            "generated_tokens": sum(t["tokens"] for t in turns),
        }
        if any(comp["summary"][arm][k] != v for k, v in observed.items()):
            raise ValueError(f"Comparison summary mismatch: {arm}")
        summary[arm] = {**observed, "losses": comp["losses"][arm]}
    for label in ("independent_validation", "legacy_dev"):
        if len({comp["losses"][arm][label]["total_supervised_tokens"] for arm in arms}) != 1:
            raise ValueError("Unequal evaluation supervision")
    report["comparison"] = {
        "status": "verified",
        "sha256": sha(path),
        "arms": summary,
        "semantic_review": "separate human or independent review required",
    }


def write_public_summary(report, destination):
    if (
        report["status"] != "training_verified"
        or report.get("comparison", {}).get("status") != "verified"
        or "token_audit" not in report
    ):
        raise ValueError("Complete training, comparison and token verification required")
    summary = {
        "status": "verified",
        "scope": "CPU artifact verification of two 100-update continuations and four-arm development evaluation",
        "starts": {
            arm: {
                k: item[k]
                for k in (
                    "step",
                    "files_verified",
                    "adapter_sha256",
                    "manifest_sha256",
                    "optimizer_states",
                    "rng_readable_on_cpu",
                )
            }
            for arm, item in report["starts"].items()
        },
        "plan": report["plan"],
        "holdout": report["holdout"],
        "holdout_arithmetic_checks": report["holdout_arithmetic_checks"],
        "overlap_audit": report["overlap_audit"],
        "token_audit": report["token_audit"],
        "arms": {
            arm: {
                "status": item["status"],
                "steps": item["steps"],
                "tracks": item["tracks"],
                "sequence_tokens": item["sequence_tokens"],
                "supervised_tokens": item["supervised_tokens"],
                "checkpoints": {
                    step: {
                        k: cp[k]
                        for k in (
                            "step",
                            "files_verified",
                            "adapter_sha256",
                            "manifest_sha256",
                            "optimizer_states",
                            "rng_readable_on_cpu",
                        )
                    }
                    for step, cp in item["checkpoints"].items()
                },
            }
            for arm, item in report["arms"].items()
        },
        "comparison": report["comparison"],
        "limitations": [
            "Development evaluation is small and is not a sealed blind test.",
            "Exact and number-masked overlap checks cannot establish semantic novelty.",
            "Behavioral quality requires separate semantic review.",
            "No tool execution or live multi-agent collaboration was tested.",
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

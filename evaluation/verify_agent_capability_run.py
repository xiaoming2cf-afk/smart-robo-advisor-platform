"""Read-only CPU verification of a completed advisory capability run."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    process = read(args.run / "process.json")
    assert process["stage"] == "gpu_released"
    assert process["training_exit_code"] == process["evaluation_exit_code"] == 0
    result = read(args.run / "training_result.json")
    plan = read(args.run / "plan.json")
    steps = [json.loads(x) for x in (args.run / "steps.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    assert [r["step"] for r in steps] == list(range(result["start_step"] + 1, result["last_step"] + 1))
    assert len(steps) == result["optimizer_steps_this_process"]
    assert all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in steps)
    assert all(all(s[k] == p[k] for k in ("step", "sampleId", "track", "task", "role")) for s, p in zip(steps, plan["entries"], strict=True))
    checkpoints = {}
    for step in (145, 170, 195, 220):
        directory = args.adapters / f"step-{step:06d}"
        entries = {}
        for line in (directory / "adapter_manifest.sha256").read_text(encoding="utf-8").splitlines():
            expected, name = line.split("  ", 1)
            assert Path(name).name == name and name not in entries
            assert sha(directory / name) == expected
            entries[name] = expected
        assert {"optimizer.pt", "rng.pt", "adapter_model.safetensors", "trainer_state.json", "adapter_config.json"} <= entries.keys()
        assert read(directory / "trainer_state.json")["global_step"] == step
        optimizer = torch.load(directory / "optimizer.pt", map_location="cpu", weights_only=True)
        state_steps = Counter(int(value["step"]) for value in optimizer["state"].values())
        assert state_steps == {step: 256}
        rng = torch.load(directory / "rng.pt", map_location="cpu", weights_only=True)
        assert all(isinstance(rng[k], torch.Tensor) and rng[k].numel() > 0 for k in ("cpu", "cuda"))
        checkpoints[str(step)] = {"verified_files": len(entries), "optimizer_tensors": 256, "rng_readable": True,
                                  "adapter_sha256": entries["adapter_model.safetensors"]}
        del optimizer, rng
    behavior = read(args.run / "behavior_comparison.json")
    cases = [json.loads(x) for x in (args.run / "data-reviewed" / "behavior.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    assert behavior["status"] == "complete" and len(cases) == len(behavior["results"]) == 13
    assert behavior["candidate_sha256"] == checkpoints["220"]["adapter_sha256"]
    assert set(behavior["results"]) == {r["sampleId"] for r in cases}
    arms = {}
    for arm in ("step120", "capability"):
        arms[arm] = dict(Counter())
        for row in cases:
            outcome = behavior["results"][row["sampleId"]][arm]
            assert len(outcome["turns"]) == len(row["evaluation_turns"])
            key = row["task"]
            cell = arms[arm].setdefault(key, {"families": 0, "passed": 0})
            cell["families"] += 1
            cell["passed"] += bool(outcome["family_pass"])
    report = {"status": "verified", "steps": len(steps), "tracks": dict(Counter(r["track"] for r in steps)),
              "sequence_tokens": sum(r["sequence_tokens"] for r in steps),
              "supervised_tokens": sum(r["supervised_tokens"] for r in steps),
              "optimizer_seconds_sum": round(sum(r["seconds"] for r in steps), 3),
              "checkpoints": checkpoints, "behavior_auto_by_direction": arms,
              "behavior_auto_summary": behavior["summary"], "baseline_sha256": behavior["baseline_sha256"],
              "candidate_sha256": behavior["candidate_sha256"], "blind_accessed": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
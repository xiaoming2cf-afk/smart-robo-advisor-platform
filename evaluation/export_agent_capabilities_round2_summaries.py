"""Rebuild the aggregate round-two training and generation summaries on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("source120", "from120plus100", "source220", "from220plus100")
REVIEW_DOC = "evaluation/round2_four_arm_semantic_review.md"


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def step_records(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def training_summary(run):
    plan_path = run / "data" / "plan.json"
    plan = load(plan_path)
    plan_sha = sha256(plan_path)
    assert plan["ordered_train_sha256"] == sha256(run / "data" / "ordered_train.jsonl")
    summary = {
        "status": "training_completed",
        "run_dir": run.name,
        "path_basis": "project data directory",
        "plan_sha256": plan_sha,
        "data_sha256": plan["ordered_train_sha256"],
        "seed": plan["seed"],
        "new_counts": plan["new_counts"],
        "replay_counts": plan["replay_counts"],
        "arms": {},
    }
    paired = []
    for start in (120, 220):
        arm = run / f"arm-s{start}"
        result = load(arm / "training_result.json")
        restoration = load(arm / "restore-state.json")
        rows = step_records(arm / "steps.jsonl")
        assert result["status"] == "completed" and result["last_step"] == start + 100
        assert result["plan_sha256"] == restoration["plan_sha256"] == plan_sha
        assert result["optimizer_steps"] == len(rows) == 100
        assert [r["update"] for r in rows] == list(range(1, 101))
        assert [r["global_step"] for r in rows] == list(range(start + 1, start + 101))
        assert [r["sampleId"] for r in rows] == [r["sampleId"] for r in plan["entries"]]
        assert all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in rows)

        # Source artifacts were recorded with machine-specific absolute paths.
        # Retain their identity and resolve the same relative paths under the current data directory.
        recorded_checkpoint = Path(result["final_checkpoint"]["save_dir"])
        data_root_at_training = recorded_checkpoint.parents[3]
        data_root = run.parent
        relative_checkpoint = recorded_checkpoint.relative_to(data_root_at_training)
        checkpoint = run / f"arm-s{start}" / "checkpoints" / f"step-{start + 100:06d}"
        assert tuple(relative_checkpoint.parts[-3:]) == tuple(checkpoint.parts[-3:])
        assert (
            sha256(checkpoint / "adapter_model.safetensors")
            == result["final_checkpoint"]["adapter_safetensors_sha256"]
        )
        assert sha256(checkpoint / "adapter_manifest.sha256") == result["final_checkpoint"]["manifest_sha256"]
        result["final_checkpoint"]["save_dir"] = checkpoint.relative_to(data_root).as_posix()
        for field in ("source", "resume"):
            relative = Path(restoration[field]).relative_to(data_root_at_training)
            restoration[field] = relative.as_posix()
        source = data_root / restoration["source"]
        resume = data_root / restoration["resume"]
        assert sha256(source / "adapter_model.safetensors") == restoration["source_adapter_sha256"]
        assert sha256(source / "adapter_manifest.sha256") == restoration["source_manifest_sha256"]
        assert sha256(resume / "rng.pt") == restoration["resume_rng_sha256"]

        tracks = {}
        for track in ("specialization", "retention"):
            selected = [r for r in rows if r["track"] == track]
            tracks[track] = {
                "steps": len(selected),
                "sequence_tokens": sum(r["sequence_tokens"] for r in selected),
                "supervised_tokens": sum(r["supervised_tokens"] for r in selected),
                "mean_update_loss": round(mean(r["loss"] for r in selected), 5),
                "per_task_mean_update_loss": {
                    task: round(mean(r["loss"] for r in selected if r["task"] == task), 5)
                    for task in sorted({r["task"] for r in selected})
                },
            }
        assert Counter(r["task"] for r in rows if r["track"] == "specialization") == plan["new_counts"]
        assert Counter(r["task"] for r in rows if r["track"] == "retention") == plan["replay_counts"]
        summary["arms"][str(start)] = {
            "result": result,
            "restore_state": restoration,
            "training": tracks,
            "mean_update_seconds": round(mean(r["seconds"] for r in rows), 3),
            "total_step_seconds": round(sum(r["seconds"] for r in rows), 3),
            "first_step_seconds": rows[0]["seconds"],
            "other_step_mean_seconds": round(mean(r["seconds"] for r in rows[1:]), 3),
            "legacy_initial": load(arm / f"loss-step-{start:06d}.json")["metrics"]["previous_repaired"],
            "legacy_final": load(arm / f"loss-step-{start + 100:06d}.json")["metrics"]["previous_repaired"],
        }
        paired.append(rows)

    fields = ("sampleId", "familyId", "track", "task", "role", "lr", "sequence_tokens", "supervised_tokens")
    assert all(
        tuple(a[k] for k in fields) == tuple(b[k] for k in fields) for a, b in zip(*paired, strict=True)
    )
    summary["paired_protocol"] = {
        "order_lr_token_counts_identical": True,
        "comparison_rng": "source-specific saved CPU/CUDA RNG states resumed, shared curriculum seed",
        "updates_per_arm": 100,
    }
    return summary


def generation_summary(run):
    report_path = run / "four_arm_comparison.json"
    report = load(report_path)
    report_sha = sha256(report_path)
    assert report["status"] == "complete"
    assert len(report["cases"]) == len(report["results"]) == 17
    assert set(report["summary"]) == set(ARMS)
    for case in report["cases"]:
        outcomes = report["results"][case["sampleId"]]
        assert set(outcomes) == set(ARMS)
        assert len({len(outcomes[arm]["turns"]) for arm in ARMS}) == 1
        for arm in ARMS:
            assert all(t["eos"] and t["tokens"] > 0 and t["raw"] for t in outcomes[arm]["turns"])
    for arm in ARMS:
        assert report["summary"][arm]["turns"] == 20 and report["summary"][arm]["eos_turns"] == 20
        for label, count in (("independent_validation", 8), ("legacy_dev", 18)):
            assert report["losses"][arm][label]["eval_samples"] == count
    assert load(run / "process.json")["stage"] == "gpu_released"
    manifest = run / "holdout_v3" / "manifest.json"
    assert report["manifest_sha256"] == sha256(manifest)
    assert report["legacy_dev_sha256"] == sha256(run / "data" / "legacy_dev.jsonl")
    for filename, digest in report["holdout_hashes"].items():
        assert digest == sha256(manifest.parent / filename)

    protocol = {k: v for k, v in report["protocol"].items() if k != "holdout_path"}
    protocol["behavior_score"] = (
        f"generation report; semantic review is documented separately in {REVIEW_DOC}; no automatic rubric configured"
    )
    summary = {
        "status": "complete",
        "raw_report_sha256": report_sha,
        "protocol": protocol,
        **{
            k: report[k]
            for k in (
                "manifest_sha256",
                "holdout_hashes",
                "legacy_dev_sha256",
                "adapter_digests",
                "losses",
                "summary",
            )
        },
        "arm_steps": dict(zip(ARMS, (120, 220, 220, 320), strict=True)),
        "benchmark_geometry": {
            "behavior_families": 17,
            "behavior_turns_per_arm": 20,
            "independent_loss_families": 8,
            "independent_loss_turns": 9,
            "legacy_loss_families": 18,
            "arm_count": 4,
        },
        "behavior_review_status": f"generation report; separate semantic review not verified in this export; see {REVIEW_DOC}",
    }
    review_path = run / "semantic_review" / "semantic_summary.json"
    if review_path.exists():
        review = load(review_path)
        verdict_path = review_path.parent / "blind_verdict_frozen.json"
        if review["status"] != "complete" or review["comparison_sha256"] != report_sha:
            raise RuntimeError("Semantic summary does not identify this completed generation report.")
        if review["blind_verdict_sha256"] != sha256(verdict_path):
            raise RuntimeError("Semantic summary verdict digest mismatch.")
        assert set(review["summary"]) == set(ARMS)
        assert len(review["records"]) == 68
        for arm in ARMS:
            assert review["summary"][arm]["families_total"] == 17
            assert review["summary"][arm]["turns_total"] == 20
        summary["behavior_review_status"] = (
            f"generation report; same-reviewer anonymized semantic review completed separately; see {REVIEW_DOC}"
        )
        summary["semantic_review"] = {
            "report": REVIEW_DOC,
            "comparison_sha256": review["comparison_sha256"],
            "blind_verdict_sha256": review["blind_verdict_sha256"],
            "method": review["method"],
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, required=True, help="project data directory containing the frozen run"
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "evaluation")
    args = parser.parse_args()
    run = args.run.resolve()
    output = args.out_dir.resolve()
    artifacts = {
        "t058_agent_capabilities_round2_training_summary.json": training_summary(run),
        "t058_agent_capabilities_round2_four_arm_summary.json": generation_summary(run),
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, artifact in artifacts.items():
        path = output / filename
        path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()

"""Build a compact audit from actual GPU logs and hash-bound answer reviews.

No utterances, private paths or model files go into the checked-in summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x.strip()]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def training(previous, run):
    control = previous / "arm-s120"
    patched = run / "corrected-s120"
    before, after = [read(f / "training_result.json") for f in (control, patched)]
    plan_sha = sha(previous / "data/plan.json")
    for branch, info in ((control, before), (patched, after)):
        require(
            info["status"] == "completed" and info["last_step"] == 220 and info["optimizer_steps"] == 100,
            "incomplete run",
        )
        require(info["plan_sha256"] == plan_sha, "training schedule mismatch")
        require(
            sha(branch / "checkpoints/step-000220/adapter_model.safetensors")
            == info["final_checkpoint"]["adapter_safetensors_sha256"],
            "wrong checkpoint",
        )
    preflight = read(run / "encoding/preflight.json")
    require(
        preflight["ordered_train_sha256"] == sha(previous / "data/ordered_train.jsonl"), "corpus mismatch"
    )
    require(
        sha(run / "encoding/encoding_audit.json")
        == after["encoding_audit_sha256"]
        == preflight["encoding_audit_sha256"],
        "encoder audit mismatch",
    )
    audits = read(run / "encoding/encoding_audit.json")
    restored = [read(x / "restore-state.json") for x in (control, patched)]
    for field in ("source_adapter_sha256", "source_manifest_sha256", "origin_step", "plan_sha256"):
        require(restored[0][field] == restored[1][field], f"source mismatch: {field}")
    same_resume_rng = restored[0]["resume_rng_sha256"] == restored[1]["resume_rng_sha256"]
    before_log, after_log = [rows(x / "steps.jsonl") for x in (control, patched)]
    require(len(before_log) == len(after_log) == len(audits) == 100, "row count mismatch")
    for index, (a, b, audit) in enumerate(zip(before_log, after_log, audits, strict=True), start=121):
        require(
            a["global_step"] == index == b["global_step"]
            and a["sampleId"] == b["sampleId"] == audit["sampleId"]
            and a["lr"] == b["lr"],
            f"different update at {index}",
        )
        require(
            a["supervised_tokens"] == audit["original_supervised_tokens"]
            and b["supervised_tokens"] == audit["new_supervised_tokens"],
            "mask counts mismatch",
        )
        require(
            audit["mask_consistent"] and all(math.isfinite(b[k]) for k in ("loss", "grad_norm")),
            "training check failed",
        )
    no_tools = [item for item in audits if item["encoding"] == "per_turn_inference_prefix"]
    require(len(no_tools) == 80, "changed specialization split")
    require(all(item["unchanged"] for item in audits if item not in no_tools), "replay changed")
    require(
        all(t["generation_prefix_matches"] for item in no_tools for t in item["turns"]), "prefix mismatch"
    )
    losses = {}
    for name, root in [("old_encoding", control), ("corrected", patched)]:
        losses[name] = {}
        for step in (120, 220):
            entry = read(root / f"loss-step-{step:06d}.json")
            metric = entry["metrics"]["previous_repaired"]
            require(entry["step"] == step and metric["eval_samples"] == 18, "legacy set mismatch")
            losses[name][str(step)] = metric["mean_loss"]
    return {
        "plan_sha256": plan_sha,
        "source_sha256": restored[0]["source_adapter_sha256"],
        "matched_examples_and_learning_rates": len(after_log),
        "same_restored_rng": same_resume_rng,
        "optimizer_state_count": after["final_optimizer_state_count"],
        "encoding_counts": preflight["encoding_counts"],
        "specialist_turns": sum(len(i["turns"]) for i in no_tools),
        "prefix_targets_removed": sum(i["original_supervised_think_tokens"] for i in no_tools),
        "supervised_tokens": [sum(r["supervised_tokens"] for r in log) for log in (before_log, after_log)],
        "corrected_checkpoint_sha256": after["final_checkpoint"]["adapter_safetensors_sha256"],
        "training_seconds": after["program_elapsed_seconds"],
        "peak_gpu_mib": after["peak_gpu_allocated_mib"],
        "parameters": after["parameter_delta_from_process_start"],
        "legacy_loss_diagnostic_only": losses,
    }


def review(run, study):
    folder = run / ("review-" + study)
    manifest = read(folder / "manifest.json")
    scored = read(folder / "scored.json")
    require(scored["status"] == "complete", "incomplete review")
    require(scored["manifest_sha256"] == sha(folder / "manifest.json"), "review manifest changed")
    require(scored["review_sha256"] == sha(folder / "reviews.json"), "review changed")
    for key, filename in (("mapping", "mapping.json"), ("package", "package.json")):
        require(manifest[key + "_sha256"] == sha(folder / filename), f"{key} changed")
    answer_file = run / (study + ".json")
    compact = study == "fresh" and (run / "fresh-compact.json").exists()
    if compact:
        answer_file = run / "fresh-compact.json"
    answers = read(answer_file)
    require(manifest["answers_sha256"] == sha(answer_file), "answers changed")
    if compact:
        require(answers["protocol"]["control_answers_sha256"] == sha(run / "fresh.json"), "wrong controls")
        require(answers["protocol"]["supplement_plan_sha256"] == sha(run / "compact-plan.json"), "plan drift")
        for sid, variants in read(run / "fresh.json")["results"].items():
            require(all(answers["results"][sid][k] == v for k, v in variants.items()), "control changed")
    require(
        answers["status"] == "complete" and answers["cases_sha256"] == manifest["cases_sha256"],
        "case mismatch",
    )
    expect = (10, 14) if study == "fresh" else (17, 20)
    require(set(answers["protocol"]["arms"]) == set(scored["summary"]), "different arms")
    for arm, score in scored["summary"].items():
        require((score["families_total"], score["turns_total"]) == expect, "denominator changed")
        actual = [x for x in scored["records"] if x["arm"] == arm]
        require(
            len(actual) == len({x["sampleId"] for x in actual}) == expect[0], "duplicate or missing family"
        )
        require(
            sum(all(t["pass"] for t in x["turns"]) for x in actual) == score["families_passed"], "bad total"
        )
        followups = [t for r in actual for t in r["turns"][1:]]
        score["followups_passed"] = sum(t["pass"] for t in followups)
        score["followups_total"] = len(followups)
    if study == "prompts":
        contrasts = [
            (key + "_original", key + "_" + variant)
            for key in ("source120", "from220plus100")
            for variant in ("receipt", "coverage")
        ]
    else:
        contrasts = [
            (key + "_original", "corrected_original") for key in ("source120", "from120plus100", "base")
        ]
        if compact:
            contrasts.extend((k + "_original", k + "_compact") for k in ("base", "corrected"))
            contrasts.append(("base_compact", "corrected_compact"))
    changes = {}
    for a, b in contrasts:
        paired = {}
        for item in scored["records"]:
            paired.setdefault(item["sampleId"], {})[item["arm"]] = item["family_pass"]
        changes[a + " -> " + b] = {
            "improved": [key for key, row in paired.items() if not row[a] and row[b]],
            "regressed": [key for key, row in paired.items() if row[a] and not row[b]],
            "same": sum(row[a] == row[b] for row in paired.values()),
            "identical_dialogues": sum(
                all(
                    (t["raw"], t["eos"]) == (u["raw"], u["eos"])
                    for t, u in zip(row[a]["turns"], row[b]["turns"], strict=True)
                )
                for row in answers["results"].values()
            ),
        }
    return {
        "cases_sha256": manifest["cases_sha256"],
        "answers_sha256": manifest["answers_sha256"],
        "review_sha256": scored["review_sha256"],
        "scored_sha256": sha(folder / "scored.json"),
        "protocol": answers["protocol"],
        "generation": answers["summary"],
        "scores": scored["summary"],
        "paired": changes,
        **(
            {"streaming_replay_matched_turns": answers["streaming_replay_matched_turns"]}
            if "streaming_replay_matched_turns" in answers
            else {}
        ),
        **({"gold_history_validation": answers["gold_history_validation"]} if study == "encoding" else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = {
        "scope": "Development only. Live greedy histories without tools. Family pass requires every turn and EOS.",
        "training": training(args.previous, args.run),
        "overlap": read(args.run / "fresh-overlap.json"),
        "studies": {s: review(args.run, s) for s in ("prompts", "encoding", "fresh")},
    }
    require(
        data["overlap"]["fresh_sha256"] == data["studies"]["fresh"]["cases_sha256"], "wrong audited cases"
    )
    for study in ("encoding", "fresh"):
        arms = data["studies"][study]["protocol"]["arms"]
        for label in {v["clause"] for v in arms.values()}:
            require(
                len({v["system_sha256"] for v in arms.values() if v["clause"] == label}) == 1,
                "system not held fixed",
            )
        for key, arm in arms.items():
            if key.endswith("_compact"):
                require(
                    arm["adapter_sha256"]
                    == arms[key.removesuffix("_compact") + "_original"]["adapter_sha256"],
                    "supplement changed weights",
                )
        require(arms["base_original"]["adapter_sha256"] is None, "base control used adapter")
        require(
            data["studies"][study]["protocol"]["arms"]["corrected_original"]["adapter_sha256"]
            == data["training"]["corrected_checkpoint_sha256"],
            "incorrect weights",
        )
    require(
        data["studies"]["encoding"]["cases_sha256"] == data["studies"]["prompts"]["cases_sha256"],
        "different original development cases",
    )
    require(
        data["studies"]["fresh"]["cases_sha256"] != data["studies"]["encoding"]["cases_sha256"],
        "repeat of previous cases",
    )
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()

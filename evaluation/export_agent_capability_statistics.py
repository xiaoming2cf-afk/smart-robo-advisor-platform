"""Export aggregate statistics only from a completed capability run."""
import argparse
import json
from pathlib import Path

KEYS = ("real_optimizer_updates", "distinct_training_families", "aggregate_training", "training_tracks",
        "sample_counts_by_track_and_task", "new_sample_counts_by_role", "learning_rate",
        "first_optimizer_step_seconds", "subsequent_optimizer_step_mean_seconds",
        "training_wall_seconds_to_result_write", "evaluation_wall_seconds_to_gpu_release",
        "losses_by_checkpoint", "final_loss_changes", "behavior_protocol", "peak_gpu_allocated_mib",
        "parameter_delta")
GEN = ("user_turns", "eos_turns", "automated_turn_passes", "turns_missing_concept_groups", "tokens",
       "truncated_or_not_eos_turns", "mean_tokens_per_turn", "generation_batches",
       "mean_tokens_per_batch_total", "generation_seconds_sum", "generation_tokens_per_second")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    source = json.loads((a.run / "run_statistics.json").read_text(encoding="utf-8-sig"))
    result = {k: source[k] for k in KEYS}
    result["paired_generation"] = {arm: {k: values[k] for k in GEN}
                                  for arm, values in source["paired_generation"].items()}
    a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
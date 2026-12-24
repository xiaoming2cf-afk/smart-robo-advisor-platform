"""Recheck completed synthetic dev traces on CPU, without changing the source report."""
import argparse
import hashlib
import json
from pathlib import Path

from compare_tool_specialization import grade


def recheck(archive: Path, dev: Path) -> dict:
    data = dev.read_bytes()
    original = archive.read_bytes()
    report = json.loads(original)
    if report["heldout_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("The development file does not match the recorded evaluation.")
    cases = {row["sampleId"]: row for row in map(json.loads, data.decode("utf-8-sig").splitlines())}
    results = report["results"]
    if not results or set(results) != {c["sampleId"] for c in report["cases"]}:
        raise ValueError("Incomplete case set")
    summary = {}
    for arm in ("step120", "specialized"):
        previous = current = turns = total = 0
        flagged = []
        for sample_id, pair in results.items():
            recorded = pair[arm]
            previous += int(recorded["family_pass"])
            passed = []
            for ref, observed in zip(cases[sample_id]["evaluation_turns"], recorded["turns"], strict=True):
                checks = grade(ref, observed["trace"], observed["final"], observed["checks"]["ended_with_eos"])
                total += 1
                turns += int(checks["full_pass"])
                passed.append(checks["full_pass"])
                if checks["condition_issues"]:
                    flagged.append({"sampleId": sample_id, "turn": len(passed), "issues": checks["condition_issues"]})
            current += int(bool(passed) and all(passed))
        summary[arm] = {
            "families": len(results), "original_pass": previous, "rechecked_pass": current,
            "turns": total, "rechecked_turns_pass": turns, "flags": flagged,
        }
    return {"trace_sha256": hashlib.sha256(original).hexdigest(), "heldout_sha256": report["heldout_sha256"],
            "replay_only": True, "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dev", type=Path)
    paths = parser.parse_args()
    print(json.dumps(recheck(paths.archive, paths.dev), ensure_ascii=False, indent=2))

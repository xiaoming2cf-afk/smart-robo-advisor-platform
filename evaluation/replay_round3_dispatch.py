"""Check the read-only dispatch rule on frozen raw answers. Never regrade or rewrite answers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.agents.local_runtime import _verify_response_against_receipts
from backend.agents.local_tool_control import DISPATCH_NOT_CONFIRMED


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def replay(root):
    results = {}
    for key, name in (("prompts", "prompts"), ("encoding", "encoding"), ("fresh", "fresh-compact")):
        folder = root / ("review-" + key)
        meta = read(folder / "manifest.json")
        cases = Path(meta["cases_path"])
        file = root / (name + ".json")
        if digest(cases) != meta["cases_sha256"] or digest(file) != meta["answers_sha256"]:
            raise ValueError("review inputs changed")
        frozen = read(file)
        arms = frozen["protocol"]["arms"]
        matches = {k: [] for k in arms}
        count = 0
        for line in cases.read_text(encoding="utf8").splitlines():
            record = json.loads(line)
            sid = record["sampleId"]
            prev = []
            for turn, pair in enumerate(record["evaluation_turns"]):
                for arm in arms:
                    raw = frozen["results"][sid][arm]["turns"][turn]["raw"]
                    passed, issues, fallback = _verify_response_against_receipts(
                        user_query=pair["prompt"], model_text=raw,
                        previous_user_text="\n".join(prev), receipts=[],
                    )
                    if DISPATCH_NOT_CONFIRMED in issues:
                        if passed or not fallback or fallback == raw:
                            raise ValueError("statement passed through")
                        matches[arm].append({"case": sid, "turn": turn + 1})
                prev.append(pair["prompt"])
                count += 1
        if any(x["turns"] != count for x in frozen["summary"].values()):
            raise ValueError("incomplete replay")
        results[key] = {"turns_per_arm": count, "flagged": matches, "answers_sha256": digest(file)}
    return {
        "scope": "CPU replay of raw text, without tools. Counts are triggers, not model passes or a recall estimate.",
        "rule_sha256": digest(ROOT / "backend/agents/local_tool_control.py"),
        "studies": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.run)
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    for key, study in result["studies"].items():
        print(key, {k: v for k, v in study["flagged"].items() if v})

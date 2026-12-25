"""Audit frozen development prompts, never loading any sealed sets or answer keys."""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]


def norm(text, mask=False):
    text = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    return re.sub(r"\d+(?:\.\d+)?", "<NUM>", text) if mask else text


def read(path):
    data = path.read_bytes()
    return (
        [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()],
        hashlib.sha256(data).hexdigest(),
    )


def prompts(rows):
    for record in rows:
        if "evaluation_turns" in record:
            yield from (turn["prompt"] for turn in record["evaluation_turns"])
        else:
            for msg in record.get("messages", []):
                if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                    yield msg["content"]


def audit(previous, run):
    archive = previous.parent / "运行记录/t058-agent-capabilities"
    sources = {
        "v2_training": ROOT / "training/artifacts/starter_corpus/v2_train.jsonl",
        "v2_repaired": ROOT / "训练集/03_remediated_v2/v2_remediated_train.jsonl",
        "v2_dev": ROOT / "training/artifacts/starter_corpus/v2_dev.jsonl",
        "first_train": archive / "data-reviewed/train.jsonl",
        "first_loss": archive / "data-reviewed/loss_dev.jsonl",
        "first_behavior": archive / "data-reviewed/behavior.jsonl",
        "first_strict": archive / "strict-holdout-reviewed/strict_holdout.jsonl",
        "round2_ordered": previous / "data/ordered_train.jsonl",
        "legacy_dev": previous / "data/legacy_dev.jsonl",
        "round2_behavior": previous / "holdout_v3/behavior.jsonl",
        "round2_loss": previous / "holdout_v3/validation.jsonl",
    }
    rows, sha = read(run / "fresh/behavior.jsonl")
    if json.loads((run / "fresh/manifest.json").read_text(encoding="utf-8"))["behavior_sha256"] != sha:
        raise ValueError("different fresh cases")
    questions = list(prompts(rows))
    actual = [m["content"] for r in rows for m in r["messages"] if m["role"] == "user"]
    expected = Counter({k: 2 for k in ("understand", "revise", "risk", "committee", "explain")})
    if (
        questions != actual
        or len(questions) != 14
        or len({norm(q, True) for q in questions}) != 14
        or len({r["familyId"] for r in rows}) != 10
        or Counter(r["task"] for r in rows) != expected
    ):
        raise ValueError("unexpected new question dimensions")
    result = {
        "fresh_sha256": sha,
        "families": len(rows),
        "turns": len(questions),
        "sources": {},
        "scope": "User prompts only. Text comparison cannot establish semantic independence.",
    }
    question_texts = {norm(q) for q in questions}
    masked = [norm(q, True) for q in questions]
    for name, path in sources.items():
        old, checksum = read(path)
        queries = list(prompts(old))
        if not queries:
            raise ValueError(f"no prompts found: {name}")
        prior = {norm(q, True) for q in queries}
        similarity = 0
        for a in masked:
            for b in prior:
                seq = SequenceMatcher(None, a, b, autojunk=False)
                if seq.real_quick_ratio() > similarity and seq.quick_ratio() > similarity:
                    similarity = max(similarity, seq.ratio())
        result["sources"][name] = {
            "sha256": checksum,
            "rows": len(old),
            "prompts": len(queries),
            "exact": len(question_texts & {norm(q) for q in queries}),
            "numbers_masked": len(set(masked) & prior),
            "max_masked_character_similarity": round(similarity, 4),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.previous, args.run)
    output = args.run / "fresh-overlap.json"
    data = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if output.exists():
        if json.loads(output.read_text(encoding="utf-8")) != report:
            raise ValueError("existing report differs")
    else:
        with output.open("x", encoding="utf-8", newline="\n") as f:
            f.write(data)
    print(output)
    for key, source in report["sources"].items():
        print(
            key,
            source["prompts"],
            source["exact"],
            source["numbers_masked"],
            source["max_masked_character_similarity"],
        )
    if any(s["numbers_masked"] for s in report["sources"].values()):
        raise SystemExit("collision with development or training prompts")

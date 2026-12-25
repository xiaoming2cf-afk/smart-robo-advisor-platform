"""Run the frozen development prompts through the read-only product API.

This checks routing, attribution, trace completeness and absence of actions.
It does not reuse prior scores or grade semantic quality. The local transcript
places each actual answer next to the original rubric for separate inspection.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATASETS = {
    "round2": (
        "agent_capabilities_round2_20261224/holdout_v3/behavior.jsonl",
        "e30aadf304c01e869d61fe6e2d5ddf75fc0e8112d886d22f79c2b73ee19f8e8b",
        17,
        20,
    ),
    "round3": (
        "agent_capabilities_round3_20261225/fresh/behavior.jsonl",
        "4493a88839705fdef02e3e0b12dad26a2b1a7995d923af3d758a95b605c0335f",
        10,
        14,
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def requestor(port):
    if port is not None:
        if not 1 <= port <= 65535:
            raise ValueError("invalid loopback port")
        opener = build_opener(ProxyHandler({}))

        def send(payload):
            request = Request(
                f"http://127.0.0.1:{port}/api/agents/chat",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with opener.open(request, timeout=40) as response:
                return json.load(response)

    else:
        from fastapi.testclient import TestClient
        from backend.main import app

        client = TestClient(app)

        def send(payload):
            response = client.post("/api/agents/chat", json=payload)
            response.raise_for_status()
            return response.json()

    return send


def replay(send, rows):
    records, elapsed = [], []
    for row in rows:
        # No original answers, roles, case identifiers, rubrics or model scores go into the endpoint.
        history = []
        for number, turn in enumerate(row["evaluation_turns"], 1):
            payload = {"query": turn["prompt"], "messages": history, "preferBusinessReview": True}
            tick = time.perf_counter()
            result = send(payload)
            elapsed.append(round((time.perf_counter() - tick) * 1000, 3))
            review = result.get("businessReview") or {}
            sources = review.get("sourceTurns", [])
            checks = {
                "policy": bool(review.get("policy")) and result.get("answerSource") == "business_rules",
                "source": (
                    result.get("executionMode") == "rules"
                    and not result.get("modelAvailable")
                    and not result.get("rawModelOutput")
                    and not result.get("toolCalls")
                    and not result.get("toolReceipts")
                    and not result.get("evidenceIds")
                ),
                "nonempty": all(
                    result.get(k) and review.get(k) == result[k] for k in ("summaryCn", "contentCn")
                ),
                "no_actions": result.get("actions") == [] and review.get("state", {}).get("mutated") is False,
                "inputs": bool(sources)
                and sources[-1] == number
                and sources == sorted(set(sources))
                and all(1 <= i <= number for i in sources),
            }
            history += [
                {"role": "user", "content": turn["prompt"]},
                {"role": "assistant", "content": result["contentCn"]},
            ]
            records.append(
                {
                    "id": row["sampleId"],
                    "task": row["task"],
                    "turn": number,
                    "prompt": turn["prompt"],
                    "criteria": turn["semantic_criteria"],
                    "forbidden": turn.get("disallowed_claims", []),
                    "review": review,
                    "checks": checks,
                    "elapsedMs": elapsed[-1],
                }
            )
    return records, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(r"E:\曜金智投资料"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, help="Send to this loopback port instead of FastAPI TestClient.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    send = requestor(args.port)
    summary = {
        "scope": "API review routing and provenance only, no automatic semantic grading",
        "transport": "local HTTP" if args.port else "FastAPI TestClient",
        "datasets": {},
    }
    trace = []
    for dataset, (relative, checksum, families, turns) in DATASETS.items():
        path = args.archive / relative
        if digest(path) != checksum:
            raise ValueError(f"frozen input changed: {dataset}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != families or len({row["sampleId"] for row in rows}) != families:
            raise ValueError(f"family mismatch: {dataset}")
        results, timings = replay(send, rows)
        if len(results) != turns:
            raise ValueError(f"turn mismatch: {dataset}")
        incomplete = [r["id"] for r in results if not all(r["checks"].values())]
        summary["datasets"][dataset] = {
            "sha256": checksum,
            "families": families,
            "turns": turns,
            "traceable_turns": turns - len(incomplete),
            "incomplete": incomplete,
            "policies": dict(Counter(r["review"].get("policy", "unmatched") for r in results)),
            "median_ms": round(statistics.median(timings), 3),
            "max_ms": max(timings),
        }
        trace.extend(results)
    evidence = args.out / "reviews.jsonl"
    with evidence.open("x", encoding="utf8", newline="\n") as stream:
        for r in trace:
            stream.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary["trace_sha256"] = digest(evidence)
    with (args.out / "summary.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False))
    if any(data["incomplete"] for data in summary["datasets"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

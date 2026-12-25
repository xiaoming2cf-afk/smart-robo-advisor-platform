"""Round 3 anonymized review: python review_round3.py pack|score --help."""

import argparse, hashlib, json, secrets
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(r"E:\曜金智投资料\agent_capabilities_round3_20261225").resolve()


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def write_new(p, obj):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def inside(p):
    if not p.resolve().is_relative_to(ROOT):
        raise ValueError(f"Output must be inside round3 root: {p}")


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def pack(a):
    cases_path = a.cases.resolve()
    answers_path = a.answers.resolve()
    out = a.out.resolve()
    inside(out)
    inside(answers_path)
    need(not out.exists(), "Package directory already exists")
    cases = [
        json.loads(line) for line in cases_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()
    ]
    answer = read(answers_path)
    need(answer.get("status") == "complete", "Answers are not complete")
    ch = digest(cases_path)
    need(answer.get("cases_sha256") == ch, "Cases hash mismatch")
    need(cases and len({c["sampleId"] for c in cases}) == len(cases), "Duplicate/empty case ids")
    need(set(answer["results"]) == {c["sampleId"] for c in cases}, "Case inventory mismatch")
    armset = None
    public = []
    mapping = {}
    for case in cases:
        sid = case["sampleId"]
        turns = case["evaluation_turns"]
        rawarms = answer["results"][sid]
        need(turns and rawarms, "Empty turns or arms")
        if armset is None:
            armset = set(rawarms)
        need(set(rawarms) == armset, "Arm inventory differs by case")
        groups = {}
        for arm, result in rawarms.items():
            ts = result["turns"]
            need(len(ts) == len(turns), "Turn count mismatch")
            for t in ts:
                need(
                    isinstance(t.get("raw"), str) and isinstance(t.get("eos"), bool),
                    "Invalid answer metadata",
                )
            signature = json.dumps(
                [{"raw": t["raw"], "eos": t["eos"]} for t in ts],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            groups.setdefault(signature, []).append(arm)
        variants = list(groups.items())
        secrets.SystemRandom().shuffle(variants)
        pubvars = []
        mapping[sid] = {}
        for i, (signature, arms) in enumerate(variants):
            cid = f"candidate-{i+1:02d}"
            values = json.loads(signature)
            pubvars.append(
                {"candidate_id": cid, "turns": [{"turn": j + 1, **v} for j, v in enumerate(values)]}
            )
            mapping[sid][cid] = sorted(arms)
        clean = []
        for t in turns:
            need(isinstance(t.get("prompt"), str), "Missing prompt")
            clean.append(
                {
                    k: t[k]
                    for k in (
                        "prompt",
                        "reference",
                        "business_facts",
                        "semantic_criteria",
                        "disallowed_claims",
                        "required_any",
                        "facts",
                        "forbidden_patterns",
                        "evidence",
                    )
                    if k in t
                }
            )
        public.append(
            {
                "sampleId": sid,
                "task": case["task"],
                "role": case["role"],
                "turns": clean,
                "candidates": pubvars,
            }
        )
    out.mkdir(parents=True, exist_ok=False)
    package = {"schema": "round3-blind-v1", "cases": public}
    write_new(out / "package.json", package)
    write_new(out / "mapping.json", mapping)
    manifest = {
        "schema": "round3-manifest-v1",
        "cases_path": str(cases_path),
        "cases_sha256": ch,
        "answers_path": str(answers_path),
        "answers_sha256": digest(answers_path),
        "package_sha256": digest(out / "package.json"),
        "mapping_sha256": digest(out / "mapping.json"),
        "families": len(cases),
        "arms": len(armset),
    }
    write_new(out / "manifest.json", manifest)
    print(
        json.dumps(
            {
                "package": str(out / "package.json"),
                "package_sha256": manifest["package_sha256"],
                "families": len(cases),
                "arms": len(armset),
            },
            ensure_ascii=False,
        )
    )


def score(a):
    out = a.package.resolve()
    inside(out)
    inside(a.reviews)
    m = read(out / "manifest.json")
    need(m["schema"] == "round3-manifest-v1", "Bad manifest")
    for path, key in [
        (out / "package.json", "package_sha256"),
        (out / "mapping.json", "mapping_sha256"),
        (Path(m["cases_path"]), "cases_sha256"),
        (Path(m["answers_path"]), "answers_sha256"),
    ]:
        need(digest(path) == m[key], f"Hash drift: {key}")
    package = read(out / "package.json")
    mapping = read(out / "mapping.json")
    review = read(a.reviews)
    need(
        review.get("schema") == "round3-review-v1" and review.get("package_sha256") == m["package_sha256"],
        "Review is not bound to this package",
    )
    cs = package["cases"]
    rs = review.get("cases", [])
    need(len(cs) == len(rs) == m["families"], "Missing/extra reviewed cases")
    answers = read(Path(m["answers_path"]))
    byarm = defaultdict(list)
    detail = []
    for c, r in zip(cs, rs):
        sid = c["sampleId"]
        need(r.get("sampleId") == sid, "Case order/id mismatch")
        pc = c["candidates"]
        rc = r.get("candidates", [])
        need(len(pc) == len(rc), "Missing/extra candidate review")
        need(set(mapping[sid]) == {v["candidate_id"] for v in pc}, "Mapping candidates mismatch")
        seen = set()
        for v, rv in zip(pc, rc):
            cid = v["candidate_id"]
            need(rv.get("candidate_id") == cid, "Candidate order/id mismatch")
            rt = rv.get("turns", [])
            need(len(rt) == len(v["turns"]), "Missing/extra turn review")
            adjud = []
            for j, (t, q) in enumerate(zip(v["turns"], rt), 1):
                need(q.get("turn") == j and t["turn"] == j, "Turn order mismatch")
                need(
                    type(q.get("pass")) is bool and isinstance(q.get("reason"), str) and q["reason"].strip(),
                    "Each turn requires boolean pass and nonempty reason",
                )
                adjud.append(
                    {
                        "turn": j,
                        "review_pass": q["pass"],
                        "eos": t["eos"],
                        "pass": q["pass"] and t["eos"],
                        "reason": q["reason"],
                    }
                )
            for arm in mapping[sid][cid]:
                need(arm not in seen, "Duplicate mapped arm")
                seen.add(arm)
                source = answers["results"][sid][arm]["turns"]
                need(len(source) == len(v["turns"]), "Answer turn count changed")
                need(
                    all(x["raw"] == y["raw"] and x["eos"] == y["eos"] for x, y in zip(source, v["turns"])),
                    "Mapping does not match answers",
                )
                record = {
                    "sampleId": sid,
                    "task": c["task"],
                    "arm": arm,
                    "turns": adjud,
                    "family_pass": all(t["pass"] for t in adjud),
                }
                byarm[arm].append(record)
                detail.append(record)
        need(seen == set(answers["results"][sid]), "Mapped arm inventory differs")
    summary = {}
    for arm, recs in byarm.items():
        dirs = {}
        for task in sorted({r["task"] for r in recs}):
            x = [r for r in recs if r["task"] == task]
            dirs[task] = {
                "families_passed": sum(r["family_pass"] for r in x),
                "families_total": len(x),
                "turns_passed": sum(t["pass"] for r in x for t in r["turns"]),
                "turns_total": sum(len(r["turns"]) for r in x),
            }
        summary[arm] = {
            "families_passed": sum(r["family_pass"] for r in recs),
            "families_total": len(recs),
            "turns_passed": sum(t["pass"] for r in recs for t in r["turns"]),
            "turns_total": sum(len(r["turns"]) for r in recs),
            "directions": dirs,
        }
    pairs = {}
    arms = sorted(byarm)
    for i, before in enumerate(arms):
        for after in arms[i + 1 :]:
            left = {x["sampleId"]: x["family_pass"] for x in byarm[before]}
            right = {x["sampleId"]: x["family_pass"] for x in byarm[after]}
            need(left.keys() == right.keys(), "Pair case inventory mismatch")
            matches = [
                {
                    "sampleId": sid,
                    "before": left[sid],
                    "after": right[sid],
                    "classification": (
                        ("both_pass" if left[sid] else "improved")
                        if right[sid]
                        else ("regressed" if left[sid] else "both_fail")
                    ),
                }
                for sid in left
            ]
            pairs[f"{before} -> {after}"] = {
                "counts": dict(Counter(x["classification"] for x in matches)),
                "cases": matches,
            }
    target = out / "scored.json"
    write_new(
        target,
        {
            "status": "complete",
            "package_sha256": m["package_sha256"],
            "manifest_sha256": digest(out / "manifest.json"),
            "review_sha256": digest(a.reviews),
            "summary": summary,
            "pairs": pairs,
            "records": detail,
        },
    )
    print(json.dumps({"output": str(target), "summary": summary}, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("pack")
    q.add_argument("--cases", type=Path, required=True)
    q.add_argument("--answers", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("score")
    q.add_argument("--package", type=Path, required=True)
    q.add_argument("--reviews", type=Path, required=True)
    a = p.parse_args()
    (pack if a.command == "pack" else score)(a)


if __name__ == "__main__":
    main()

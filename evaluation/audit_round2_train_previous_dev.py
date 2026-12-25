import json, re, unicodedata, hashlib, difflib
from pathlib import Path

base = Path(r"E:\曜金智投资料\运行记录\t058-agent-capabilities")
train = Path(r"E:\曜金智投资料\agent_capabilities_round2_20261224\data\ordered_train.jsonl")
out = train.parent / "previous_development_collision_audit.json"
files = [base / d / (n + ".jsonl") for d in ("data", "data-reviewed") for n in ("behavior", "loss_dev")] + [
    base / d / "strict_holdout.jsonl" for d in ("strict-holdout", "strict-holdout-reviewed")
]


def load(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def norm(s, mask=False):
    s = "".join(unicodedata.normalize("NFKC", s).split()).casefold().split("程序证据（当前情形只读核验）")[0]
    return re.sub(r"\d+(?:\.\d+)?", "<NUM>", s) if mask else s


rows = load(train)
assert len(rows) == 100
result = {
    "train_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
    "train_rows": 100,
    "files": {},
    "note": "Rows use 1-based train line numbers. Similarity threshold 0.8 is a screening heuristic, not a semantic overlap ruling; no sealed blind accessed.",
}
for path in files:
    old = load(path)
    records = {}
    for role in ("user", "assistant"):
        targets = [
            (j, norm(m["content"], True), norm(m["content"]))
            for j, r in enumerate(old, 1)
            for m in r.get("messages", [])
            if m.get("role") == role and isinstance(m.get("content"), str)
        ]
        exact = []
        masked = []
        near = []
        for i, r in enumerate(rows, 1):
            for m in r.get("messages", []):
                if m.get("role") != role or not isinstance(m.get("content"), str):
                    continue
                txt = norm(m["content"])
                mask = norm(m["content"], True)
                for j, ot, oe in targets:
                    if txt == oe:
                        exact.append([i, j])
                    if mask == ot:
                        masked.append([i, j])
                    elif len(mask) > 20 and len(ot) > 20:
                        score = difflib.SequenceMatcher(None, mask, ot, autojunk=False).ratio()
                        if score >= 0.8:
                            near.append([i, j, round(score, 4)])
        records[role] = {"exact": exact, "number_masked_exact": masked, "number_masked_similarity_0_8": near}
    result["files"][str(path)] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(old),
        "matches": records,
    }
out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(
    json.dumps(
        {
            str(k): {
                role: {kind: len(v) for kind, v in entry.items()} for role, entry in z["matches"].items()
            }
            for k, z in result["files"].items()
        },
        ensure_ascii=False,
    )
)

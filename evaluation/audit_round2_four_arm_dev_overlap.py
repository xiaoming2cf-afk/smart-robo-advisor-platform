import json, re, unicodedata, hashlib, difflib
from pathlib import Path

root = Path(r"E:\曜金智投资料\agent_capabilities_round2_20261224")
previous = Path(r"E:\曜金智投资料\运行记录\t058-agent-capabilities")
train = root / "data" / "ordered_train.jsonl"
files = (
    [previous / d / (n + ".jsonl") for d in ("data", "data-reviewed") for n in ("behavior", "loss_dev")]
    + [previous / d / "strict_holdout.jsonl" for d in ("strict-holdout", "strict-holdout-reviewed")]
    + [
        root / "data" / "legacy_dev.jsonl",
        Path(r"E:\智能投顾平台\training\artifacts\starter_corpus\v2_dev.jsonl"),
    ]
)


def load(p):
    return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def norm(s, mask=False):
    s = "".join(unicodedata.normalize("NFKC", s).split()).casefold().split("程序证据（当前情形只读核验）")[0]
    return re.sub(r"\d+(?:\.\d+)?", "<NUM>", s) if mask else s


rows = load(train)
assert len(rows) == 100
out = {
    "training_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
    "training_rows": len(rows),
    "method": "Compare nonempty user/assistant messages; NFKC, whitespace removed, casefold; exact, number-masked equality, and number-masked SequenceMatcher >= 0.8 for strings longer than 20 characters. Indices are 1-based; pairs are message matches, not unique rows. This does not establish semantic isolation. No sealed blind accessed.",
    "sources": {},
}
for path in files:
    if not path.is_file():
        out["sources"][str(path)] = {"missing": True}
        continue
    old = load(path)
    result = {}
    for role in ("user", "assistant"):
        targets = [
            (j, norm(m["content"]), norm(m["content"], True))
            for j, r in enumerate(old, 1)
            for m in r.get("messages", [])
            if m.get("role") == role and isinstance(m.get("content"), str) and norm(m["content"])
        ]
        hit = {"exact": [], "number_masked_exact": [], "number_masked_similarity_at_least_0_8": []}
        for i, r in enumerate(rows, 1):
            for m in r.get("messages", []):
                if m.get("role") != role or not isinstance(m.get("content"), str):
                    continue
                raw = norm(m["content"])
                masked = norm(m["content"], True)
                if not raw:
                    continue
                for j, reference, reference_masked in targets:
                    if raw == reference:
                        hit["exact"].append([i, j])
                    if masked == reference_masked:
                        hit["number_masked_exact"].append([i, j])
                    elif len(masked) > 20 and len(reference_masked) > 20:
                        score = difflib.SequenceMatcher(
                            None, masked, reference_masked, autojunk=False
                        ).ratio()
                        if score >= 0.8:
                            hit["number_masked_similarity_at_least_0_8"].append([i, j, round(score, 4)])
        result[role] = hit
    out["sources"][str(path)] = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(old),
        "matches": result,
    }
p = root / "semantic_review" / "development_overlap_audit.json"
p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(
    json.dumps(
        {
            Path(k).name: {
                role: {t: len(v) for t, v in matches.items()}
                for role, matches in entry.get("matches", {}).items()
            }
            for k, entry in out["sources"].items()
        },
        ensure_ascii=False,
    )
)

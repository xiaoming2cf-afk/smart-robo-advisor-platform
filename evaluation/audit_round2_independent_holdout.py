import argparse, hashlib, json, re, unicodedata, difflib
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--new-training", type=Path)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--holdout", type=Path, required=True)
a = p.parse_args()
base = Path(r"E:\曜金智投资料\运行记录\t058-agent-capabilities")
hold = a.holdout
old = [
    base / d / (n + ".jsonl") for d in ("data", "data-reviewed") for n in ("train", "loss_dev", "behavior")
] + [base / d / "strict_holdout.jsonl" for d in ("strict-holdout", "strict-holdout-reviewed")]
if a.new_training:
    old.append(a.new_training)


def load(p):
    with p.open(encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]


def norm(s, mask=False):
    s = "".join(unicodedata.normalize("NFKC", s).split()).casefold().split("程序证据（当前情形只读核验）")[0]
    return re.sub(r"\d+(?:\.\d+)?", "<NUM>", s) if mask else s


def texts(rows, role, mask):
    return [
        norm(m["content"], mask)
        for r in rows
        for m in r.get("messages", [])
        if m.get("role") == role and isinstance(m.get("content"), str)
    ]


news = {n: load(hold / (n + ".jsonl")) for n in ("behavior", "validation")}
result = {
    "inputs": {},
    "comparisons": {},
    "limitations": "Exact and number-masked full-message collision checks do not establish semantic novelty; the highest character similarity is descriptive, not a semantic adjudication. No sealed blind test accessed.",
}
for file in old:
    if not file.is_file():
        result["inputs"][str(file)] = {"missing": True}
        continue
    rows = load(file)
    result["inputs"][str(file)] = {"rows": len(rows), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    for split, rs in news.items():
        z = {}
        for role in ("user", "assistant"):
            for mask in (False, True):
                av = texts(rs, role, mask)
                bv = texts(rows, role, mask)
                bs = set(bv)
                z[role + ("_masked" if mask else "_exact")] = sum(x in bs for x in av)
                if mask and av and bv:
                    z[role + "_max_similarity_masked"] = round(
                        max(
                            difflib.SequenceMatcher(None, x, y, autojunk=False).ratio()
                            for x in av
                            for y in bv
                        ),
                        4,
                    )
        result["comparisons"][split + " vs " + str(file)] = z
# internal splits must also be disjoint by role
result["between_new_splits"] = {
    role
    + ("_masked" if mask else "_exact"): len(
        set(texts(news["behavior"], role, mask)) & set(texts(news["validation"], role, mask))
    )
    for role in ("user", "assistant")
    for mask in (False, True)
}
a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(
    json.dumps(
        {
            "inputs": len(result["inputs"]),
            "collisions": {
                k: v
                for k, v in result["comparisons"].items()
                if any(
                    n
                    for key, n in v.items()
                    if key in ("user_exact", "user_masked", "assistant_exact", "assistant_masked")
                )
            },
            "between_new_splits": result["between_new_splits"],
        },
        ensure_ascii=False,
    )
)

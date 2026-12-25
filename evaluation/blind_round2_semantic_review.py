import json, hashlib, secrets, random
from pathlib import Path

base = Path(r"E:\曜金智投资料\agent_capabilities_round2_20261224")
p = base / "four_arm_comparison.json"
source = json.loads(p.read_text(encoding="utf-8-sig"))
assert source["status"] == "complete", source["status"]
h = base / "holdout_v3"
manifest = json.loads((h / "manifest.json").read_text(encoding="utf-8-sig"))
behavior = h / "behavior.jsonl"
assert hashlib.sha256(behavior.read_bytes()).hexdigest() == manifest["files"]["behavior.jsonl"]["sha256"]
cases = [json.loads(x) for x in behavior.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
assert len(cases) == 17
arms = {"source120", "from120plus100", "source220", "from220plus100"}
assert set(source["results"]) == {r["sampleId"] for r in cases}
out = []
key = {}
rng = random.SystemRandom()
for r in cases:
    id = r["sampleId"]
    variants = source["results"][id]
    assert set(variants) == arms
    names = list(arms)
    rng.shuffle(names)
    key[id] = {}
    blind = {
        "sampleId": id,
        "task": r["task"],
        "role": r["role"],
        "turns": r["evaluation_turns"],
        "responses": {},
    }
    for n, arm in enumerate(names):
        label = chr(ord("A") + n)
        key[id][label] = arm
        res = variants[arm]["turns"]
        assert len(res) == len(r["evaluation_turns"])
        blind["responses"][label] = [
            {"raw": x["raw"], "eos": x["eos"], "new_tokens": x.get("new_tokens")} for x in res
        ]
    out.append(blind)
review = base / "semantic_review"
review.mkdir(exist_ok=True)
for name, obj in [("blind_cases.json", out), ("blind_key.json", key)]:
    with (review / name).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
print("created 17 blinded cases, 80 responses")

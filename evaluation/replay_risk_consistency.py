"""CPU-only replay of the benchmark's general-consultation model outputs."""

import asyncio
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.agents import local_runtime

PATH = Path(r"E:\曜金智投资料\运行记录\terra_runtime_speed\paired_results.json")
QUERIES = {
    "G1": "请用简洁语言解释什么是资产配置，以及为什么需要定期重新评估。",
    "G2": "投资期限和应急备用金会如何影响家庭的风险承受安排？",
}


def main():
    raw = PATH.read_bytes()
    source = json.loads(raw)
    results = []
    original = local_runtime.httpx.AsyncClient
    for record in source["cases"]:
        cid = record["case_id"]
        if cid not in QUERIES:
            continue
        content = record["response"]["rawModelOutput"]

        class Response:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {"done": True, "message": {"content": content}}

        class Client:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def post(self, *args, **kwargs):
                return Response()

        try:
            local_runtime.httpx.AsyncClient = Client
            result = asyncio.run(
                local_runtime.run_local_model_chat(user_message=QUERIES[cid])
            )
        finally:
            local_runtime.httpx.AsyncClient = original
        results.append(
            {
                "case_id": cid,
                "arm": record["arm"],
                "mode": result.executionMode,
                "issues": result.validatorIssues,
                "displayed_original": result.contentCn == content,
                "neutral_review_prompt": (
                    "期限" in result.contentCn and "备用金" in result.contentCn
                ),
                "passed_expected": (
                    (
                        result.executionMode == "validator_intercepted"
                        and not result.contentCn == content
                    )
                    if cid == "G2"
                    else (
                        result.executionMode == "local_model"
                        and result.contentCn == content
                    )
                ),
            }
        )
    report = {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "cases": results,
        "passed": sum(x["passed_expected"] for x in results),
        "total": len(results),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if len(results) == 4 and all(x["passed_expected"] for x in results) else 1


if __name__ == "__main__":
    sys.exit(main())

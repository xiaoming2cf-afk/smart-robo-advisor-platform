r"""Unit tests for Qwen ChatML DataLoader & assistant-only loss-masking validator."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_qwen_dataloader as vq


class TestQwenDataLoaderValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.tok = vq.DeterministicChatTokenizer()

    def test_assistant_only_masking_with_tool_calls(self) -> None:
        rec = {
            "sample_id": "TEST-001",
            "supervise_roles": ["assistant"],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_instrument_snapshot",
                        "description": "Query ETF snapshot",
                        "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}},
                    },
                }
            ],
            "messages": [
                {"role": "system", "content": "你是智能投顾助手。"},
                {"role": "user", "content": "请查 510300 费率。"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_instrument_snapshot",
                                "arguments": json.dumps({"symbol": "510300"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_1",
                    "name": "get_instrument_snapshot",
                    "content": json.dumps({"total_fee_bps": 20}),
                },
                {"role": "assistant", "content": "510300 当前管理费加托管费合计 20 bps。"},
            ],
            # Private audit / judge fields MUST NEVER enter model prompt!
            "independent_recalc": {"secret": 123},
            "acceptable_actions": ["check_fee"],
            "forbidden_actions": ["fabricate"],
            "scenario_group_id": "TEST-GRP-1",
        }
        res = vq.encode_sft_example(rec, self.tok)
        self.assertTrue(res["valid"])
        self.assertEqual(res["non_assistant_supervised_violations"], 0)
        self.assertEqual(res["assistant_unsupervised_violations"], 0)
        self.assertEqual(res["metadata_leaks"], [])
        self.assertGreater(res["supervised_tokens"], 0)
        self.assertGreater(res["masked_tokens"], 0)
        self.assertGreater(res["role_token_counts"]["tool"], 0)
        self.assertGreater(res["role_token_counts"]["system"], 0)
        self.assertGreater(res["role_token_counts"]["user"], 0)

    def test_detects_forbidden_marker_leak_in_message_text(self) -> None:
        bad = {
            "sample_id": "BAD-001",
            "supervise_roles": ["assistant"],
            "tools": [],
            "messages": [
                {"role": "user", "content": "leak independent_recalc here"},
                {"role": "assistant", "content": "ok"},
            ],
        }
        res = vq.encode_sft_example(bad, self.tok)
        self.assertFalse(res["valid"])
        self.assertIn("independent_recalc", res["metadata_leaks"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

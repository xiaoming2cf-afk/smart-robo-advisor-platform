"""CPU-only tests for prompt isolation, provenance and anonymous adjudication."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_agent_capabilities_round3 as study
import compare_agent_capabilities_round2 as round2
import review_round3 as review
from round3_weight_reader import qwen_weight_slices


class TestStreamingReader(unittest.TestCase):
    def test_shard_index_without_mapping_or_allocating_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "test.safetensors"
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"x": shard.name, "y": shard.name}}), encoding="utf8")
            header = json.dumps(
                {
                    "y": {"shape": [2, 2], "dtype": "BF16", "data_offsets": [4, 12]},
                    "x": {"shape": [1], "dtype": "F32", "data_offsets": [0, 4]},
                }
            ).encode("utf8")
            prefix = len(header).to_bytes(8, "little") + header
            shard.write_bytes(prefix + bytes(12))
            state = qwen_weight_slices(root)
            self.assertEqual((state["y"].offset, state["y"].size), (len(prefix) + 4, 8))
            shard.write_bytes(prefix + bytes(11))
            with self.assertRaisesRegex(ValueError, "unexpected size"):
                qwen_weight_slices(root)


class TestGeneration(unittest.TestCase):
    def setUp(self):
        self.case = {
            "sampleId": "demo",
            "role": "test",
            "task": "revise",
            "messages": [
                {"role": "system", "content": study.CLAIM + study.SHORT},
                {"role": "assistant", "content": "hidden gold"},
            ],
            "evaluation_turns": [
                {"prompt": "first", "reference": "hidden answer", "semantic_criteria": ["hidden rule"]},
                {"prompt": "second", "reference": "hidden revision"},
            ],
        }

    def test_one_clause_per_contrast(self):
        for mode, content in (
            ("original", study.CLAIM + study.SHORT),
            ("receipt", study.NEUTRAL + study.SHORT),
            ("coverage", study.CLAIM + study.COMPLETE),
        ):
            (row,) = study.checked_cases([self.case], mode)
            self.assertEqual(row["messages"], [{"role": "system", "content": content}])
            self.assertEqual(row["evaluation_turns"], [{"prompt": "first"}, {"prompt": "second"}])
            self.assertNotIn("hidden", json.dumps(row))
        self.assertEqual(self.case["messages"][0]["content"], study.CLAIM + study.SHORT)

    def test_history_uses_live_output_only(self):
        prompts = []

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return [m["content"] for m in messages]

        def generate(model, tok, batch, budget):
            prompts.append(batch[0])
            return [{"raw": "observed", "tokens": 1, "eos": True}]

        with patch.object(round2, "generate", generate):
            round2.execute(None, Tokenizer(), study.checked_cases([self.case], "original"), 128)
        self.assertEqual(prompts[0][1:], ["first"])
        self.assertEqual(prompts[1][1:], ["first", "observed", "second"])

    def test_summary_counts_time_once_per_batch(self):
        cases = [dict(self.case, sampleId=str(i)) for i in range(5)]
        answers = {
            "results": {
                c["sampleId"]: {
                    "test": {
                        "turns": [
                            {"tokens": 2, "eos": True, "batch_elapsed_seconds": 3.0},
                            {"tokens": 3, "eos": False, "batch_elapsed_seconds": 2.0},
                        ]
                    }
                }
                for c in cases
            }
        }
        metrics = study.summarize(answers, cases, ["test"])["test"]
        self.assertEqual((metrics["families"], metrics["turns"], metrics["eos"]), (5, 10, 5))
        self.assertEqual((metrics["tokens"], metrics["batch_seconds"]), (25, 10.0))


class TestReview(unittest.TestCase):
    def test_incomplete_eos_and_hash_binding(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(review, "ROOT", Path(tmp).resolve()):
            root = Path(tmp)
            args = argparse.Namespace(
                cases=root / "input.jsonl", answers=root / "answers.json", out=root / "package"
            )
            case = {
                "sampleId": "sample",
                "role": "test",
                "task": "revise",
                "evaluation_turns": [{"prompt": "first"}, {"prompt": "second"}],
            }
            args.cases.write_text(json.dumps(case), encoding="utf8")
            turns = [{"raw": "yes", "eos": True}, {"raw": "end", "eos": False}]
            answers = {
                "status": "complete",
                "cases_sha256": review.digest(args.cases),
                "results": {"sample": {arm: {"turns": turns} for arm in ("arm-left", "arm-right")}},
            }
            review.write_new(args.answers, answers)
            review.pack(args)
            public = args.out / "package.json"
            self.assertNotIn("arm-left", public.read_text(encoding="utf8"))
            self.assertEqual(len(review.read(public)["cases"][0]["candidates"]), 1)
            scored = argparse.Namespace(package=args.out, reviews=root / "review.json")
            verdict = {
                "schema": "round3-review-v1",
                "package_sha256": review.digest(public),
                "cases": [
                    {
                        "sampleId": "sample",
                        "candidates": [
                            {
                                "candidate_id": "candidate-01",
                                "turns": [{"turn": i, "pass": True, "reason": "complete"} for i in (1, 2)],
                            }
                        ],
                    }
                ],
            }
            review.write_new(scored.reviews, verdict)
            review.score(scored)
            summary = review.read(args.out / "scored.json")["summary"]
            self.assertEqual(summary["arm-left"], summary["arm-right"])
            self.assertEqual(summary["arm-left"]["families_passed"], 0)
            self.assertEqual(summary["arm-right"]["turns_passed"], 1)
            args.answers.write_text("{}", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Hash drift"):
                review.score(scored)


if __name__ == "__main__":
    unittest.main()

"""CPU tokenizer regression checks for the fixed third-round curriculum."""
import unittest
from pathlib import Path

from transformers import AutoTokenizer

import real_gpu_sft as sft
from train_agent_capabilities_round3 import corrected_encode, token_ids, EOS
from train_tool_specialization import encode

DATA = Path("E:/曜金智投资料/agent_capabilities_round2_20261224/data/ordered_train.jsonl")


class Round3EncodingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(
            str(sft.DEFAULT_BASE_MODEL_DIR), local_files_only=True, trust_remote_code=False
        )
        cls.rows = sft.load_dataset_jsonl(DATA)

    def test_holdout_validation_inference_prefixes(self):
        validation = DATA.parent.parent / "holdout_v3" / "validation.jsonl"
        total = 0
        tok = self.tokenizer
        for row in sft.load_dataset_jsonl(validation):
            messages = sft.normalize_messages(row["messages"])
            for index, message in enumerate(messages):
                if message["role"] != "assistant":
                    continue
                prefix = tok.apply_chat_template(
                    messages[:index], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                self.assertEqual(
                    tok.encode(prefix + message["content"] + tok.eos_token, add_special_tokens=False),
                    tok.encode(prefix, add_special_tokens=False)
                    + tok.encode(message["content"], add_special_tokens=False)
                    + [tok.eos_token_id],
                )
                total += 1
        self.assertEqual(total, 9)

    def test_all_tool_rows_are_identical(self):
        rows = [row for row in self.rows if row.get("tools")]
        self.assertEqual(len(rows), 20)
        for row in rows:
            turns, report = corrected_encode(row, self.tokenizer)
            self.assertEqual(turns, [encode(row, self.tokenizer)])
            self.assertTrue(report["unchanged"])

    def test_all_no_tool_inference_prefixes_and_masks(self):
        rows = [row for row in self.rows if not row.get("tools")]
        self.assertEqual(len(rows), 80)
        multiround = 0
        for row in rows:
            turns, report = corrected_encode(row, self.tokenizer)
            messages = sft.normalize_messages(row["messages"])
            assistants = [(i, m) for i, m in enumerate(messages) if m["role"] == "assistant"]
            self.assertEqual(len(turns), len(assistants))
            multiround += (len(turns) > 1)
            for turn, (index, message) in zip(turns, assistants, strict=True):
                generated = self.tokenizer.apply_chat_template(
                    messages[:index], tokenize=True, add_generation_prompt=True, enable_thinking=False
                )
                if hasattr(generated, "input_ids"):
                    generated = generated["input_ids"]
                target = token_ids(self.tokenizer, message["content"] + EOS)
                self.assertEqual(turn["input_ids"], generated + target)
                self.assertEqual(turn["labels"], [-100] * len(generated) + target)
            self.assertEqual(report["new_supervised_think_tokens"], 0)
            self.assertEqual(report["original_body_tokens"], report["new_body_tokens"])
        self.assertEqual(multiround, 24)


if __name__ == "__main__":
    unittest.main()

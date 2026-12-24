"""Encode candidate conversations on CPU using the locked Qwen tokenizer/template."""

import argparse
import json
import sys
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import train_tool_specialization as trainer
from continue_t058 import atomic_json


class LocalTokenizer:
    def __init__(self):
        base = trainer.sft.DEFAULT_BASE_MODEL_DIR
        self.tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        environment.filters["tojson"] = lambda obj, **kwargs: json.dumps(obj, ensure_ascii=False, **kwargs)
        self.template = environment.from_string((base / "chat_template.jinja").read_text(encoding="utf-8"))

    def apply_chat_template(self, messages, **kwargs):
        return self.template.render(messages=messages, **kwargs)

    def __call__(self, text, **kwargs):
        result = self.tokenizer.encode(text, add_special_tokens=kwargs.get("add_special_tokens", False))
        return {"input_ids": result.ids, "offset_mapping": result.offsets}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    train = trainer.sft.load_dataset_jsonl(args.candidate / "specialization_train.jsonl")
    dev = trainer.sft.load_dataset_jsonl(args.candidate / "specialization_dev.jsonl")
    selected = {row["sampleId"] for row in trainer.read_json(args.candidate / "candidate_sample_80.json")}
    tokenizer = LocalTokenizer()
    lengths = {row["sampleId"]: trainer.encode(row, tokenizer)["seq_len"] for row in train + dev}
    example = next(row for row in train if row["variant"] == "direct")
    assert trainer.encode(example, tokenizer)["labels"] == trainer.sft.encode_sample_assistant_masked(example, tokenizer, trainer.MAX_LENGTH)["labels"]
    result = {"all_assistant_masking_verified_rows": len(lengths), "length_limit": trainer.MAX_LENGTH,
              "max_train_length": max(lengths[row["sampleId"]] for row in train),
              "max_dev_length": max(lengths[row["sampleId"]] for row in dev),
              "max_candidate80_length": max(lengths[key] for key in selected),
              "train_sha256": trainer.sft.sha256_file(args.candidate / "specialization_train.jsonl")}
    atomic_json(args.out, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

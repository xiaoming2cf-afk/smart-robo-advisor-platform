#!/usr/bin/env python3
"""Run the fixed T060 H1-H6 and first cash dev case on two NF4 adapters.

Writes a local evidence JSON incrementally; pass --prepare for CPU-only setup.
Manual review is required: the historic headline matcher is not a full judge.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(r'E:\曜金智投资料\模型\基础权重\Qwen3.5-4B')

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--old', type=Path, required=True)
    p.add_argument('--new', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--prepare', action='store_true')
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location('original_sft', ROOT / 'training' / 'real_gpu_sft.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    cases = original._build_p4_paired_cases(ROOT)
    ids = ['H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'DEV-cash-f47034']
    selected = {c['case_id']: c for c in cases if c['case_id'] in ids}
    assert list(selected) == ids, list(selected)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'prepared',
              'protocol': {'source': str(ROOT / 'training' / 'real_gpu_sft.py'),
                           'cases': ids, 'decoding': 'greedy', 'max_new_tokens': 128,
                           'engine': 'hf_peft_nf4', 'compute_dtype': 'bfloat16',
                           'thinking': False, 'tools': False, 'blind_test_read': False,
                           'review': 'manual, full requirements; do not use headline match as overall pass'},
              'base': str(BASE), 'base_manifest_sha256': digest(BASE / 'manifest.sha256'),
              'adapters': {}, 'cases': list(selected.values()), 'outputs': {}}
    for name, path in [('step60', args.old), ('continued', args.new)]:
        report['adapters'][name] = {'path': str(path), 'sha256': digest(path / 'adapter_model.safetensors'),
                                    'config_sha256': digest(path / 'adapter_config.json')}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, report)
    if args.prepare:
        print('Prepared', args.out, flush=True)
        return
    import torch
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    from peft import PeftModel
    report['software'] = {'torch': torch.__version__}
    report['fla'] = original.maybe_enable_fla_triton_kernel()
    tok = AutoTokenizer.from_pretrained(str(BASE), trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(BASE), quantization_config=config,
                device_map={'': 0}, dtype=torch.bfloat16, attn_implementation='sdpa',
                use_kernels=False, trust_remote_code=False)
    model = PeftModel.from_pretrained(model, str(args.old), adapter_name='step60', is_trainable=False)
    model.load_adapter(str(args.new), adapter_name='continued', is_trainable=False)
    model.eval()
    model.config.use_cache = True
    if hasattr(model.config, 'text_config'):
        model.config.text_config.use_cache = True
    report['status'] = 'running'
    write(args.out, report)
    for case_id in ids:
        case = selected[case_id]
        report['outputs'][case_id] = {}
        for arm in ('step60', 'continued'):
            model.set_adapter(arm)
            prompt = tok.apply_chat_template([{'role': 'system', 'content': case['system_prompt']},
                                             {'role': 'user', 'content': case['user_prompt']}],
                                            tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = tok(prompt, return_tensors='pt', add_special_tokens=False).to('cuda')
            start = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            ids_out = out[0][inputs['input_ids'].shape[1]:]
            entry = {'output': tok.decode(ids_out, skip_special_tokens=True).strip(),
                     'latency_ms': round((time.perf_counter()-start)*1000, 1),
                     'new_tokens': len(ids_out), 'ended_with_eos': bool(len(ids_out) and ids_out[-1].item() == tok.eos_token_id)}
            report['outputs'][case_id][arm] = entry
            write(args.out, report)
            print(case_id, arm, entry['new_tokens'], entry['latency_ms'], entry['output'][:120], flush=True)
    report['status'] = 'generated_pending_manual_review'
    write(args.out, report)

if __name__ == '__main__':
    main()

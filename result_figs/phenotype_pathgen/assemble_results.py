"""Assemble complete raw responses and checks without assigning automatic grades."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
responses = [json.loads(line) for line in (ROOT/'responses.jsonl').read_text().splitlines()]
assert len(responses) == 40
assert len({(r['id'], r['dimension']) for r in responses}) == 40
review = json.loads((ROOT/'reference_review.json').read_text())
truth = {(r['id'], r['dimension']): r for r in csv.DictReader((ROOT/'reference_data/reference_truth.csv').open())}
with (ROOT/'responses.csv').open('w', newline='') as handle:
    rows = [{key: r[key] for key in ['id', 'dimension', 'question', 'answer', 'input_image_sha256', 'processed_tensor_sha256']} for r in responses]
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
text = ['# 完整病理参考回答', '', '原文完整保留，开放描述与限定问题均使用独立对话。unknown不是阴性；下列对照不是医生复核或临床准确率。', '']
for r in responses:
    reference = truth.get((r['id'], r['dimension']), {}).get('label', '开放描述，无单一参考答案')
    text.extend([f"## {r['id']} / {r['dimension']}", '', '参考：'+reference, '', '问题：'+r['question'], '', '回答：'+r['answer'], ''])
(ROOT/'responses_review.md').write_text('\n'.join(text))
for r in responses:
    array = np.load(ROOT/'processed_inputs'/f"{r['id']}.npy")
    assert hashlib.sha256(array.tobytes()).hexdigest() == r['processed_tensor_sha256']
    assert r['input_ids'].count(-200) == 1
assert len({r['processed_tensor_sha256'] for r in responses}) == 8
comparison = json.loads((ROOT/'vision_checkpoint_comparison.json').read_text())
assert len(comparison) == 391
assert all(r['equal_source_vs_checkpoint_at_training_bf16'] and r['loaded_matches_official_source_cast'] for r in comparison)
frozen = json.loads((ROOT/'protocol_freeze.json').read_text())
assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest for name, digest in frozen['files'].items())
checks = {'completed_responses': 40, 'unique_images': 8, 'supported_region_dimensions': len(review),
          'all_tensor_hashes_match': True, 'one_image_placeholder_per_prompt': True,
          'matching_visual_source_tensors': 391, 'frozen_protocol_hashes_match': True,
          'empty_answers': sum(not r['answer'] for r in responses),
          'generated_to_limit_without_eos': sum(len(r['generated_ids']) >= 256 and r['generated_ids'][-1] != 2 for r in responses),
          'clinical_accuracy_computed': False, 'patient_inference_performed': False,
          'decision': 'Do not advance to 10 or 79 patients with current evidence.'}
(ROOT/'verification.json').write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2))

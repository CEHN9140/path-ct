"""Verify frozen input binding and preserve all raw answers without medical scoring."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def main():
    refs = json.loads((ROOT/'reference_inputs.json').read_text())
    questions = ['architecture', 'cytoplasm']
    expected = {('official_example', 'overview', 'actual', 'official_eval')}
    expected |= {(r['id'], q, 'actual', view) for r in refs for q in questions for view in ['official_eval', 'pad']}
    expected |= {('R02', q, condition, 'official_eval') for q in questions for condition in ['blank', 'low_resolution']}
    specifications = {'results': expected}
    if (ROOT/'results_kidney_context').exists():
        specifications['results_kidney_context'] = {(rid, q, 'actual', 'official_eval') for rid in ['R01', 'R02', 'R05'] for q in questions}
        specifications['results_kidney_context'] |= {('R02', q, 'blank', 'official_eval') for q in questions}
    rows, review = [], ['# 原始参考图回答\n', '所有回答均为未经专家裁定的模型输出，不是图像标注。\n']
    for folder, targets in specifications.items():
        observed = set()
        visual_features = {}
        for path in sorted((ROOT/folder).glob('*.json')):
            if path.name == 'deployment.json':
                continue
            d = json.loads(path.read_text())
            observed.add((d['reference_id'], d['question'], d['condition'], d['preprocessing']))
            source = ROOT/d['input_file']
            assert hashlib.sha256(source.read_bytes()).hexdigest() == d['input_sha256']
            image = Image.open(source).convert('RGB')
            if d['condition'] == 'blank':
                image = Image.new('RGB', image.size, 'white')
                pixels = np.asarray(Image.open(ROOT/d['processed_input']))
                assert pixels.min() == pixels.max() == 255
            elif d['condition'] == 'low_resolution':
                image = image.resize((16, 16), Image.Resampling.BOX).resize(image.size, Image.Resampling.NEAREST)
            assert hashlib.sha256(image.tobytes()).hexdigest() == d['actual_rgb_bytes_sha256']
            assert d['pixel_values_shape'] == [1, 3, 336, 336]
            assert d['raw_response'].strip() and 0 < d['generated_tokens'] <= 256
            assert not re.search(r'TCGA-|Subtype [A-E]', d['prompt'])
            if folder == 'results_kidney_context':
                binding = d['visual_token_binding']
                assert binding['visual_vectors_inserted_exactly'] and binding['projected_visual_shape'] == [1, 576, 4096]
                visual_features[(d['reference_id'], d['condition'])] = binding['projected_visual_sha256']
            rows.append({'folder': folder, 'reference_id': d['reference_id'], 'question': d['question'],
                         'condition': d['condition'], 'preprocessing': d['preprocessing'],
                         'generated_tokens': d['generated_tokens'], 'hit_token_limit': d['hit_token_limit'],
                         'word_count': len(d['raw_response'].split()), 'elapsed_seconds': d['elapsed_seconds'],
                         'raw_response': d['raw_response'], 'review_status': d['review_status']})
            review.extend([f"\n## {folder}/{path.stem}\n", d['raw_response']+'\n'])
        assert observed == targets, (folder, targets-observed, observed-targets)
        if visual_features:
            assert visual_features[('R02', 'actual')] != visual_features[('R02', 'blank')]
    assert json.loads((ROOT/'weight_verification.json').read_text())['all_match']
    for p in ROOT.glob('*.py'):
        ast.parse(p.read_text())
    with (ROOT/'responses_unreviewed.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT/'responses_review.md').write_text('\n'.join(review))
    files = [p for p in ROOT.rglob('*') if p.is_file() and p.relative_to(ROOT).parts[0] not in {'models', 'vendor', '__pycache__'}
             and p.suffix != '.log' and p.name != 'execution_manifest.json']
    manifest = {'response_count': len(rows), 'reference_panels': 5, 'patient_inference_count': 0,
                'expert_accuracy_assessed': False, 'complete_response_coverage': True, 'input_rgb_binding_verified': True,
                'token_limit_hits': sum(r['hit_token_limit'] for r in rows),
                'artifact_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    (ROOT/'execution_manifest.json').write_text(json.dumps(manifest, indent=2))
    print('Verified', len(rows), 'responses; patient inference=0; expert accuracy not assessed.')


if __name__ == '__main__':
    main()

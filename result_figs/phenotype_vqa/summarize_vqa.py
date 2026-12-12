"""Prepare an auditable reading packet, without converting answers into medical truth."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parent
rows=[];manifest=[]
for path in sorted((ROOT/'results').rglob('*.json')):
    if path.name=='deployment.json':continue
    record=json.loads(path.read_text())
    rows.append({**{k:record[k] for k in ['analysis_id','model','question','condition','raw_response',
                                     'generated_tokens','hit_token_limit','elapsed_seconds','review_status']},
                 'input_view_set':record.get('input_view_set','common_views' if record['model']!='slidechat' else 'conch_sequence')})
    rows[-1]['input_qc_status']=(
        'invalid_clipped_wrong_box' if record['condition']=='wrong_location' and rows[-1]['input_view_set']!='inbounds' else
        'inbounds_box_not_expert_validated' if record['condition']=='wrong_location' else
        'synthetic_blank_negative_control' if record['condition']=='blank' else 'automatic_ROI_not_expert_validated')
    manifest.append({'file':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
frame=pd.DataFrame(rows)
assert len(frame)>0
frame['invalid_control']=frame.input_qc_status.eq('invalid_clipped_wrong_box')
frame.to_csv(ROOT/'responses_unreviewed.csv',index=False)
summary=frame.groupby(['model','input_view_set','condition']).agg(responses=('analysis_id','size'),patients=('analysis_id','nunique'),
                                              token_limit_hits=('hit_token_limit','sum'),invalid_controls=('invalid_control','sum'))
summary.to_csv(ROOT/'technical_summary.csv')
parts=['# 逐项VQA原始回答核查包\n\n所有回答未经专家裁定；以下不构成真实表型标注。',
       '\n字段中的actual表示真实输入，并不表示定位或医学判断正确。blank为空白图；wrong_location为错误轴位框及对应原图，对照与主试验图像数不同。']
for (condition,aid),group in frame.groupby(['condition','analysis_id'],sort=True):
    parts.append(f'\n## {aid} · {condition}')
    for question,answers in group.groupby('question',sort=True):
        parts.append(f'\n### {question}')
        for row in answers.itertuples():
            parts.append(f'\n**{row.model} · {row.input_view_set}**'+('（达到token上限）' if row.hit_token_limit else '')+'\n\n'+row.raw_response)
(ROOT/'responses_review.md').write_text('\n'.join(parts))
(ROOT/'result_manifest.json').write_text(json.dumps({'responses':manifest,'expert_accuracy_assessed':False,
    'subtype_phenotypes_established':False},indent=2))
print(summary.to_string())

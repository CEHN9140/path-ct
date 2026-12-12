"""Summarize observed evidence and existing patient labels without new hypothesis tests."""
import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent


def main():
    cohort=pd.read_csv(BASE/'cohort_79.csv').sort_values('patient_id').reset_index(drop=True)
    audit=pd.read_csv(BASE/'technical_audit_79.csv')
    visual=pd.read_csv(BASE/'visual_observations.tsv',sep='\t')
    assert len(cohort)==len(audit)==len(visual)==79
    assert visual.patient_id.is_unique and set(visual.patient_id)==set(cohort.patient_id)
    records=cohort.merge(visual,on='patient_id',validate='one_to_one')
    records['observer']='Codex图像视觉初读；非医生判读'
    records['status']='有限视野探索性观察，未医生核验，不构成诊断或分级'
    records['viewed_scope']='联系表：CT轴位/冠状位、WSI缩略图、三个256微米视野；非全卷CT或全片高倍阅片'
    records['contact_sheet']=[f'contact_sheets/page_{i//4+1:02d}.png' for i in range(len(records))]
    records['contact_row']=[i%4+1 for i in range(len(records))]
    records['case_evidence_page']=[f'case_pages/{p}.png' for p in records.patient_id]
    records.to_csv(BASE/'case_review_records.csv',index=False)
    dimensions={'病理':['组织结构','细胞质形态','细胞异型性','细胞核与核仁','血管网络','免疫细胞浸润','间质纤维化','坏死','出血'],
                'CT':['肿瘤形态与边界','内外生长方式','内部密度','坏死与囊性成分','强化程度与均匀性','肾周或邻近侵犯']}
    medical=[]
    for row in records.itertuples():
        for modality,features in dimensions.items():
            for feature in features:
                partial=(modality=='病理' and feature=='细胞质形态') or (modality=='CT' and feature in ['肿瘤形态与边界','内部密度'])
                medical.append({'patient_id':row.patient_id,'subtype':row.subtype,'modality':modality,
                                'feature':feature,'medical_category':'未赋予医学类别',
                                'status':'已有局部视觉描述；目标组织/病灶及医学类别未核实' if partial else '未完成该医学维度判读',
                                'evidence_page':row.case_evidence_page,
                                'local_observation':row.wsi_visible_note if modality=='病理' else row.ct_visible_note,
                                'expert_confirmed':False})
    pd.DataFrame(medical).to_csv(BASE/'medical_feature_review.csv',index=False)
    expert=pd.read_csv(BASE/'existing_patient_expert_labels.csv')
    frequencies=[]
    names={'MultipleTumors':'多发肿瘤','Side':'侧别','WellDefinedMargin':'边界清晰',
           'SolidComposition':'实性成分','Necrosis':'影像学坏死比例','Calcification':'钙化',
           'GrowthPattern':'生长方式','HistGrade':'历史组织学分级'}
    for subtype,group in expert.groupby('subtype'):
        for key,label in names.items():
            values=group[key].dropna()
            for category,count in values.value_counts().items():
                frequencies.append({'subtype':subtype,'feature':label,'source_column':key,'category':str(category),
                                    'n_category':int(count),'n_nonmissing':len(values),'n_subtype':len(group),
                                    'n_missing':int(group[key].isna().sum()),'proportion_nonmissing':count/len(values),
                                    'evidence_level':'已有患者级专家记录；未绑定当前扫描/期相/病灶；非本轮直接判读'})
    pd.DataFrame(frequencies).to_csv(BASE/'existing_expert_feature_frequencies.csv',index=False)
    coverage=[]
    for subtype,group in audit.groupby('subtype'):
        e=expert[expert.subtype==subtype]
        coverage.append({'subtype':subtype,'n':len(group),'ct_mask_geometry_match':int(group.ct_mask_geometry_match.sum()),
                         'multicomponent':int((group.components_26>1).sum()),
                         'second_component_ge_5pct':int((group.second_component_fraction>=.05).sum()),
                         'mask_lt_100_voxels':int((group.mask_voxels<100).sum()),
                         'union_extent_gt_200mm':int((group.union_extent_max_mm>200).sum()),
                         'phase_metadata_unknown':int((group.phase_metadata=='UNKNOWN').sum()),
                         'expert_margin_available':int(e.WellDefinedMargin.notna().sum()),
                         'visual_notes':int((records.subtype==subtype).sum()),'doctor_confirmed_new_reviews':0})
    pd.DataFrame(coverage).to_csv(BASE/'subtype_evidence_coverage.csv',index=False)
    priority=audit[audit.technical_review_flags!='未触发预设标记'].merge(
        records[['patient_id','image_caution','case_evidence_page']],on='patient_id',validate='one_to_one')
    priority.to_csv(BASE/'priority_review_cases.csv',index=False)
    summary={'patients':79,'counts':cohort.groupby('subtype').size().to_dict(),
             'ct_geometry_matches':int(audit.ct_mask_geometry_match.sum()),
             'multicomponent':int((audit.components_26>1).sum()),
             'second_component_ge_5pct':int((audit.second_component_fraction>=.05).sum()),
             'mask_lt_100_voxels':int((audit.mask_voxels<100).sum()),
             'union_extent_gt_200mm':int((audit.union_extent_max_mm>200).sum()),
             'phase_counts_metadata_only':audit.phase_metadata.value_counts().to_dict(),
             'wsi_fields':len(pd.read_csv(BASE/'wsi_fields.csv')),'image_observation_records':len(records),
             'medical_feature_status_rows':len(medical),'new_medical_feature_categories_assigned':0,
             'new_tests_or_model_runs':0,'final_representatives_selected':False}
    (BASE/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

"""Audit existing region coordinates and freeze a descriptive evidence table; no new model runs."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root',type=Path,help='Read original coordinate/probability artifacts once; default uses frozen tables.')
    args=parser.parse_args()
    if args.project_root:
        previous=args.project_root/'result_figs/phenotype_image_review'
        for source,target in [('cohort_79.csv','cohort_79.csv'),('wsi_fields.csv','wsi_fields.csv'),
                              ('existing_patient_expert_labels.csv','existing_patient_expert_labels.csv')]:
            shutil.copyfile(previous/source,BASE/target)
        audit=[];fields=[];provenance=[]
        cohort=pd.read_csv(BASE/'cohort_79.csv')
        selected_fields=pd.read_csv(BASE/'wsi_fields.csv')
        for row in cohort.itertuples():
            patient=row.patient_id
            folder=args.project_root/f'output_kirc/wsi_tumor_seg/{patient}'
            table_path=folder/'patch_probabilities.csv'
            table=pd.read_csv(table_path)
            selected=table[table.selected_tumor].reset_index(drop=True)
            with h5py.File(folder/'tumor_coordinates.h5') as handle:
                xy=handle['coordinates'][:];source_xy=handle['source_coordinates'][:]
                slide=str(handle.attrs['slide_path'])
            patch_cache=json.loads((args.project_root/f'output_kirc/wsi_patch/{patient}.json').read_text())
            original=Path(patch_cache['tool_result']['artifacts']['coordinates_h5_path'])
            with h5py.File(original) as handle:
                original_xy=handle['coordinates'][:];original_source=handle['source_coordinates'][:]
                original_slide=str(handle.attrs['slide_path'])
            threshold_ok=np.array_equal(table.selected_tumor.to_numpy(),(table.tumor_probability>.9).to_numpy())
            target_ok=np.array_equal(xy,selected[['target_x','target_y']].to_numpy())
            full_grid_ok=np.array_equal(original_xy,table[['target_x','target_y']].to_numpy())
            source_ok=np.array_equal(source_xy,original_source[table.selected_tumor.to_numpy()])
            identity_ok=slide==original_slide
            assert threshold_ok and target_ok and full_grid_ok and source_ok and identity_ok,patient
            audit.append({'patient_id':patient,'subtype':row.subtype,'total_patches':len(table),'selected_patches':len(selected),
                          'strict_gt_09_rule_matches':threshold_ok,'selected_target_coordinates_match':target_ok,
                          'full_patch_grid_matches':full_grid_ok,'selected_source_coordinates_match':source_ok,
                          'slide_identity_matches':identity_ok,'tumor_identity_confirmed':False})
            for field in selected_fields[(selected_fields.patient_id==patient)&(selected_fields.fov_um==256)].itertuples():
                prediction=selected.iloc[field.candidate_index].to_dict()
                fields.append({'patient_id':patient,'subtype':row.subtype,'field':field.field,
                               'candidate_index':field.candidate_index,'level0_center_x':field.center_x,
                               'level0_center_y':field.center_y,**prediction})
            for path in [table_path,folder/'tumor_coordinates.h5',original]:
                provenance.append({'patient_id':patient,'source':str(path),'bytes':path.stat().st_size,
                                   'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        pd.DataFrame(audit).to_csv(BASE/'coordinate_source_audit_79.csv',index=False)
        pd.DataFrame(fields).to_csv(BASE/'displayed_region_predictions_237.csv',index=False)
        pd.DataFrame(provenance).to_csv(BASE/'source_hashes.csv',index=False)
    labels=pd.read_csv(BASE/'existing_patient_expert_labels.csv')
    audit=pd.read_csv(BASE/'coordinate_source_audit_79.csv')
    regions=pd.read_csv(BASE/'displayed_region_predictions_237.csv')
    assert len(audit)==79 and len(regions)==237
    growth=[];summary=[]
    for subtype,group in labels.groupby('subtype'):
        values=group.GrowthPattern.dropna();counts=values.value_counts()
        entirely=int(counts.get('Entirely Endophytic',0));less=int(counts.get('<50% exophytic',0));more=int(counts.get('>= 50% exophytic',0))
        assert entirely+less+more==len(values)
        growth.append({'subtype':subtype,'n_total':len(group),'n_annotated':len(values),
                       'entirely_endophytic':entirely,'exophytic_lt_50pct':less,'exophytic_ge_50pct':more,
                       'evidence':'既有患者级专家标签；扫描/期相/目标灶未绑定'})
        valid_margin=group.WellDefinedMargin.dropna();valid_solid=group.SolidComposition.dropna()
        summary.append({'subtype':subtype,'n_total':len(group),
                        'expert_margin_well_defined':f'{int(valid_margin.sum())}/{len(valid_margin)}',
                        'expert_solid':f'{int(valid_solid.sum())}/{len(valid_solid)}',
                        'expert_growth_entirely_endophytic':f'{entirely}/{len(values)}',
                        'expert_growth_exophytic_lt_50pct':f'{less}/{len(values)}',
                        'expert_growth_exophytic_ge_50pct':f'{more}/{len(values)}',
                        'pathology_medical_conclusion':'尚无经核实的优势结构、核分级或血管/免疫表型',
                        'CT_conclusion_scope':'仅为已标注患者子集的描述，不能称亚型特异或外推至全型',
                        'representative_case_status':'尚未确认能够同时代表两模态医学共性的病例'})
    pd.DataFrame(growth).to_csv(BASE/'growth_pattern_three_categories.csv',index=False)
    pd.DataFrame(summary).to_csv(BASE/'five_subtype_phenotype_evidence_summary.csv',index=False)
    suspects=[('TCGA-B0-5698',1),('TCGA-BP-4971',3),('TCGA-BP-4989',2),('TCGA-BP-4994',1)]
    suspect=regions[[tuple(x) in suspects for x in regions[['patient_id','field']].to_numpy()]].copy()
    suspect['visual_flag']='前轮视觉初读见肾小球样/规则小管样结构；非医生确认的正常组织标签'
    suspect['decision']='保留疑点，不能用高模型概率作为组织性质确认，也不按概率直接替换'
    suspect.to_csv(BASE/'flagged_regions_with_model_evidence.csv',index=False)
    print('Rechecked 79 original source chains and 237 displayed regions.' if args.project_root
          else 'Rebuilt descriptive tables from frozen source-audit and region-prediction records.')


if __name__=='__main__':
    main()

"""Verify the frozen cohort, image/feature binding and complete response coverage."""
import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent


def main():
    manifests={view:{c['analysis_id']:c for c in json.loads((ROOT/name).read_text())['cases']}
               for view,name in [('common_views','inputs_manifest.json'),('ct_recipe','ct_recipe_manifest.json'),
                                 ('inbounds','ct_wrong_inbounds_manifest.json')]}
    aids=[f'P{i:03d}' for i in range(1,11)]
    for view,cases in manifests.items():assert sorted(cases)==(['P001'] if view=='inbounds' else aids)
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.relative_to(ROOT).parts[0] not in
           {'models','vendor','__pycache__'} and p.suffix!='.log' and p.name!='execution_manifest.json']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    for cases in manifests.values():
        for case in cases.values():
            assert not set(case)&{'case_id','subtype_id','grade'}
            for field in ['path_architecture','path_cytoplasm','ct','ct_wrong']:
                for entry in case[field]:assert hashes[entry['image']]==entry['sha256']
    path_questions=['path_architecture','path_cytoplasm'];ct_questions=['ct_shape','ct_density']
    specifications={
        'qwen':(path_questions+ct_questions,aids,True,'common_views'),
        'medgemma':(path_questions+ct_questions,aids,True,'common_views'),
        'medgemma_ct_recipe':(ct_questions,aids,True,'ct_recipe'),
        'slidechat':(path_questions,aids,False,'conch_sequence'),
        'slidechat_kidney_context':(path_questions,['P001'],False,'kidney_context'),
        'qwen_inbounds':(ct_questions,[],True,'inbounds'),
        'medgemma_inbounds':(ct_questions,[],True,'inbounds')}
    total=0;rgb_cache={}
    for folder,(questions,patients,wrong,view) in specifications.items():
        expected={(aid,q,'actual') for aid in patients for q in questions}
        if view!='inbounds':expected|={('P001',q,'blank') for q in questions}
        if wrong:expected|={('P001',q,'wrong_location') for q in ct_questions}
        observed=set()
        for p in (ROOT/'results'/folder).glob('P*.json'):
            d=json.loads(p.read_text());aid,q,condition=d['analysis_id'],d['question'],d['condition']
            observed.add((aid,q,condition));total+=1
            assert isinstance(d['raw_response'],str) and d['raw_response'].strip(),p
            assert 0<d['generated_tokens']<=512 and d['hit_token_limit']==(d['generated_tokens']==512)
            assert d['review_status']=='unreviewed_model_output'
            prompt=json.dumps(d.get('messages',d.get('prompt')))
            assert not re.search(r'TCGA-|Subtype [A-E]|SUBTYPE0[1-5]',prompt),p
            if folder.startswith('slidechat'):
                feature=f"conch_features/{aid}{'_blank' if condition=='blank' else ''}.npy"
                assert d['feature_file']==feature and hashes[feature]==d['feature_sha256']
            else:
                case=manifests[view][aid]
                field=q if q.startswith('path_') else ('ct_wrong' if condition=='wrong_location' else 'ct')
                assert [x['image'] for x in d['inputs']]==[x['image'] for x in case[field]]
                for entry in d['inputs']:
                    assert hashes[entry['image']]==entry['sha256']
                    key=(entry['image'],condition=='blank')
                    if key not in rgb_cache:
                        image=Image.open(ROOT/entry['image']).convert('RGB')
                        if condition=='blank':image=Image.new('RGB',image.size,'white')
                        rgb_cache[key]=(list(image.size),hashlib.sha256(image.tobytes()).hexdigest())
                    assert rgb_cache[key]==(entry['actual_size'],entry['actual_rgb_bytes_sha256'])
        assert observed==expected,(folder,len(observed),len(expected),expected-observed)
        print(folder,len(observed),'responses verified')
    patches=0
    for aid in aids:
        metadata=json.loads((ROOT/f'conch_features/{aid}.json').read_text())
        a=np.load(ROOT/f'conch_features/{aid}.npy')
        assert hashes[f'conch_features/{aid}.npy']==metadata['sha256']
        assert a.shape==(metadata['feature_count'],512) and np.isfinite(a).all()
        patches+=a.shape[0]
    assert total==146 and patches==45118
    for name in ['qwen_weight_verification.json','authorized_weight_verification.json']:
        assert json.loads((ROOT/name).read_text())['all_match']
    for p in ROOT.glob('*.py'):ast.parse(p.read_text())
    (ROOT/'execution_manifest.json').write_text(json.dumps({'response_count':total,'patients':10,
        'candidate_patches':patches,'complete_response_coverage':True,'input_binding_checks':True,
        'expert_accuracy_assessed':False,'artifact_sha256':hashes},indent=2))
    print('Verified 146 responses, 10 paired patients, 45118 candidate patches; no medical accuracy claim.')


if __name__=='__main__':
    main()

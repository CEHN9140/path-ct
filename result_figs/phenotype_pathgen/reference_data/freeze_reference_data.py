"""Freeze attributable reference regions before model inference; no model calls."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
records = json.loads((ROOT / 'original_reference_inputs.json').read_text())
for row in records:
    Image.open(ROOT / 'sources/PMC7756750_figure1.jpg').crop(row['crop_xyxy']).save(ROOT / row['file'])
    row.update(source_file='sources/PMC7756750_figure1.jpg', split='reused_reference', prior_model_exposure='previous_QUILT_run', license='CC BY 4.0', license_url='https://creativecommons.org/licenses/by/4.0/', article_title='Features of increased malignancy in eosinophilic clear cell renal cell carcinoma', doi='10.1002/path.5532', figure='1', independence='independence_unknown', visual_qc='original_and_crop_viewed; no_labels_or_roi_boxes', magnification='not_assigned_to_crop')
source = ROOT / 'sources/PMC11089822_figure1.jpg'
for rid, panel, box, description in [
    ('R06','B',(375,40,674,237),'micropapillary tumor between native renal tubules'),
    ('R07','C',(35,277,335,482),'solid area of renal carcinoma'),
    ('R08','A',(35,35,335,237),'solid nested area at right; micropapillary area with lymphoid tissue at left'),
]:
    target = ROOT / 'inputs' / f'{rid}.png'
    Image.open(source).crop(box).save(target)
    records.append(dict(id=rid,file=f'inputs/{rid}.png',source_file=str(source.relative_to(ROOT)),source_sha256=sha(source),source_panel=panel,crop_xyxy=list(box),size=list(Image.open(target).size),sha256=sha(target),caption_reference_not_for_prompt=description,pmcid='PMC11089822',reference_status='caption_supported_not_expert_adjudicated',training_overlap='unknown',statistical_unit='panel_not_independent_patient',split='held_out_reference',prior_model_exposure='not_run_before_freeze; parent_session_record',license='CC BY-NC 4.0',license_url='https://creativecommons.org/licenses/by-nc/4.0/',article_title='Clear Cell Renal Cell Carcinoma with Prominent Micropapillary Pattern: A Case Report of a Previously Undescribed Morphology',doi='10.1177/10668969231195071',figure='1',independence='independence_unknown',visual_qc='original_and_crop_viewed; no_labels_or_roi_boxes',magnification='not_assigned_to_crop'))
(ROOT / 'reference_inputs.json').write_text(json.dumps(records,indent=2)+'\n')
(ROOT / 'model_inputs.json').write_text(json.dumps([{k:r[k] for k in ['id','file','sha256']} for r in records],indent=2)+'\n')
sources = [dict(pmcid=r['pmcid'],article_title=r['article_title'],doi=r['doi'],figure=r['figure'],file=r['source_file'],sha256=r['source_sha256'],license=r['license'],license_url=r['license_url'],article_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{r['pmcid']}/") for r in [records[0],records[5]]]
sources[0]['url']='https://cdn.ncbi.nlm.nih.gov/pmc/blobs/cedc/7756750/1005aaa0011b/PATH-252-384-g001.jpg'
sources[1]['url']='https://cdn.ncbi.nlm.nih.gov/pmc/blobs/ec8d/11089822/08c516c34280/10.1177_10668969231195071-fig1.jpg'
(ROOT / 'reference_sources.json').write_text(json.dumps(sources,indent=2)+'\n')
# Each label is regional evidence; disease names never supply architecture/cytoplasm.
labels = {
 'R01': [('normal renal tissue','caption: normal kidney A'),None,None,None,None],
 'R02': [('renal carcinoma tissue','caption: ccRCC tissue B'),None,None,None,None],
 'R03': [('renal carcinoma tissue','caption: biphasic ccRCC G'),None,('mixed clear and eosinophilic cytoplasm','caption: clear and eosinophilic areas G'),None,None],
 'R04': [('renal carcinoma tissue','caption: H enlarges marked G region'),None,('clear cytoplasm','caption G + panel H enlarged left clear region; original visually checked'),None,None],
 'R05': [('renal carcinoma tissue','caption: I enlarges marked G region'),None,('eosinophilic cytoplasm','caption G + panel I enlarged right eosinophilic region; original visually checked'),None,None],
 'R06': [('renal carcinoma with native renal tubules','caption B: tumor permeates parenchyma between native tubules'),('micropapillary arrangement','caption B: micropapillary patterned tumor'),None,None,None],
 'R07': [('renal carcinoma tissue','caption C: solid area typical ccRCC morphology'),('solid arrangement','caption C: solid area; nested not inferred from disease'),None,None,None],
 'R08': [('renal carcinoma tissue','caption A: renal neoplasm'),('solid nested and micropapillary areas','caption A: right solid nested; left micropapillary'),None,None,('lymphoid tissue associated with micropapillary area','caption A explicitly lymphoid tissue at left; lymphoid component visible in left crop')],
}
dimensions=['tissue_identification','tissue_arrangement','cytoplasm','vasculature','microenvironment']
with (ROOT / 'reference_truth.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['id','dimension','label','evidence_state','evidence_anchor','pmcid','figure','panel','reference_status','independence','split','scope_note']);w.writeheader()
 for r in records:
  for dim,label in zip(dimensions,labels[r['id']]):
   w.writerow(dict(id=r['id'],dimension=dim,label=label[0] if label else 'unknown',evidence_state='caption_supported' if label else 'unknown',evidence_anchor=label[1] if label else 'no crop-specific explicit caption support; not a negative',pmcid=r['pmcid'],figure='1',panel=r['source_panel'],reference_status=r['reference_status'],independence='independence_unknown',split=r['split'],scope_note='reference label for this crop only; no expert adjudication; no patient-level independence'))
freeze=dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),model_outputs_used=False,selection='R01-R05 reused; R06-R08 fixed from source figure before PathGen inference',region_count=8,new_held_out_regions=3,new_held_out_cases=1,reference_status='caption_supported_not_expert_adjudicated',independence='independence_unknown',training_overlap='unknown; public article and TCGA inclusion/overlap risk not excluded',files={name:sha(ROOT/name) for name in ['reference_inputs.json','model_inputs.json','reference_truth.csv','reference_sources.json']},excluded_source={'pmcid':'PMC10628621','reason':'PMC copyright section lacks explicit reusable license; no derived images distributed'},redistribution='PMC11089822 original and crops restricted to CC BY-NC 4.0 noncommercial terms')
(ROOT / 'freeze_manifest.json').write_text(json.dumps(freeze,indent=2)+'\n')
print(json.dumps(freeze,indent=2))

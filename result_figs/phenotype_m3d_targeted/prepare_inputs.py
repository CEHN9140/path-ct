"""Audit expert linkage and freeze renal-context adaptations for the fixed M3D model."""
import hashlib
import json
import shutil
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from scipy.ndimage import distance_transform_edt
from monai.transforms import CropForeground, Resize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
PILOT=ROOT.parent/'phenotype_pilot'
(ROOT/'inputs').mkdir(exist_ok=True)
key=pd.read_csv(PILOT/'blinding_key.csv')
expert=pd.read_csv(ROOT.parent/'phenotype_research/sources/TCGA_KIRC_Radiogenomics.csv',index_col=0)
digest=pd.read_excel(ROOT/'sources/doiJNLP-DG2Mvxz-nbia-digest.xlsx')
shutil.copyfile(ROOT.parent/'phenotype_research/sources/TCGA_KIRC_Radiogenomics.csv',ROOT/'sources/TCGA_KIRC_Radiogenomics.csv')
rows=[]
for r in key.itertuples():
 s=json.loads((PROJECT/f'output_kirc/ct_qc/{r.case_id}/selection_summary.json').read_text())['selected_series']
 match=digest[digest['Series Instance UID']==s['series_uid']]
 dcm=pydicom.dcmread(next(Path(s['ct_source_path']).glob('*.dcm')),stop_before_pixels=True)
 row={'analysis_id':r.analysis_id,'patient_id':r.case_id,'patient_match':r.case_id in expert.index,'selected_series_uid':s['series_uid'],'study_uid':s['study_uid'],'series_description':s['series_description'],'inferred_phase':s['inferred_phase'],'phase_source':s['phase_source'],'study_date_deidentified':str(dcm.get('StudyDate','')),'dicom_series_uid_matches':str(dcm.SeriesInstanceUID)==s['series_uid'],'selected_uid_in_official_analysis_manifest':len(match)>0,'official_patient_series_count':int((digest['Patient ID']==r.case_id).sum()),'official_patient_study_count':int(digest.loc[digest['Patient ID']==r.case_id,'Study Instance UID'].nunique()),'reference_alignment':'patient_only_scan_target_not_explicit' if r.case_id in expert.index else 'no_patient_reference','accuracy_evaluable':False}
 if row['patient_match']:
  row.update({f'expert_{c}':expert.loc[r.case_id,c] for c in ['Side','MultipleTumors','WellDefinedMargin','SolidComposition','GrowthPattern','Necrosis','Calcification']})
 rows.append(row)
pd.DataFrame(rows).to_csv(ROOT/'alignment_audit.csv',index=False)
(ROOT/'alignment_audit.json').write_text(json.dumps(rows,indent=2,default=str))
alignment=pd.DataFrame(rows)
digest=pd.read_excel(ROOT/'sources/doiJNLP-DG2Mvxz-nbia-digest.xlsx')
selected_metadata=[]
for i,r in alignment.iterrows():
 matching=digest[digest['Series Instance UID']==r.selected_series_uid]
 patient=digest[digest['Patient ID']==r.patient_id]
 alignment.loc[i,'official_patient_modalities']=','.join(sorted(patient.Modality.dropna().unique()))
 alignment.loc[i,'patient_level_evidence']='expert ID match' if r.patient_match else 'no expert ID'
 alignment.loc[i,'study_level_evidence']='unique candidate study in analysis collection, no explicit expert study binding' if r.official_patient_study_count==1 else 'multiple/no candidate studies; no explicit expert study binding'
 alignment.loc[i,'series_level_evidence']='UID in analysis manifest; exact reader-selected series unknown' if r.selected_uid_in_official_analysis_manifest else 'not in analysis manifest'
 alignment.loc[i,'lesion_level_evidence']='automatic right-renal target compatible with expert right solitary lesion; no expert spatial target binding' if r.analysis_id in ['P005','P006'] else 'not assessed as usable local target'
 alignment.loc[i,'reader_disagreement_available']=False
 alignment.loc[i,'expert_phase_known']=False
 if len(matching):
  alignment.loc[i,'selected_date_matches_digest']=str(r.study_date_deidentified)==str(matching.iloc[0]['Study Date'])[:10].replace('-','')
 if r.analysis_id in ['P005','P006']:
  sel=json.loads((ROOT.parents[1]/f'output_kirc/ct_qc/{r.patient_id}/selection_summary.json').read_text())['selected_series']
  dcm=pydicom.dcmread(next(Path(sel['ct_source_path']).glob('*.dcm')),stop_before_pixels=True)
  selected_metadata.append({'analysis_id':r.analysis_id,'selection_summary':sel,'dicom_headers':{k:str(dcm.get(k,'')) for k in ['PatientID','StudyInstanceUID','SeriesInstanceUID','StudyDate','SeriesDate','AcquisitionDate','AcquisitionTime','SeriesDescription','StudyDescription','ProtocolName','ContrastBolusAgent','ContrastBolusVolume','ContrastBolusStartTime','ContrastBolusStopTime','ImageOrientationPatient','ImagePositionPatient','PixelSpacing','SliceThickness']},'selected_sidecars':[json.loads(Path(p).read_text()) for p in sel['generated_json_files']]})
alignment.to_csv(ROOT/'alignment_audit.csv',index=False)
(ROOT/'alignment_audit.json').write_text(alignment.to_json(orient='records',indent=2))
(ROOT/'sources/selected_local_metadata.json').write_text(json.dumps(selected_metadata,indent=2))

font=ROOT.parent/'phenotype_ct_mask_audit/fonts/DroidSansFallbackFull.ttf'
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'pdf.fonttype':42,'svg.fonttype':'none','font.size':9})
manifest=[]
qc_records=[]
(ROOT/'fonts').mkdir(exist_ok=True)
shutil.copyfile(font,ROOT/'fonts/DroidSansFallbackFull.ttf')
fig,axes=plt.subplots(2,4,figsize=(15,9),layout='constrained')
for ri,(pid,case) in enumerate([('P005','TCGA-BP-5175'),('P006','TCGA-BP-4989')]):
 s=json.loads((PROJECT/f'output_kirc/ct_qc/{case}/selection_summary.json').read_text())['selected_series']
 vpath=PILOT/f'inputs/{pid}/volume.nii.gz';mpath=PILOT/f'inputs/{pid}/mask.nii.gz'
 img=nib.load(vpath);a=img.get_fdata(dtype=np.float32);t=nib.load(mpath);tum=t.get_fdata()>0
 kidney_path=Path(s['totalseg_output_dir'])/'kidney_right.nii.gz';ki=nib.load(kidney_path);kid=ki.get_fdata()>0
 assert nib.aff2axcodes(img.affine)==('L','A','S') and np.allclose(img.affine,ki.affine) and np.allclose(img.affine,t.affine)
 shutil.copyfile(mpath,ROOT/f'inputs/{pid}_original_tumor_mask.nii.gz')
 shutil.copyfile(kidney_path,ROOT/f'inputs/{pid}_automatic_right_kidney.nii.gz')
 union=tum|kid;coords=np.argwhere(union);pad=np.ceil(20/np.array(img.header.get_zooms())).astype(int)
 lo=np.maximum(0,coords.min(0)-pad);hi=np.minimum(a.shape,coords.max(0)+1+pad);box=tuple(slice(int(l),int(h)) for l,h in zip(lo,hi))
 peak=int(np.argmax(tum.sum((0,1))))
 qc_path=ROOT/f'inputs/{pid}_qc_source.npz'
 np.savez_compressed(qc_path,source_axial=a[:,:,peak],source_kidney_axial=kid[:,:,peak],source_tumor_axial=tum[:,:,peak],source_peak=peak,source_shape=a.shape,crop_start=lo,crop_stop=hi,local_hu=a[box],local_kidney=kid[box],local_tumor=tum[box],center_xyz=np.median(np.argwhere(tum),axis=0).astype(int)-lo,spacing_xyz=img.header.get_zooms())
 qc_records.append({'analysis_id':pid,'file':str(qc_path.relative_to(ROOT)),'sha256':hashlib.sha256(qc_path.read_bytes()).hexdigest(),'source_volume_sha256':hashlib.sha256(vpath.read_bytes()).hexdigest(),'purpose':'frozen original axial slice and local HU/masks for standalone QC redraw; no dependence on production data'})

 for vi,(view,raw) in enumerate([('full',a),('local',a[box])]):
  # LAS -> LPS; then array x,y,z -> channel,z,y,x. Axial display: anterior top, patient right left.
  raw=raw[:,::-1,:].transpose(2,1,0)
  normalized=(np.clip(raw,-150,250)+150)/400
  # Adapt HU to grayscale window, then follow official /255 -> minmax -> CropForeground -> Resize.
  normalized=normalized-normalized.min();normalized=normalized/np.clip(normalized.max(),1e-8,None)
  foreground=CropForeground()(normalized[None])
  frozen=np.asarray(Resize((32,256,256),mode='bilinear')(foreground),dtype=np.float32)
  out=ROOT/f'inputs/{pid}_{view}.npy';np.save(out,frozen)
  rec={'analysis_id':pid,'view':view,'file':str(out.relative_to(ROOT)),'source_volume':str(vpath.relative_to(ROOT.parent)),'source_volume_sha256':hashlib.sha256(vpath.read_bytes()).hexdigest(),'source_mask_sha256':hashlib.sha256(mpath.read_bytes()).hexdigest(),'series_uid':s['series_uid'],'source_shape_xyz':list(a.shape),'source_axis_codes':'LAS','source_spacing_mm':list(map(float,img.header.get_zooms())),'source_affine':img.affine.tolist(),'source_crop_start_xyz':lo.tolist() if view=='local' else [0,0,0],'source_crop_stop_xyz':hi.tolist() if view=='local' else list(a.shape),'crop_raw_shape_zyx':list(raw.shape),'foreground_shape_czyx':list(foreground.shape),'shape':list(frozen.shape),'dtype':str(frozen.dtype),'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'array_sha256':hashlib.sha256(frozen.tobytes()).hexdigest(),'processing':'LAS->LPS by reversing y; transpose xyz->zyx; HU window [-150,250] to [0,1]; volume minmax; official MONAI CropForeground(default >0); Resize(32,256,256), bilinear. HU window/local renal context are task adaptations, not official M3D training preprocessing.','reference_status':'patient_only_not_scan_or_target_gold','localisation':{'basis':'same-grid automatic right kidney + unchanged automatic tumor union, 20 mm physical padding; no expert labels used to choose location','tumor_overlap_right_kidney_fraction':float((tum&kid).sum()/tum.sum()),'kidney_mask_source':str(kidney_path.relative_to(PROJECT)),'kidney_mask_sha256':hashlib.sha256(kidney_path.read_bytes()).hexdigest(),'kidney_mask_on_source_edge':bool(any(np.any(np.take(kid,i,axis=ax)) for ax in range(3) for i in [0,-1])),'tumor_fully_retained':bool(tum[box].sum()==tum.sum()),'right_kidney_mask_fully_retained':bool(kid[box].sum()==kid.sum()),'manual_anatomical_confirmation':False,'left_kidney_min_distance_mm':float(distance_transform_edt(~(nib.load(Path(s['totalseg_output_dir'])/'kidney_left.nii.gz').get_fdata()>0),sampling=img.header.get_zooms())[tum].min())}}
  manifest.append(rec)
  ax=axes[ri,vi*2];ax.imshow(a[:,:,peak].T[::-1],cmap='gray',vmin=-150,vmax=250)
  ax.contour(kid[:,:,peak].T[::-1],levels=[.5],colors=['#78b7a8'],linewidths=.8)
  ax.contour(tum[:,:,peak].T[::-1],levels=[.5],colors=['#bd8a66'],linewidths=.9)
  ax.add_patch(Rectangle((lo[0],a.shape[1]-hi[1]),hi[0]-lo[0],hi[1]-lo[1],fill=False,edgecolor='#9d8ab2',lw=1))
  ax.set_title(f'{pid} 原始轴位 z={peak}；右肾/瘤自动mask\n紫框为肾+瘤20mm范围，{view}输入')
  ax=axes[ri,vi*2+1];idx=int(round((peak-(lo[2] if view=='local' else 0))/(raw.shape[0]-1)*31));idx=max(0,min(31,idx))
  ax.imshow(frozen[0,idx],cmap='gray',vmin=0,vmax=1);ax.set_title(f'{pid} {view} 冻结输入 z={idx}/31\n32×256×256；仅输入QC')
for ax in axes.flat:ax.set_axis_off()
fig.suptitle('真实病例完整体积与肾脏上下文体积：输入及自动定位QC\n仅证明保留自动右肾与瘤mask；无专家扫描/目标对齐，不构成准确性验证',fontsize=14)
fig.savefig(ROOT/'input_qc_zh.png',dpi=180);fig.savefig(ROOT/'input_qc_zh.pdf');plt.close(fig)
(ROOT/'qc_source_manifest.json').write_text(json.dumps(qc_records,indent=2))
(ROOT/'inputs_manifest.json').write_text(json.dumps(manifest,indent=2))
print(pd.DataFrame(rows)[['analysis_id','patient_match','selected_uid_in_official_analysis_manifest','official_patient_series_count','official_patient_study_count']].to_string(index=False))

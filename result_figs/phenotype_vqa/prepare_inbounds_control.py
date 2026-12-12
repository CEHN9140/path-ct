"""Preserve the original control, add an in-frame P001 box matched to target-box size."""
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

ROOT=Path(__file__).resolve().parent
case=json.loads((ROOT/'inputs_manifest.json').read_text())['cases'][0]
old=json.loads((ROOT.parent/'phenotype_pilot/inputs_manifest.json').read_text())['cases'][0]
obj=nib.as_closest_canonical(nib.load(ROOT.parent/'phenotype_pilot'/old['ct_volume']))
mask=nib.as_closest_canonical(nib.load(ROOT.parent/'phenotype_pilot'/old['ct_mask']))
e=case['ct'][0];lo,hi=e['crop_lo'],e['crop_hi'];z=e['plane_index']
plane=np.asarray(obj.dataobj,dtype=np.float32)[lo[0]:hi[0],lo[1]:hi[1],z].T
target=(np.asarray(mask.dataobj)>0)[lo[0]:hi[0],lo[1]:hi[1],z].T
yy,xx=np.where(target);width=xx.max()-xx.min()+1;height=yy.max()-yy.min()+1
radius=int(np.ceil(np.hypot(width,height)/2))
interior=distance_transform_edt(np.pad(plane>-200,1))[1:-1,1:-1]
valid=(interior>radius) & (distance_transform_edt(~target)>2*radius)
valid[:radius+1,:]=False;valid[-radius-1:,:]=False
valid[:,:radius+1]=False;valid[:,-radius-1:]=False
score=distance_transform_edt(~target)*valid;assert score.max()>0
y,x=np.unravel_index(score.argmax(),score.shape)
x1,y1=int(x-width//2),int(y-height//2);x2,y2=x1+int(width),y1+int(height)
assert 0<=x1<x2<plane.shape[1] and 0<=y1<y2<plane.shape[0]
assert not target[y1:y2,x1:x2].any()
original=Image.open(ROOT/case['ct'][1]['image']).convert('RGB')
center=np.rint(np.array([x,y])*np.array([original.width/plane.shape[1],original.height/plane.shape[0]])).astype(int)
true=e['red_box_xyxy'];bw,bh=true[2]-true[0],true[3]-true[1]
box=[int(center[0]-bw//2),int(center[1]-bh//2),int(center[0]-bw//2+bw),int(center[1]-bh//2+bh)]
assert 0<=box[0]<box[2]<original.width and 0<=box[1]<box[3]<original.height
marked=original.copy();ImageDraw.Draw(marked).rectangle(box,outline='red',width=3)
path=ROOT/'inputs/P001/CT_axial_wrong_inbounds.png';marked.save(path)
entry={'label':'axial_location','image':str(path.relative_to(ROOT)),'red_box_xyxy':box,
       'auto_mask_overlap':False,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
case['ct_wrong']=[entry,dict(case['ct'][1])]
(ROOT/'ct_wrong_inbounds_manifest.json').write_text(json.dumps({'cases':[case],
 'scope':'post-hoc corrected in-frame P001 wrong box, same pixel size as true localizer box; only two axial images',
 'old_control_status':'original wrong box partly outside frame; retained but not used as a valid localization robustness test',
 'qc':{'within_image':True,'same_box_size_as_true':True,'auto_mask_overlap':False,'tissue_fraction':float((plane[y1:y2,x1:x2]>-200).mean())}},indent=2))
print('Corrected control saved',box,'image',original.size)

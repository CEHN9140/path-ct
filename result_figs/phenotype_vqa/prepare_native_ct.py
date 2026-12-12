"""Add an exploratory CT input variant using MedGemma's official HU channel windows."""
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
PILOT=ROOT.parent/'phenotype_pilot'
cases=json.loads((ROOT/'inputs_manifest.json').read_text())['cases']
originals={c['analysis_id']:c for c in json.loads((PILOT/'inputs_manifest.json').read_text())['cases']}
for case in cases:
    aid=case['analysis_id'];old=originals[aid]
    obj=nib.as_closest_canonical(nib.load(PILOT/old['ct_volume']))
    volume=np.asarray(obj.dataobj,dtype=np.float32);spacing=np.array(obj.header.get_zooms()[:3])
    axial=case['ct'][0];lo=axial['crop_lo'];hi=axial['crop_hi']
    indices=np.unique(np.rint(np.linspace(lo[2],hi[2]-1,min(16,hi[2]-lo[2]))).astype(int))
    native=[dict(axial)]
    for i,z in enumerate(indices,1):
        plane=volume[lo[0]:hi[0],lo[1]:hi[1],z].T
        channels=[np.rint(np.clip((plane-low)/(high-low),0,1)*255).astype(np.uint8)
                  for low,high in [(-1024,1024),(-135,215),(0,80)]]
        image=Image.fromarray(np.stack(channels,axis=-1))
        physical=np.array([image.width*spacing[0],image.height*spacing[1]])
        size=np.maximum(1,np.rint(physical*768/physical.max())).astype(int)
        image=image.resize(tuple(size),Image.Resampling.BICUBIC)
        path=ROOT/'inputs'/aid/f'CT_native_{i:02d}.png';image.save(path)
        native.append({'label':f'CT_native_{i:02d}','image':str(path.relative_to(ROOT)),
                       'axial_index':int(z),'rgb_window_hu':[[-1024,1024],[-135,215],[0,80]],
                       'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    case['ct']=native
(ROOT/'ct_recipe_manifest.json').write_text(json.dumps({'cases':cases,
    'scope':'exploratory localized axial sampling using official three-channel HU windows; not a full-volume benchmark reproduction',
    'official_example':'https://github.com/google-health/medgemma/blob/main/notebooks/1.5/high_dimensional_ct_hugging_face.ipynb'},indent=2))
print('Prepared official-window variant for',len(cases),'cases')

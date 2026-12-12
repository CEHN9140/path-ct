"""Encode all existing candidate coordinates with CONCH, not GigaPath embeddings."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from openslide import OpenSlide
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor/CONCH'))
from conch.open_clip_custom import create_model_from_pretrained


class PatchDataset(Dataset):
    def __init__(self,path,origins,level,size,transform):
        self.path,self.origins,self.level,self.size,self.transform=path,origins,level,size,transform
        self.slide=None

    def __len__(self):
        return len(self.origins)

    def __getitem__(self,index):
        if self.slide is None:self.slide=OpenSlide(self.path)
        patch=self.slide.read_region(tuple(self.origins[index]),self.level,tuple(self.size))
        background=Image.new('RGBA',patch.size,'white');background.alpha_composite(patch)
        return self.transform(background.convert('RGB'))


def main():
    torch.set_num_threads(4);torch.manual_seed(20261212)
    model,transform=create_model_from_pretrained('conch_ViT-B-16',str(ROOT/'models/conch/pytorch_model.bin'))
    model=model.cuda().eval()
    output=ROOT/'conch_features';output.mkdir(exist_ok=True)
    key=pd.read_csv(ROOT.parent/'phenotype_pilot/blinding_key.csv')
    for row in key.itertuples():
        path=output/f'{row.analysis_id}.npy'
        if (output/f'{row.analysis_id}.json').exists():continue
        wsi=json.loads((ROOT.parents[1]/f'output_kirc/wsi_embeddings/{row.case_id}.json').read_text())
        with h5py.File(wsi['tool_result']['artifacts']['tumor_coordinates_h5_path']) as handle:
            coordinates=np.asarray(handle['source_coordinates'])
            mpp=np.array([handle.attrs['source_mpp_x'],handle.attrs['source_mpp_y']])
            old_size=np.array([handle.attrs['source_patch_width'],handle.attrs['source_patch_height']])
            slide_path=str(handle.attrs['slide_path'])
        # Preserve the existing sequence order; expand each center to a 256um field.
        size=np.rint(256/mpp).astype(int)
        origins=np.rint(coordinates+old_size/2-size/2).astype(int)
        encoded=[]
        with OpenSlide(slide_path) as slide:
            level=slide.get_best_level_for_downsample(float(np.min(256/448/mpp)))
            level_size=np.ceil(size/slide.level_downsamples[level]).astype(int)
        loader=DataLoader(PatchDataset(slide_path,origins,level,level_size,transform),batch_size=64,
                          num_workers=4,pin_memory=True)
        for batch,patches in enumerate(loader):
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                features=model.encode_image(patches.cuda(non_blocking=True),proj_contrast=False,normalize=False)
            assert features.shape[1]==512
            encoded.append(features.cpu().float().numpy())
            if batch%16==0:print(row.analysis_id,batch*64,'/',len(origins),flush=True)
        array=np.concatenate(encoded).astype(np.float16);np.save(path,array)
        np.save(output/f'{row.analysis_id}_coordinates.npy',origins)
        metadata={'analysis_id':row.analysis_id,'feature_count':len(origins),'dimensions':512,
                  'field_width_um':256,'source_level':level,'source_mpp':mpp.tolist(),
                  'feature_normalization':False,'contrastive_projection':False,
                  'selection':'all pre-existing automatic tumor-candidate coordinates, not expert-confirmed tumor or complete tissue coverage',
                  'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        (output/f'{row.analysis_id}.json').write_text(json.dumps(metadata,indent=2))
        if row.analysis_id=='P001':
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                blank=model.encode_image(transform(Image.new('RGB',(448,448),'white')).unsqueeze(0).cuda(),proj_contrast=False,normalize=False)
            np.save(output/'P001_blank.npy',np.repeat(blank.cpu().float().numpy(),len(origins),axis=0).astype(np.float16))
        print('Encoded',row.analysis_id,array.shape,flush=True)


if __name__=='__main__':
    main()

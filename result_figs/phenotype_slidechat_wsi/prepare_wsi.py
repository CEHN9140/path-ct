"""Freeze ten blinded slides and encode tissue patches from the WSI grid."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd
from openslide import OpenSlide
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parent
FIGS = ROOT.parent
RUNTIME = FIGS / "phenotype_vqa"
WORK = ROOT / "inputs"
SEED = 20261213
PATCH_PX = 224
MPP = .5
MIN_CLEAN = .5
MAX_TILES = 6144


def freeze():
    cohort = pd.read_csv(FIGS / "phenotype_region_validation/cohort_79.csv")
    assert cohort.patient_id.is_unique and cohort.groupby("subtype").size().tolist() == [10,15,11,16,27]
    used = pd.read_csv(FIGS / "phenotype_pilot/blinding_key.csv").case_id
    eligible = cohort.loc[~cohort.patient_id.isin(used)].sort_values("patient_id").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    indices = [i for _, g in eligible.groupby("subtype") for i in rng.choice(g.index, 2, replace=False)]
    picks = eligible.loc[rng.permutation(indices)].reset_index(drop=True)
    picks.insert(0, "pilot_id", [f"WSI-{i:02d}" for i in range(1,11)])
    provenance = pd.read_csv(FIGS / "phenotype_image_review/source_provenance.csv")
    paths = provenance.loc[provenance.kind.isin(["wsi","grandqc_mask"])].pivot(index="patient_id",columns="kind",values="path")
    picks = picks.join(paths,on="patient_id",validate="one_to_one")
    picks["wsi_basename"] = picks.wsi.map(lambda value:Path(value).name)
    picks[["pilot_id","patient_id","subtype","wsi_basename"]].to_csv(ROOT/"pilot_source_key.csv",index=False)
    WORK.mkdir(exist_ok=True)
    # Extraction uses the input paths but never receives the subtype mapping.
    picks[["pilot_id","wsi","grandqc_mask"]].to_csv(WORK/"blinded_inputs.csv",index=False)


def grid(slide, qc_mask):
    slide_size = np.array(slide.dimensions)
    native_mpp = np.array([float(slide.properties[k]) for k in ("openslide.mpp-x","openslide.mpp-y")])
    step = np.rint(PATCH_PX*MPP/native_mpp).astype(int)
    x0,y0 = [np.arange(0,size-step_i+1,step_i) for size,step_i in zip(slide_size,step)]
    mx = qc_mask.shape[1]/slide_size[0]
    my = qc_mask.shape[0]/slide_size[1]
    integral = cv2.integral((qc_mask==1).astype(np.uint8),sdepth=cv2.CV_32S)
    L = np.floor(x0*mx).astype(int)
    R = np.minimum(np.ceil((x0+step[0])*mx).astype(int),qc_mask.shape[1])
    T = np.floor(y0*my).astype(int)
    B = np.minimum(np.ceil((y0+step[1])*my).astype(int),qc_mask.shape[0])
    clean = (integral[np.ix_(B,R)]-integral[np.ix_(T,R)]-integral[np.ix_(B,L)]+integral[np.ix_(T,L)])
    clean = clean / ((B-T)[:,None]*(R-L)[None,:])
    rows,cols = np.where(clean >= MIN_CLEAN)
    if len(rows)==0:
        raise ValueError("No eligible WSI tissue patches")
    # Mirror a tissue-wide sample by evenly spacing indices over raster-ordered tissue.
    pick = np.floor((np.arange(min(MAX_TILES,len(rows)))+.5)*len(rows)/min(MAX_TILES,len(rows))).astype(int)
    selected = rows[pick],cols[pick]
    coords = np.column_stack((x0[selected[1]],y0[selected[0]]))
    level = slide.get_best_level_for_downsample(max(1.,float((MPP/native_mpp).min())))
    factor = slide.level_downsamples[level]
    read_size = tuple(np.maximum(1,np.rint(step/factor)).astype(int))
    return coords, level, read_size, {
        "native_mpp":native_mpp.tolist(),"level0_dimensions":slide_size.tolist(),
        "level0_tile_size":step.tolist(),"effective_mpp":(native_mpp*step/PATCH_PX).tolist(),
        "wsi_grid_tiles":int(clean.size),"eligible_tissue_tiles":len(rows),"selected_tiles":len(coords),
        "selected_tissue_fraction":len(coords)/len(rows),"tile_level":level,
        "tile_read_size":list(map(int,read_size)),"tile_order":"raster y then x",
        "grandqc_clean_fraction_min":MIN_CLEAN,
    }


class SlideTiles(Dataset):
    def __init__(self, path, coords, level, size, transform):
        self.path,self.coords,self.level,self.size,self.transform = path,coords,level,size,transform
        self.handle = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self,index):
        if self.handle is None:
            self.handle = OpenSlide(self.path)
        tile = self.handle.read_region(tuple(self.coords[index]),self.level,self.size)
        white = Image.new("RGB",tile.size,"white")
        white.paste(tile,mask=tile.getchannel("A"))
        return self.transform(white.resize((PATCH_PX,PATCH_PX),Image.Resampling.BICUBIC))


def encode(shard, shards, batch_size):
    sys.path.insert(0,str(RUNTIME/"vendor/CONCH"))
    from conch.open_clip_custom import create_model_from_pretrained

    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    # These are local masks linked from the frozen cohort, not uploaded images.
    Image.MAX_IMAGE_PIXELS = 400_000_000
    model, transform = create_model_from_pretrained("conch_ViT-B-16",str(RUNTIME/"models/conch/pytorch_model.bin"))
    model = model.half().cuda().eval()
    entries = pd.read_csv(WORK/"blinded_inputs.csv").iloc[shard::shards]
    for row in entries.itertuples():
        marker = WORK/f"{row.pilot_id}.json"
        if marker.exists():
            continue
        started = time.monotonic()
        with OpenSlide(row.wsi) as slide, Image.open(row.grandqc_mask) as mask:
            coords, level, size, meta = grid(slide,np.asarray(mask))
        tiles = SlideTiles(row.wsi,coords,level,size,transform)
        loader = DataLoader(tiles,batch_size=batch_size,shuffle=False,num_workers=5,
                            pin_memory=True,multiprocessing_context="forkserver")
        features = []
        with torch.inference_mode():
            for tensor in loader:
                emb = model.encode_image(tensor.cuda(non_blocking=True).half(),proj_contrast=False,normalize=False)
                features.append(emb.cpu().numpy())
            if row.pilot_id=="WSI-01":
                blank = transform(Image.new("RGB",(PATCH_PX,PATCH_PX),"white")).unsqueeze(0)
                emb = model.encode_image(blank.cuda().half(),proj_contrast=False,normalize=False).cpu().numpy()
                np.save(WORK/"blank.npy",np.repeat(emb,len(coords),axis=0))
        arr = np.concatenate(features)
        assert arr.shape==(len(coords),512) and np.isfinite(arr).all()
        np.save(WORK/f"{row.pilot_id}.npy",arr)
        np.save(WORK/f"{row.pilot_id}_coords.npy",coords)
        marker.write_text(json.dumps(meta,indent=2)+"\n")
        print(row.pilot_id,arr.shape,round(time.monotonic()-started,1),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--batch-size",type=int,default=48)
    args = parser.parse_args()
    if args.freeze:
        freeze()
    else:
        encode(args.shard,args.shards,args.batch_size)

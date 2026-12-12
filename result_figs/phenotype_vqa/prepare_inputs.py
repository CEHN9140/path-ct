"""Prepare paired, label-blinded views for four focused questions per patient."""
import hashlib
import json
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pandas as pd
from openslide import OpenSlide
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "phenotype_pilot"
PROJECT = ROOT.parents[1]


def main():
    cases = json.loads((PILOT / "inputs_manifest.json").read_text())["cases"]
    key = pd.read_csv(PILOT / "blinding_key.csv").set_index("analysis_id")
    old_images = pd.read_csv(PILOT / "input_image_manifest.csv").set_index("image")
    records, images = [], []
    for case in cases:
        aid = case["analysis_id"]
        output = ROOT / "inputs" / aid
        output.mkdir(parents=True, exist_ok=True)
        wsi = json.loads((PROJECT / f"output_kirc/wsi_embeddings/{key.loc[aid,'case_id']}.json").read_text())
        with h5py.File(wsi["tool_result"]["artifacts"]["tumor_coordinates_h5_path"]) as h:
            slide_path = str(h.attrs["slide_path"])
            mpp = np.array([h.attrs["source_mpp_x"], h.attrs["source_mpp_y"]], float)
        item = {"analysis_id":aid, "path_architecture":[], "path_cytoplasm":[], "ct":[], "ct_wrong":[]}
        with OpenSlide(slide_path) as slide:
            for region, old in enumerate(case["pathology_images"][::2], 1):
                row = old_images.loc[old["image"]]
                center = np.array([row.source_x+row.source_width/2, row.source_y+row.source_height/2])
                for task, width_um, pixels in [("path_architecture",2048,2048),("path_cytoplasm",256,1024)]:
                    size = np.rint(width_um/mpp).astype(int)
                    origin = np.rint(center-size/2).astype(int)
                    level = slide.get_best_level_for_downsample(float(np.min(width_um/pixels/mpp)))
                    level_size = np.ceil(size/slide.level_downsamples[level]).astype(int)
                    patch = slide.read_region(tuple(origin),level,tuple(level_size))
                    background = Image.new("RGBA",patch.size,"white")
                    background.alpha_composite(patch)
                    image = background.convert("RGB").resize((pixels,pixels),Image.Resampling.LANCZOS)
                    label = f"R{region}_{task}"
                    path = output / f"{label}.png";image.save(path)
                    entry = {"label":label,"image":str(path.relative_to(ROOT)),"field_width_um":width_um,
                             "source_xy":origin.tolist(),"source_size":size.tolist(),"source_mpp":mpp.tolist(),
                             "source_level":level,"source_level_downsample":slide.level_downsamples[level]}
                    item[task].append(entry)
        ct = nib.as_closest_canonical(nib.load(PILOT/case["ct_volume"]))
        mask_obj = nib.as_closest_canonical(nib.load(PILOT/case["ct_mask"]))
        assert ct.shape==mask_obj.shape and np.allclose(ct.affine,mask_obj.affine)
        volume = np.asarray(ct.dataobj,dtype=np.float32)
        mask = np.asarray(mask_obj.dataobj)>0
        spacing = np.array(ct.header.get_zooms()[:3])
        points = np.argwhere(mask)
        lo = np.maximum(0,points.min(0)-np.ceil(30/spacing).astype(int))
        hi = np.minimum(mask.shape,points.max(0)+1+np.ceil(30/spacing).astype(int))
        # Positive display axes in canonical RAS; not the conventional radiology layout.
        for name,axis in [("axial",2),("coronal",1),("sagittal",0)]:
            other = [i for i in range(3) if i!=axis]
            plane_index = int(mask.sum(axis=tuple(other)).argmax())
            plane = np.take(volume,plane_index,axis=axis)[lo[other[0]]:hi[other[0]],lo[other[1]]:hi[other[1]]].T
            target = np.take(mask,plane_index,axis=axis)[lo[other[0]]:hi[other[0]],lo[other[1]]:hi[other[1]]].T
            display = np.rint((np.clip(plane,-150,250)+150)/400*255).astype(np.uint8)
            image = Image.fromarray(display).convert("RGB")
            physical = np.array([image.width*spacing[other[0]],image.height*spacing[other[1]]])
            factor = 768/physical.max()
            shape = np.maximum(1,np.rint(physical*factor)).astype(int)
            plain = image.resize(tuple(shape),Image.Resampling.BICUBIC)
            yy,xx = np.where(target)
            bounds = np.array([xx.min(),yy.min(),xx.max()+1,yy.max()+1])
            scale = np.array([shape[0]/image.width,shape[1]/image.height]*2)
            bbox = np.rint(bounds*scale).astype(int).tolist()
            marked = plain.copy();ImageDraw.Draw(marked).rectangle(bbox,outline="red",width=3)
            for suffix,picture in [("location",marked),("original",plain)]:
                path = output / f"CT_{name}_{suffix}.png";picture.save(path)
                item["ct"].append({"label":f"{name}_{suffix}","image":str(path.relative_to(ROOT)),
                                   "axis":axis,"plane_index":plane_index,"crop_lo":lo.tolist(),"crop_hi":hi.tolist(),
                                   "red_box_xyxy":bbox if suffix=="location" else None,
                                   "window_hu":[-150,250],"display_axes":["RAS"[i] for i in other]})
            if axis==2:
                # Place a small, intentionally wrong box in tissue away from the auto target.
                tissue = plane > -200
                radius = np.maximum(1,np.ceil(12/spacing[other][::-1]).astype(int))
                interior=distance_transform_edt(np.pad(tissue,1))[1:-1,1:-1]
                valid = (interior>radius.max()) & (distance_transform_edt(~target)>2*radius.max())
                valid[:radius[0]+1,:]=False;valid[-radius[0]-1:,:]=False
                valid[:,:radius[1]+1]=False;valid[:,-radius[1]-1:]=False
                score = distance_transform_edt(~target)*valid
                assert score.max()>0, aid
                y,x = np.unravel_index(score.argmax(),score.shape)
                wrong = np.array([x-radius[1],y-radius[0],x+radius[1]+1,y+radius[0]+1])
                assert not target[wrong[1]:wrong[3],wrong[0]:wrong[2]].any()
                wrong_bbox = np.rint(wrong*scale).astype(int).tolist()
                wrong_image = plain.copy();ImageDraw.Draw(wrong_image).rectangle(wrong_bbox,outline="red",width=3)
                path = output / "CT_axial_wrong_location.png";wrong_image.save(path)
                item["ct_wrong"] = [{"label":"axial_location","image":str(path.relative_to(ROOT)),
                                      "red_box_xyxy":wrong_bbox,"auto_mask_overlap":False},
                                     dict(item["ct"][-1])]
        for task in ["path_architecture","path_cytoplasm","ct","ct_wrong"]:
            for entry in item[task]:
                entry["sha256"] = hashlib.sha256((ROOT/entry["image"]).read_bytes()).hexdigest()
                images.append({"analysis_id":aid,"task":task,**entry})
        # Contact sheet for input review only, no subtype labels or inferred morphology.
        sheet = Image.new("RGB",(1600,1250),"white");draw=ImageDraw.Draw(sheet)
        for row,task in enumerate(["path_architecture","path_cytoplasm","ct"]):
            entries = item[task] if task!="ct" else item[task][::2]
            for col,entry in enumerate(entries):
                image = Image.open(ROOT/entry["image"]);image.thumbnail((390,380))
                x,y=col*400,row*415+25
                sheet.paste(image,(x,y));draw.text((x,y-20),f"{aid} {entry['label']}",fill="black")
        sheet.save(output/"input_review.jpg",quality=90)
        records.append(item)
        print("Prepared",aid,flush=True)
    (ROOT/"inputs_manifest.json").write_text(json.dumps({"cases":records,"mask_status":"automatic, not expert reference"},indent=2))
    (ROOT/"input_provenance.json").write_text(json.dumps(images,indent=2))


if __name__=="__main__":
    main()

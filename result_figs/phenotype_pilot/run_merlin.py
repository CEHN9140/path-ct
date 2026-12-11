"""Run Merlin's native full-volume kidney report generation on blinded inputs."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor/Merlin"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / "models/hf_modules"))
os.chdir(ROOT / "models")

import torch
from monai.transforms import (Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
                              Spacingd, SpatialPadd, CenterSpatialCropd)
from transformers import StoppingCriteria
from merlin import Merlin
from merlin.data.monai_transforms import ImageTransforms


class ReportEnd(StoppingCriteria):
    def __call__(self, input_ids, scores, **kwargs):
        return input_ids[:, -1].eq(48134)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261211)
    # Every parameter must load from the official complete checkpoint, strictly.
    # Initial ImageNet / language weights are not downloaded redundantly.
    model = Merlin(RadiologyReport=True).to(device="cuda", dtype=torch.bfloat16).eval()
    cases = json.loads((ROOT / "inputs_manifest.json").read_text())["cases"]
    output = ROOT / "results/merlin";output.mkdir(parents=True, exist_ok=True)
    resample_mask = Compose([LoadImaged(keys="image"), EnsureChannelFirstd(keys="image"),
                             Orientationd(keys="image", axcodes="RAS"),
                             Spacingd(keys="image", pixdim=(1.5,1.5,3), mode="nearest")])
    crop_mask = Compose([SpatialPadd(keys="image", spatial_size=[224,224,160]),
                         CenterSpatialCropd(keys="image", roi_size=[224,224,160])])
    for case in cases[args.start:args.start+args.limit]:
        data = ImageTransforms({"image":str(ROOT/case["ct_volume"])})["image"]
        mask = resample_mask({"image":str(ROOT/case["ct_mask"])})
        before = int((mask["image"]>.5).sum())
        retained = int((crop_mask(mask)["image"]>.5).sum()) / before
        inputs = data.unsqueeze(0).to(device="cuda",dtype=torch.bfloat16)
        start = time.monotonic();torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            text = model.generate(inputs, ["Generate a radiology report for kidneys###\n"],
                                  do_sample=False, num_beams=1, repetition_penalty=1.2,
                                  max_new_tokens=192, stopping_criteria=[ReportEnd()], use_cache=True)
        record = {"analysis_id":case["analysis_id"], "model":"stanfordmimi/Merlin",
                  "revision":"66dd07585de79e4d8d70d67806da88f3ccaa5a0c",
                  "checkpoint":"resnet_gpt2_best_stanford_report_generation_average_mtl.pt",
                  "prompt":"Generate a radiology report for kidneys###\n", "raw_response":text,
                  "input_volume":case["ct_volume"], "input_shape":list(inputs.shape),
                  "native_center_crop_mask_retention":retained,
                  "elapsed_seconds":time.monotonic()-start,
                  "peak_cuda_memory_bytes":torch.cuda.max_memory_allocated(),
                  "status":"unreviewed_model_output"}
        (output/f"{case['analysis_id']}_ct.json").write_text(json.dumps(record,indent=2))
        print(f"{case['analysis_id']}: mask retention={retained:.3f}; response={text}",flush=True)


if __name__ == "__main__":
    main()

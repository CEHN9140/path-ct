"""Encode the blinded WSI-LLaVA pilot using the documented GigaPath pooling change."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from openslide import OpenSlide
from PIL import Image
import timm
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from gigapath import slide_encoder


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT.parents[1] / "tools/prov-gigapath/checkpoints"
TILE = 256
MPP = 0.5
TRANSFORM = transforms.Compose([
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def select_tiles(path, mask_path, limit):
    with OpenSlide(path) as slide:
        mpp = np.array([float(slide.properties[f"openslide.mpp-{axis}"]) for axis in "xy"])
        native_step = np.rint(TILE * MPP / mpp).astype(int)
        downsample = float(np.min(native_step) / TILE)
        level = slide.get_best_level_for_downsample(max(1., downsample))
        read_size = tuple(np.rint(native_step / slide.level_downsamples[level]).astype(int))
        dimensions = np.array(slide.dimensions)
        if mask_path:
            with Image.open(mask_path) as mask:
                eligible = np.asarray(mask) == 1
            min_fraction = 0.5
        else:
            thumbnail = np.asarray(slide.get_thumbnail((2048, 2048)).convert("RGB"))
            eligible = (np.ptp(thumbnail, axis=2) >= 18) & (thumbnail.min(axis=2) < 220)
            min_fraction = 0.1
        x, y = [np.arange(n // step + 1) * step for n, step in zip(dimensions, native_step)]
        xb = np.rint(x * eligible.shape[1] / dimensions[0]).astype(int)
        yb = np.rint(y * eligible.shape[0] / dimensions[1]).astype(int)
        integral = np.pad(eligible.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32), ((1, 0), (1, 0)))
        count = (integral[np.ix_(yb[1:], xb[1:])] - integral[np.ix_(yb[:-1], xb[1:])]
                 - integral[np.ix_(yb[1:], xb[:-1])] + integral[np.ix_(yb[:-1], xb[:-1])])
        area = np.diff(yb)[:, None] * np.diff(xb)[None, :]
        rows, cols = np.where((area > 0) & (count >= min_fraction * area))
        total = len(rows)
        if limit and total > limit:
            indices = ((np.arange(limit) + .5) * total / limit).astype(int)
            rows, cols = rows[indices], cols[indices]
        assert len(rows) > 0
    grid = np.stack((cols, rows), axis=1)
    return grid * native_step, grid * TILE, level, read_size, total


class SlideTiles(Dataset):
    def __init__(self, path, coords, level, read_size):
        self.path, self.coords, self.level, self.read_size = path, coords, level, read_size
        self.slide = None

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, index):
        if self.slide is None:
            self.slide = OpenSlide(self.path)
        tile = self.slide.read_region(tuple(self.coords[index]), self.level, self.read_size)
        rgb = Image.new("RGB", tile.size, "white")
        rgb.paste(tile, mask=tile.getchannel("A"))
        return TRANSFORM(rgb.resize((TILE, TILE), Image.Resampling.BICUBIC))


def save_features(model, embedding, coords, output):
    assert embedding.shape == (len(coords), 1536)
    with torch.autocast("cuda", dtype=torch.float16):
        pooled, = model(embedding.unsqueeze(0).cuda(), torch.from_numpy(coords).unsqueeze(0).cuda())
    assert pooled.shape == (1, 576, 768) and torch.isfinite(pooled).all()
    feature = torch.nn.functional.pad(pooled[0], (0, 256)).cpu()
    torch.save(feature, output.with_suffix(".part"))
    output.with_suffix(".part").replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=6144)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(3)
    Image.MAX_IMAGE_PIXELS = 400_000_000
    features = ROOT / "features"
    features.mkdir(exist_ok=True)
    with (ROOT / "inputs/slide_sources.csv").open() as handle:
        sources = {row["pilot_id"]: row for row in csv.DictReader(handle)}

    config = json.loads((CHECKPOINTS / "config.json").read_text())
    model = timm.create_model(config["architecture"], pretrained=False, **config["model_args"])
    model.load_state_dict(torch.load(CHECKPOINTS / "pytorch_model.bin", map_location="cpu"))
    model = model.eval().cuda()
    slide_model = slide_encoder.create_model(
        str(CHECKPOINTS / "slide_encoder.pth"), "gigapath_slide_enc12l768d", 1536, global_pool=True,
    ).eval().cuda()
    with torch.inference_mode():
        for id_ in args.ids:
            path = features / f"{id_}.pt"
            if path.exists() and (id_ != "WSI-01" or (features / "blank.pt").exists()):
                continue
            source = sources[id_]
            offsets, coords, level, read_size, total = select_tiles(source["wsi"], source["grandqc_mask"], args.limit)
            print(id_, "selected", len(coords), "of", total, flush=True)
            if id_ == "WSI-01":
                white = TRANSFORM(Image.new("RGB", (TILE, TILE), "white")).unsqueeze(0).cuda()
                with torch.autocast("cuda", dtype=torch.float16):
                    embedding = model(white).cpu().expand(len(coords), -1).contiguous()
                save_features(slide_model, embedding, coords, features / "blank.pt")
                print("blank features ready", flush=True)
            loader = DataLoader(SlideTiles(source["wsi"], offsets, level, read_size), batch_size=args.batch_size,
                                num_workers=4, pin_memory=True, multiprocessing_context="forkserver")
            with torch.autocast("cuda", dtype=torch.float16):
                embeddings = torch.cat([model(batch.cuda(non_blocking=True)).cpu() for batch in loader])
            save_features(slide_model, embeddings, coords, path)
            path.with_suffix(".json").write_text(json.dumps({"eligible_tiles": total, "encoded_tiles": len(coords)}) + "\n")
            print(id_, "features ready", flush=True)


if __name__ == "__main__":
    main()

"""Run four CONCH tasks on caption-supported controls only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
FIGS = HERE.parents[1]
CONCH = FIGS / "phenotype_vqa"
REFERENCE = FIGS / "phenotype_pathgen" / "reference_data"
OUT = HERE / "outputs"
sys.path.insert(0, str(CONCH / "vendor" / "CONCH"))
from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize

MAPPED = {
    ("tissue_identification", "normal renal tissue"): ("tissue", "normal_kidney"),
    ("tissue_identification", "renal carcinoma tissue"): ("tissue", "tumor"),
    ("tissue_arrangement", "solid arrangement"): ("architecture", "solid"),
    ("cytoplasm", "mixed clear and eosinophilic cytoplasm"): ("cytoplasm", "mixed"),
    ("cytoplasm", "clear cytoplasm"): ("cytoplasm", "clear"),
    ("cytoplasm", "eosinophilic cytoplasm"): ("cytoplasm", "eosinophilic"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(6)
    prompts = json.loads((HERE / "prompts.json").read_text())
    model, transform = create_model_from_pretrained("conch_ViT-B-16", str(CONCH / "models/conch/pytorch_model.bin"))
    model = model.eval().to(args.device)
    tokenizer = get_tokenizer()
    refs = json.loads((REFERENCE / "reference_inputs.json").read_text())
    truth = pd.read_csv(REFERENCE / "reference_truth.csv")
    truth = truth.loc[truth.evidence_state.eq("caption_supported")]
    labels = {(r.id, MAPPED[(r.dimension, r.label)][0]):MAPPED[(r.dimension, r.label)][1]
              for r in truth.itertuples() if (r.dimension,r.label) in MAPPED}
    rows = []
    with torch.inference_mode():
        for task, classes in prompts.items():
            cats = list(classes)
            text = [item for c in cats for item in classes[c]]
            text_features = model.encode_text(tokenize(tokenizer, text).to(args.device), normalize=True)
            grouped = text_features.reshape(len(cats), 3, -1)
            class_features = F.normalize(grouped.mean(dim=1), dim=1)
            for record in refs:
                image = Image.open(REFERENCE / record["file"]).convert("RGB")
                vector = model.encode_image(transform(image).unsqueeze(0).to(args.device),
                                            normalize=True, proj_contrast=True)
                similarities = (vector @ class_features.T)[0].cpu().numpy()
                per_prompt = torch.einsum("d,kmd->km", vector[0], grouped).cpu().numpy()
                wins = np.argmax(per_prompt, axis=0)
                ranks = np.argsort(np.argsort(-similarities, kind="stable"), kind="stable")+1
                for i, category in enumerate(cats):
                    rows.append(dict(reference_id=record["id"], task=task, category=category,
                        reference_label=labels.get((record["id"],task)), pmcid=record.get("pmcid"),
                        evaluation_scope="caption_controls_only", cosine=similarities[i], rank=ranks[i],
                        prompt_1_cosine=per_prompt[i,0], prompt_2_cosine=per_prompt[i,1],
                        prompt_3_cosine=per_prompt[i,2], prompt_top1_agreement=np.mean(wins == i)))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "pathology_validation_predictions.csv", index=False)
    checks = []
    for task in prompts:
        top = result.loc[result.task.eq(task) & result["rank"].eq(1)]
        labeled = top.dropna(subset=["reference_label"])
        checks.append(dict(task=task, caption_labeled_n=len(labeled),
                           caption_top1_agreements=int(labeled.category.eq(labeled.reference_label).sum()),
                           qualifying_reference_n=0, balanced_accuracy=None, macro_f1=None,
                           class_recall=None, confusion_matrix=None, abstention_rate=None,
                           status="unvalidated_no_patient_independent_roi_reference"))
    pd.DataFrame(checks).to_csv(OUT / "pathology_validation_metrics.csv", index=False)
    (OUT / "pathology_validated_tasks.json").write_text(json.dumps({
        "validated_tasks": [], "formal_cohort_inference": False,
        "reason": "Caption panels are preliminary controls, without independent ROI reference and known MPP.",
    }, indent=2)+"\n")
    print(pd.DataFrame(checks)[["task","caption_labeled_n","caption_top1_agreements"]].to_string(index=False))


if __name__ == "__main__":
    main()

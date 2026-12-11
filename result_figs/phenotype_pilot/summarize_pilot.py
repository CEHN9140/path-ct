"""Summarize technical completion; do not estimate clinical accuracy or subtype biology."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
rows, features, sources, reports = [], [], [], []
for path in sorted((ROOT/"results").rglob("*.json")):
    record = json.loads(path.read_text())
    sources.append({"file":str(path.relative_to(ROOT)),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    row = {"analysis_id":record["analysis_id"], "model":record["model"],
           "modality":record.get("modality","ct"),
           "condition":record.get("image_condition","actual_patient_images"),
           "input_view_set":record.get("input_view_set","full_context"),
           "schema_valid":record.get("schema_valid"),
           "elapsed_seconds":record["elapsed_seconds"],
           "peak_cuda_memory_gb":record["peak_cuda_memory_bytes"]/1e9,
           "mask_retention":record.get("native_center_crop_mask_retention")}
    parsed = record.get("parsed_response",{}).get("features",{})
    if "schema_valid" in record:
        complete = all(set(value)=={"status","evidence","observation"} and isinstance(value.get("observation"),str)
                       for value in parsed.values())
        record["schema_valid"] = bool(record["schema_valid"] and complete)
        record["validation_revision"] = "required observation field checked"
        path.write_text(json.dumps(record,ensure_ascii=False,indent=2))
        sources[-1]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        row["schema_valid"] = record["schema_valid"]
    row["feature_count"] = len(parsed)
    row["not_assessable_count"] = sum(x["status"]=="not_assessable" for x in parsed.values())
    row["decisive_feature_calls"] = sum(x["status"] in {"present","absent"} for x in parsed.values())
    rows.append(row)
    if record["model"] == "stanfordmimi/Merlin":
        reports.append({"analysis_id":record["analysis_id"],
                        "raw_response":"\n".join(record["raw_response"]),
                        "mask_retention":row["mask_retention"],
                        "review_status":"unreviewed_model_output"})
    for name,value in parsed.items():
        features.append({"analysis_id":record["analysis_id"], "modality":row["modality"],
                         "model":record["model"], "input_view_set":row["input_view_set"],
                         "source_file":str(path.relative_to(ROOT)),
                         "condition":row["condition"],"feature":name,"status":value["status"],
                         "evidence":json.dumps(value["evidence"]),"observation":value.get("observation"),
                         "review_status":"unreviewed_model_output"})
pd.DataFrame(rows).to_csv(ROOT/"technical_summary.csv",index=False)
pd.DataFrame(features).to_csv(ROOT/"model_feature_calls_unreviewed.csv",index=False)
if reports:
    pd.DataFrame(reports).to_csv(ROOT/"merlin_reports_unreviewed.csv",index=False)
(ROOT/"result_manifest.json").write_text(json.dumps({"result_files":sources,
    "expert_accuracy_assessed":False,"subtype_biological_conclusions":False,
    "tcia_comparison_status":"pending_same_exam_and_lesion_alignment"},indent=2))
print(pd.DataFrame(rows).to_string(index=False))

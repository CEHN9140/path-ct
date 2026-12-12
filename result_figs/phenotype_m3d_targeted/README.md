# M3D true-case targeted exploration

Two true CT cases (P005/P006), four frozen full/local inputs, and four morphology questions per input. No scan/lesion gold alignment; no accuracy is computed. See [中文报告](report_zh.md), [PDF](report_zh.pdf), [输入QC](input_qc_zh.pdf), and [三平面定位QC](renal_context_qc_zh.pdf).

`alignment_audit.csv/json` separates patient, study/date, lesion, and exact-series evidence. Inclusion in the official analysis manifest does not identify the exact sequence read by experts. The published table does not expose individual readers or disagreements. Original reference CSV and official 738-series manifest/digest are preserved under `sources/`.

`inputs/*.npy` are ready for inference. Original tumor masks and automatic right-kidney masks are retained without modification. `inputs_manifest.json` records NIfTI identity, direction, spacing, crop bounds, transforms, shapes, distances, and hashes. Local crops retain the entire automatic right-kidney/tumor union plus 20 mm context; anatomical completeness still needs human confirmation. Whole-volume inputs undergo official foreground cropping before resize. HU windowing and renal-context cropping are explicit task adaptations.

Run the fixed model once per format (checkpoint is already installed in the sibling directory; no download needed):

```bash
python run_targeted.py --model /path/to/existing/m3d
python run_targeted.py --model /path/to/existing/m3d --vqa-space
```

Set `CUDA_VISIBLE_DEVICES` to the intended local GPU. Use the existing agent Python environment with the previously installed M3D inference dependencies. Exact runtime package versions and model/source revisions are in `runtime_manifest*.json`; preprocessing package versions are in `prompt_format_audit.json`. `run_targeted.py` can move with this directory and an existing checkpoint; its default model path is the sibling `phenotype_m3d/models/m3d`. It only requires the four frozen NPYs and their manifest for input.

The original run follows the official demo with no separator after 256 image tokens. The only sensitivity inserts the one ASCII space used in official VQA dataset code; all questions, tensors, generation settings and random seed stay fixed. `raw_results.json` and `raw_results_vqa_space.json` preserve both runs independently. Token 32000 is EOS (`<|endoftext|>`); EOS-only responses are retained as empty responses. No question rewriting or answer-driven reruns were done.

`prepare_inputs.py` rebuilds inputs in the full original project tree and needs the sibling pilot NIfTI files plus production selection summaries/renal masks. `assemble_report.py` regenerates the report and both QC figure sets entirely within this directory; it reads the frozen QC NPZs and locally bundled Chinese font, with no model/vendor/production/sibling dependence. The standalone copy-and-redraw check is recorded in `portability_check.json`. The frozen inference arrays remove those preparation dependencies when running a migrated inference copy. The inherited NIfTI source volumes remain at relative sibling paths; byte hashes match the selected production NIfTIs. `source_linkage_checks.json` records that verification.

`itemwise_exploratory_comparison.csv/json` distinguishes generic endophytic wording (insufficient to separate entirely endophytic from <50% exophytic) from explicit absence of an exophytic component, and keeps patient-reference compatibility separate from accuracy, with every accuracy marked not evaluable. `unassessed_items.csv` lists dynamic enhancement, necrosis, reader disagreement and other unavailable assessments. Raw nonempty statements about enhancing components, renal pelvis/ureter invasion or disease extent remain unverified output.

Public metadata source: https://www.cancerimagingarchive.net/analysis-result/tcga-kirc-radiogenomics/ (DOI 10.7937/K9/TCIA.2014.K6M61GDW). No patient images were uploaded, no new weights were downloaded, and no official examples or blank-volume tests were repeated.

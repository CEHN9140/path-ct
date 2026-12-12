# 肿瘤选区来源复核及五亚型表型证据表

本轮继续前一轮图像初读，核查可疑病理区域的来源，并纠正CT生长方式的分类解释。没有运行新模型、改正式分组/分割、抬高阈值筛选或凭视觉疑点删除区域；没有把AI初读当作人工正常/肿瘤标签。

主要结果见[核查报告](report_zh.md)，五亚型表格见`five_subtype_phenotype_evidence_summary.csv`。这张表区分已获得的患者级CT专家描述与尚未确认的病理医学结论，不能当作五亚型表型已解读完成。

## 文件

- `coordinate_source_audit_79.csv`：原始图块网格→概率CSV→筛选后目标/源坐标→同一WSI的79例核对。全部通过；不等于组织身份确认。
- `displayed_region_predictions_237.csv`：前轮三个展示中心的全部既有模型类别概率及坐标。
- `flagged_regions_with_model_evidence.csv`：四个视觉疑点区域及其实际原始模型记录。
- `growth_pattern_three_categories.csv`：完全内生、外生不足50%、外生至少50%三种类别，保持患者级非缺失分母。
- `five_subtype_phenotype_evidence_summary.csv`：五亚型证据分级总结表。
- `source_hashes.csv`：原始概率表及两级坐标文件的来源、大小和SHA256。
- `cohort_79.csv`、`wsi_fields.csv`、`existing_patient_expert_labels.csv`：冻结的前轮输入。

## 复现

复制本目录后运行：

```bash
python audit_region_sources.py
```

默认仅使用本目录冻结表格重新生成CT分类表、五亚型表和四处疑点表，不读取原项目，也不运行模型。重做完整原始来源核查时才使用：

```bash
python audit_region_sources.py --project-root /path/to/path-ct
```

此模式需要原项目WSI图块、肿瘤筛选的概率和H5文件，并重新冻结来源表。版本见`requirements.txt`。当前不复制前轮的大型图像，原图在`phenotype_image_review/inputs`，图页与坐标编号保持不变；因此**本目录本身不包含可独立复阅的图像**，需要图像时须同时复制前轮目录。

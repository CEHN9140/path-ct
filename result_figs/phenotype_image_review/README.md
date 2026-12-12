# 79例配对病理与CT图像证据核查

本目录围绕现有五亚型79例展开图像核查，不运行新的医学模型，不改正式亚型、原始CT或掩膜。`protocol_zh.md`说明选区、技术标记、观察范围及证据边界。结果入口为`report_zh.md`。

## 查看与追溯

GitHub提供`pdf_volumes/`内分卷PDF：逐例图册四卷（20/20/20/19页），联系表两卷（各10页）。原始合并PDF超过GitHub单文件限制，只保留本地，由`plot_review.py`完整重建；所有图页及输入均已上传。分卷页码对应见`pdf_volumes_manifest.json`，采用相同数据、布局及分辨率重新导出，不裁剪、不降低分辨率。重新生成分卷运行`python plot_review.py --pdf-volumes`，此模式保留已有PNG。直接运行无参数命令仍生成完整合并PDF及PNG。

分卷入口：[逐例图册第1卷](pdf_volumes/paired_image_evidence_79_part01.pdf)、[第2卷](pdf_volumes/paired_image_evidence_79_part02.pdf)、[第3卷](pdf_volumes/paired_image_evidence_79_part03.pdf)、[第4卷](pdf_volumes/paired_image_evidence_79_part04.pdf)；[联系表第1卷](pdf_volumes/contact_sheets_79_part01.pdf)、[第2卷](pdf_volumes/contact_sheets_79_part02.pdf)。

- `paired_image_evidence_79.pdf`：每例一页，CT无标记/红色自动ROI、多连通域补充，以及三个病理区域的两种视野。
- `case_pages/*.png`：上述逐例PNG。
- `contact_sheets_79.pdf`、`contact_sheets/*.png`：按患者ID排序，每页四例，供有限视野技术初读。
- `technical_audit_79.csv`、`ct_components.csv`：全部患者的几何核对、体素量、连通域、期相元数据和来源条码。
- `wsi_fields.csv`：每张病理视野的原切片坐标、读取层级、物理尺度与GrandQC覆盖率。
- `visual_observations.tsv`、`case_review_records.csv`：明确指向图页的AI视觉初读，未经医生核验；不是组织学或影像学参考标准。
- `medical_feature_review.csv`：逐患者逐维度状态。未完成医学判读的项目保留未判读，不能当作阴性计算发生率。
- `existing_patient_expert_labels.csv`、`existing_expert_feature_frequencies.csv`：已有TCIA患者级专家记录与五亚型内非缺失频率；尚未绑定本次扫描、期相和目标灶。
- `source_provenance.csv`：正式输入源路径、大小、hash。完整SVS未在本轮重新计算hash，空值不是通过验证。

## 独立重画

复制整个目录到其他服务器，安装`requirements.txt`，在本目录运行：

```bash
python summarize_review.py
python plot_review.py
```

只需本目录的冻结输入、患者表和字体，不需要原项目、完整SVS、原始三维CT、GPU或模型。重画读取已冻结的切面和病理视野；它不能重新做整卷三维连通域分析，也不能改变WSI选区。`prepare_review.py`用于原服务器重新准备数据，需要`source_provenance.csv`记录的完整源文件。当前未重复打包全部原始CT和SVS。

红线为自动mask label 1，并非医生确认的肿瘤轮廓。CT使用固定[-150,250]HU显示；三正交面只改变方向不重采样。病理保持原H&E颜色，视野约1024/256微米；读取金字塔层级及整数像素取整会带来很小的尺度近似。不能由有限视野未见某特征推断整例阴性，也不能由单期灰度推断强化、坏死或侵犯。

本轮没有用这些初读结论覆盖旧的联合代表图；只有证据能够支持亚型共性后，才有依据称某病例是该共性的代表。

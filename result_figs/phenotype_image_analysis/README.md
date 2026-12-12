# 固定五亚型队列的原图表型实验

输入为 `1f8d52a9c` 对应的 79 位患者和 A–E 亚型，人数 10/15/11/16/27。分析读取原 CT、原 WSI 与现有分割，输出独立于正式特征矩阵。统计单位始终为患者。 [综合结果](final_report.md)

| 实验 | 执行入口 | 本次完成范围 |
| --- | --- | --- |
| CT-1 和 CT-2 | [CT 分析](ct_anatomical/analyze.py) | 一次读取原 CT 同时生成解剖、原 HU 与阈值敏感性结果；分别输出纳入状态 |
| WSI-1 | [CONCH 图注对照](pathology_semantic/validate.py) | 本地权重实跑，保存原分数、任务内排名和提示词一致性；正式任务的验证状态为未通过 |
| WSI-2 | [CellViT 小样本](pathology_nuclei/analyze.py) | 本地原切片小样本实跑，留存核轮廓、患者级统计和翻转稳定性 |

使用项目的 `agent` Python 环境，从仓库根目录运行：

```bash
python result_figs/phenotype_image_analysis/ct_anatomical/analyze.py --workers 5
python result_figs/phenotype_image_analysis/pathology_semantic/validate.py
python result_figs/phenotype_image_analysis/pathology_nuclei/analyze.py --code /path/to/CellViT --checkpoint /path/to/CellViT-256.pth --device cuda:0
```

CT 读取 `output_kirc` 中的当前选定序列及其肾脏掩膜、同期 DICOM 头、肿瘤掩膜和原始 HU NIfTI。CONCH 读取项目已有的权重和图注冻结集。CellViT 使用作者 [CellViT-256 公开 checkpoint 与原实现](https://github.com/TIO-IKIM/CellViT#inference)，原始 WSI 和 GrandQC 从已有来源清单定位。复算脚本校验 checkpoint 指纹，权重和第三方模型代码存放于分析目录之外。若当前 shell 的 conda 动态库覆盖导致 CUDA 不可用，可在调用该环境 Python 前临时取消 `LD_LIBRARY_PATH`。 [共同统计和参数](summarize.py) · [配置](config.yaml)

CT-1 外生比例验证由人工确认表 `ct_anatomical/confirmed_tcia_lesions.csv` 提供 `patient_id,series_uid,evidence`，仅对能追溯到当前 CT 和目标病灶的 TCIA 记录填入。这次无符合条件的记录。WSI-1 的正式像素级和面积级输出需先有患者独立的区域参考。WSI-2 结果为九个视野的技术试跑，组织身份、漏分割及过分割仍待区域级确认。

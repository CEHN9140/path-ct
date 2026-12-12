# ccRCC 专用形态模型可用性

查阅指定仓库的 README、推理入口和三个配置，并查询其 GitHub releases，公开 release 列表为空。仓库所列可下载权重为 ImageNet 骨干，实际推理要求 CA、SPEC_CA、细胞模型三个训练好的 checkpoint，另有分级集成所需模型。本次没有找到可直接取得的任务权重。 [项目与推理命令](https://github.com/cellsvision/ccRCC_Histologic_Grading) · [Release](https://github.com/cellsvision/ccRCC_Histologic_Grading/releases)

| 分支 | 公开配置 | 公开输出 |
| --- | --- | --- |
| CA | 1.0 μm/px，1024×1024 | 癌区二值分割 |
| SPEC_CA | 0.5 μm/px，1024×1024 | 合并的 G4／肉瘤样／横纹肌样区域 |
| Cell | 0.25 μm/px，1024×1024 | G1–G3 细胞定位热图及坐标 |
| Grading | 使用上述输出的切片特征 | LightGBM WHO/ISUP 分级 |

原论文使用两个机构的 708 例以及 TCGA 的 484 例，报告 SYSTH 与 TCGA 的四类分级 micro-AUC 为 0.912 与 0.846。该验证结果适用于其分级任务。当前 79 例与原论文 TCGA 清单的病例级重叠未获核定。代码提供的任务类别也没有覆盖本轮要求的巢状、腺泡状、胞质或血管结构细分。该分支未进入推理。 [对应论文](https://link.springer.com/article/10.1186/s12885-026-17286-3)

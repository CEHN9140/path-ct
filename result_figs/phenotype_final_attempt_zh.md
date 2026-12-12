# 本轮医学生成模型集中试验

病理仅采用完整PathGen-LLaVA和配套PathGen-CLIP-L；CT仅复用既有M3D-LaMed。没有增加模型，没有重做空白图或官方示例，没有输入亚型/组学/预期答案，没有改正式掩膜或最终五亚型。

| 路线 | 已完成 | 实际证据与决定 |
|---|---|---|
| 病理 | 8个冻结文献区域×5问题，共40条；其中3个留出区域来自同一新病例 | 透明、嗜酸两个区域的胞质回答与图注一致，但混合识别不足、组织识别错误且问法间矛盾；微乳头细节未可靠识别。不进入原10例/79例。 |
| CT | 5个患者匹配及UID核查；P005/P006完整/全肾上下文4输入×4题；原格式16条及单空格敏感性16条 | 两种格式分别10/16及7/16空回答，非空回答仍有未证实的病变范围判断。专家扫描/期相/病灶未精确绑定，准确性一律无法评估。不扩展。 |

病理完整权重已补齐，视觉编码器复用旧有`llava-med/pathgen-clip-large`中与官方SHA256完全相同的文件。旧`PathGen-1.6M-main/pathegen-clip-l/pathgen-clip-l.pt`为图文编码器，不是完整可问答模型。权重和代码验证只是技术证据，不代表医学识别已验证。

病理逐项结果：[报告](phenotype_pathgen/report_zh.md)、[15条图注支持维度对照](phenotype_pathgen/reference_review.csv)、[全部40条回答](phenotype_pathgen/responses_review.md)、[输入核查PDF](phenotype_pathgen/reference_input_qc.pdf)。

CT逐项结果：[报告](phenotype_m3d_targeted/report_zh.md)、[报告PDF](phenotype_m3d_targeted/report_zh.pdf)、[全部32条对照](phenotype_m3d_targeted/itemwise_exploratory_comparison.csv)、[完整/局部输入PDF](phenotype_m3d_targeted/input_qc_zh.pdf)、[三平面定位PDF](phenotype_m3d_targeted/renal_context_qc_zh.pdf)。相应PNG均保留。

两个目录均已冻结绘图数据和中文字体，并在没有原生产目录、模型或兄弟目录的独立临时树验证重画PDF/PNG。重新推理的模型权重需使用本机已有副本或按固定revision/hash恢复。完整路径、许可、输入、提示、token和技术核验均随目录保存。

本轮没有获得可据以归纳五亚型共性、差异或选择代表病例的可靠生成式医学表型。下一阶段应优先使用已有专家影像标注及病理报告；没有专家扫描级对应的标签只能保留相应层级的探索性解释，不把模型叙述补成生物学结论。少量参考、未知训练重叠及无医生复核的限制仍保留。

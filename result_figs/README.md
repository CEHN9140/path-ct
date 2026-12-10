# 当前79例、五种最终亚型结果图

本目录整理当前正式 `output_kirc` 五亚型结果，未混用旧版核心群或消融实验。A–E依次对应SUBTYPE01–SUBTYPE05，人数为10、15、11、16、27，合计79/103（76.70%），未归属24例。

## 完整结果图组

在原4.5.2结构图基础上，按当前五型数据重建生物学、影像及临床结果图。新增图用于各自对应章节，**不把所有图塞入4.5.2**。旧版86例、四状态的图片没有复制到本目录。

| 内容 | 当前PDF |
| --- | --- |
| 跨审查患者复现热图 | `fig1_patient_recurrence_heatmap.pdf` |
| 四模态PCoA（包含24例灰色未归属患者） | `fig2_four_modality_pcoa.pdf` |
| Agent真实合并案例 | `fig3_agent_merge_case.pdf` |
| 融合距离PCoA（79例） | `figure_fused_pcoa.pdf` |
| 复现支持次数和支持初始K数 | `figure_recurrence_support.pdf` |
| RNA通路患者热图、分组箱线图、GSEA气泡图 | `figure_rna_pathway_heatmap.pdf`、`figure_rna_pathway_boxplots.pdf`、`figure_rna_pathway_dotplot.pdf` |
| RNA标记基因热图 | `figure_rna_gene_heatmap.pdf` |
| WXS驱动基因二元突变图 | `figure_wxs_oncoplot.pdf` |
| CT特征箱线图和效应量 | `figure_ct_radiomics.pdf`、`figure_ct_effect_sizes.pdf` |
| WSI辅助分类概率均值热图 | `figure_wsi_probability_heatmap.pdf` |
| CT三平面代表病例、WSI代表patch、配对图 | `figure_ct_representative_cases.pdf`、`figure_wsi_representative_patches.pdf`、`figure_radio_pathological_exemplars.pdf` |
| 临床组成 | `figure_clinical_composition.pdf` |
| ClearCode34和TCGA m1–m4参考分类映射 | `figure_known_taxonomy_mapping.pdf` |
| OS曲线及风险集 | `figure_overall_survival.pdf` |

新增16张图均同时提供同名PDF及300 dpi PNG。此前3张结构/案例图保留PDF及`_preview.png`。新增图复现脚本为`build_final_subtype_figures.py`，使用同一项目agent Python环境，另需已安装的lifelines、nibabel、h5py、torch及Pillow。源表、展示矩阵和图像选择记录位于`characterization_source_data`；源文件指纹及每图说明见`characterization_manifest.json`。主要患者级源表均筛为当前79例，代表患者表仅5例，每型1例。

当前CT表为正式预处理所得的标准化特征，图中不标为原始物理单位。当前OS为79例、14事件，全局log-rank P=0.3905；不据图推断已建立预后分层。WSI分类概率是已选肿瘤patch上的平均模型输出，不是组织面积占比，现有全局检验未见BH q<0.05的WSI概率特征。已知分类映射的缺失值显式显示，不从分母排除。更多图注见`characterization_captions.md`。

旧版K=4稳定性曲线、旧版四状态Cox模型和旧版“状态鉴别patch”没有直接移植。当前复现支持图提供对应的已有支持证据；WSI示例仅选已有代表患者内最接近其自身tile均值的图像。图像不构成亚型典型形态或鉴别能力验证。

## 使用

- 正文：`section_4_5_2.tex`，按六个自然段组织，附图1、图2及两张表的插入命令。
- 可选真实Agent案例：`agent_case_optional.tex`，可放本节末尾或方法效果分析处，不打断主体六段结构。
- PDF图：`fig1_patient_recurrence_heatmap.pdf`、`fig2_four_modality_pcoa.pdf`、`fig3_agent_merge_case.pdf`。
- 表：`table1_structure_metrics`及`table2_permanova_permdisp`，均提供CSV和LaTeX。
- 父文档需要`graphicx`和`booktabs`。当前环境未发现LaTeX引擎，片段未编译；图表路径按仓库根目录编译设置。论文模板、字号和浮动位置需在实际主文档检查。
- 重建：在仓库根目录用项目的agent Python环境执行 `python result_figs/build_section_4_5_2.py`，需要NumPy、pandas、SciPy、scikit-learn和Matplotlib。脚本读取现有输出，不重跑Agent或置换检验。

## 分析定义与解释

图1是**跨审查患者复现相似度矩阵**，不是单个初始K的重采样共识矩阵。相似度为共同通过审查集合数除以两人出现集合数的最大值，分母为0时记为0。共有21次计划运行，纳入19次完整运行产生的27个通过审查集合；K7/repeat2失败、K7/repeat3未完成，均未纳入。矩阵全部103例均展示；对角线显示为1，但不参与统计。灰色标注是未归属状态。组内重新排序仅用于显示，不改变标签。

表1仅用79例已归属患者。轮廓系数用`1−复现相似度`计算，负值比例按患者计；整体轮廓系数按患者加权。组内相似度统计不同患者的无序配对，整体值按配对数加权；组间相似度对不同亚型患者配对统计，每亚型一行比较该型与其余已归属患者，整体行每对仅计一次。五型和整体不能用未经加权的均值互相替代。

复现空间平均轮廓系数为0.9118，负值1/79，组内/组间相似度0.9913/0.1171。这些高数值具有筛选依赖性。A–B平均相似度仍为0.8578，不能仅据总体均值声称所有边界清晰；完整两两均值见`subtype_pair_similarity.csv`。24例未归属患者在完整连接阈值0.1下形成14个规模1–3的簇，均未达到最小10例要求，见`unassigned_selection_audit.csv`。这只说明至少一个实际未满足的筛选条件，不表示其他支持条件均满足，也不说明其位于边界。

图2使用正式保存的四模态原生患者距离，坐标由103例共同建立。WSI、RNA、WXS原始负惯量占绝对惯量的19.39%、14.92%、5.16%，不宜忽略。采用Lingoes校正：对非对角平方距离加`2c`，`c=−λ_min`，再开展经典PCoA；CT无需校正。轴百分比以校正后正惯量为分母。校正仅用于坐标展示，原生距离轮廓系数及已有PERMANOVA/PERMDISP结果均不替换。`pcoa_geometry_diagnostics.csv`保存校正常数及惯量；`pcoa_coordinates.csv`保存坐标。未使用标签优化投影、抖动、椭圆或边界假设。

补充单模态轮廓系数见`native_distance_structure_metrics.csv`。整体WSI/CT/RNA/WXS分别为−0.1090/−0.0472/−0.0164/0.1435，不支持“各模态均清晰分离”。WXS中Subtype C全部55对组内距离为0，Subtype A的45对中36对为0，见`native_zero_distance_audit.csv`；投影点可重叠，高轮廓值需结合表征重复模式解释。

表2直接整理已有`representation_global.csv`，未重新置换。四模态均为n=79、5组。已有代码从配置读取置换次数，当前配置为999，但配置哈希与原分析记录不一致，不能据此确认原运行的完整检验参数；这项全局检验也未在当前代码中固定随机种子，重跑不能保证获得完全相同的置换P值。六份核心归属、整合与患者顺序输入均通过原分析保存的哈希核对，配置变化详见`analysis_input_verification.json`。本次核对了R²与Pseudo-F及自由度的代数关系。PERMANOVA和PERMDISP分别进行BH校正，后者仅3个有效模态；WXS空值保持缺失，原输出未保留足以确定失败原因的信息。WSI P=0.021、q=0.063，不能写成已排除离散度影响。显著性为发现空间内的关联，没有独立验证或技术因素调整的含义。

技术混杂因素与亚型标签的关联使用79例，见`technical_confounder_association.csv`；CT技术因素与CT距离的原有检验使用103例，两者是不同分析。组织来源中心、CT期相、设备厂商、型号、重建核、层厚、层间距与标签存在关联。CT期相中有UNKNOWN类别。融合空间的来源中心分析状态为`skipped_missing_geometry_provenance`，没有可用效应量，不能称已排除中心效应。原技术结果来源列于`source_manifest.json`，不重设评价方案、不相加各因素单因素解释度。

图3取自K5/repeat3第4轮，保留真实35+4→39合并。`agent_merge_case.json`含证据请求、完整决策、工具指标、执行前后集合及成员。该合并集合随后被接受；无独立的合并前后改善证明，不宣称其直接产生最终五亚型。案例的候选生成共识几何与图1的复现相似度不同。

## 图表约定与核查

图1回答最终患者复现关系是否呈现组内一致性，图2回答各模态中患者实际如何分布，图3回答Agent如何用真实证据作出局部结构修正。均采用白底、统一的五型颜色、PDF矢量文字；PCoA叠加不同点形。颜色条和直接分组标签共同标识热图。原始数据来源与SHA-256见`source_manifest.json`。

已检查患者唯一性、矩阵范围与患者顺序、配对覆盖、相似度公式、79例互斥归属、R²/Pseudo-F关系、合并成员并集及后续接受记录。PDF图进行实际渲染检查；核查记录见`qa_notes.md`及`characterization_qa.md`。本目录现已扩展包含后续小节的生物学、影像和生存图；4.5.2正文仍只引用结构图及相应表格。

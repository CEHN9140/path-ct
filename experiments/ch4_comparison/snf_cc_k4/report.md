# SNF–CC K=4 的独立亚型表征

固定 K=4 的103例分型已识别出免疫炎症、代谢、突变和影像表型差别。正式五亚型在共有79例上的新增分组主要发生在 K4-1 内部。其余三个 K=4 组分别与正式 C、D、E 型一一对应。这个标签关系决定了如何解读两套分型的异同。

## 分析范围

固定共识划分的四组各有39、31、20、13例。每例归属已对照独立的 K=4 共识缓存和既有无 Agent 实验的冻结名单核验。K4-1 至 K4-4 对应文件中的 WO_AGENT_SUBTYPE01 至 WO_AGENT_SUBTYPE04。全队列进入发现后的独立表征，79例交集仅用于对照已有分型。此前按 PAC 选出的 K=8 仍是另一项实验的主基准。本分析使用既有 CDF 拐点方案选出的 K=4 档案，未重新选 K 或重跑聚类。

CT、RNA、WXS、结构临床、已知分型和技术因素复用正式五亚型的分析函数及统计口径，包括连续特征的 Kruskal–Wallis、ε² 和 BH 校正，组间事后 Mann–Whitney、Holm 校正及 Cliff’s δ。突变发现矩阵采用9,999次置换的总体检验，预定义驱动面板的单组对其余组采用 Fisher 检验及面板内 BH。RNA 使用原始计数分别对四个亚型作 PyDESeq2，再以 Wald 统计量做 preranked GSEA。Hallmark、Reactome、KEGG Medicus 均保留正式流程的 GSEA 结果，核心描述聚焦50项 Hallmark。正式流程的 core-rest 和 candidate-rest 在 K=4 指向同样的患者集合。

TIL 新增24例均完成公开 IDC 二值图和概率图下载、精确切片条码及物理范围核验。沿用源分析 50 μm 网格、GrandQC 清洁组织覆盖≥50% 分母、二值阳性比例、四邻接 Moran’s I 及平均预测概率，并保留25%、75%分母敏感性。TIL 为计算预测，组织分母为切片上质控合格组织。[IDC TCGA-SBU-TIL-Maps](https://portal.imaging.datacommons.cancer.gov/analysis_results/TCGA-SBU-TIL-Maps/) · [新增24例核验](outputs/til_additional_audit.csv)

## 亚型结构及四模态

| 组 | n | CT 轮廓 | WSI 轮廓 | RNA 轮廓 | WXS 轮廓 |
|---|---:|---:|---:|---:|---:|
| K=4 全队列 | 103 | −0.0324 | −0.0247 | 0.0009 | 0.1050 |

共识组内均值0.5231、组间均值0.1619、差值0.3612。全队列的四模态 PCoA 坐标沿用 Lingoes 校正和图表源数据的主轴规则。原始距离的 PERMANOVA/PERMDISP 表是发现表征内的诊断。当前交付保留共识、降维坐标和代表病例来源表，按要求暂缓作图。[患者归属](outputs/membership.csv) · [组对共识](outputs/consensus_group_pairs.csv) · [四模态坐标](outputs/pcoa_coordinates.csv) · [原始距离检验](outputs/representation_global.csv) · [代表 WSI 来源](outputs/representative_wsi_sources.csv)

## 全103例的多模态表征

| 指标 | K4-1 | K4-2 | K4-3 | K4-4 |
|---|---:|---:|---:|---:|
| 患者数 | 39 | 31 | 20 | 13 |
| VHL 突变 | 29/39 | 2/31 | 13/20 | 12/13 |
| PBRM1 突变 | 30/39 | 5/31 | 4/20 | 0/13 |
| BAP1 突变 | 0/39 | 3/31 | 10/20 | 0/13 |
| TIL 阳性比例中位数 | 2.84% | 3.68% | 9.70% | 3.92% |
| Moran’s I 中位数 | 0.344 | 0.320 | 0.428 | 0.353 |
| 差异表达基因，BH < 0.05 | 2,541 | 1,632 | 4,043 | 110 |
| Hallmark GSEA 显著条目，FDR < 0.05 | 17 | 16 | 13 | 5 |

- **K4-1** 为 PBRM1 高突变组，BAP1 未检出。Hallmark GSEA 显示同种移植排斥、IFN-γ 反应、氧化磷酸化、糖酵解负向富集。该组同时包含正式 A、B 及14名正式未归属病例。
- **K4-2** 的 VHL 突变较少，氧化磷酸化、脂肪酸代谢和糖酵解正向富集。共有患者中对应正式 E 型。
- **K4-3** 的 BAP1 突变为10/20，TIL 阳性比例、Moran’s I 和平均预测概率中位数均居四组首位。IFN-γ 反应、炎症反应和同种移植排斥正向富集，脂肪酸代谢负向富集。共有患者中对应正式 D 型。
- **K4-4** 的 VHL 突变为12/13，PBRM1 和 BAP1 均未检出，氧化磷酸化负向富集，符合该组较清晰的突变组合。共有患者中对应正式 C 型。

三项 TIL 总体 BH q 在主分母下分别为0.000273、0.000762、0.000273，25%和75%分母敏感性方向一致。TIL 和 RNA 提供不同层面的队列内证据。免疫相关指标指向 K4-3，病例报告与 TIL 图只追溯到各自标本和切片。[TIL总体检验](outputs/til_omnibus.csv) · [每组TIL表型](outputs/til_subtype_profiles.csv) · [突变频数](outputs/wxs_driver_subtype_summary.csv) · [差异表达](outputs/rna_deseq2_core_rest.csv) · [GSEA](outputs/rna_gsea_core_rest.csv) · [ssGSEA](outputs/rna_hallmark_omnibus.csv)

## 临床与手术病理

结构化临床覆盖103例，M分期98例。年龄、性别、总分期、核分级、T分期及M分期的组间检验均未通过 BH，分级的最小调整 q 为0.0882。手术病理映射使用病例 ID 和完整报告文件标识，100例匹配原始报告文本。肿瘤大小优先使用已核对的同一报告，再提取新增报告中明确以 cm 标记的肿瘤尺寸。同一个字段若有冲突则留空。坏死、侵犯及去分化仅从既有审读证据和明确文本提取，分别保留阳性、阴性、冲突及未记录。新文本提取仍待逐份医学复核，输出的病例数反映报告中明确识别的记载。所有手术标本表型均在患者层面解释。[结构化临床](outputs/clinical_global_association.csv) · [病理报告病例表](outputs/surgical_report_patient_fields.csv) · [原文证据和来源](outputs/surgical_report_evidence.csv) · [病例数与分母](outputs/surgical_report_subtype_summary.csv)

手术病理最大径可用90例。K4-1 至 K4-4 的中位数分别为4.40、4.95、6.40及3.50 cm，有效样本为32、28、17、13，组间检验 q=0.0181。K4-3 的19份可读报告中至少7份有明确坏死记载，另有2例横纹肌样分化。另有肾静脉、肾窦脂肪和肾周脂肪侵犯的明确文本记录。报告覆盖和措辞限制了阳性比例的解释，尤其是侵犯和罕见去分化。

## CT影像和已有分型内部的异质性

455项预先归档的 CT 影像组学中，283项在四组间达到 BH q<0.05。效应量靠前的包括一阶最大值、小区域高灰度强调、GLCM JointAverage 及低灰度长游程强调。影像组学发现特征参与了分型，且期相、厂商和来源中心与 K=4 有关联。这些结果适合解释表型特征及其技术来源，在具体病理成分和强化含义上仍需独立证据。

三维解剖指标另用原质控通过的45例，各组有效样本为15、10、15、5。K4-3 体积与最大径中位数最高（136.7 mL、84.7 mm），K4-4 最小（23.2 mL、41.2 mm），K4-2 球形度与凸包体积比最低（0.772、0.858）。四项的总体 q 在0.0096至0.0106之间。四组影像质控通过比例不同，组间对照限于该有效子集。[455项统计](outputs/ct_omnibus.csv) · [按组限制的形态分布](outputs/k4_full_profiles.csv) · [技术因素](outputs/technical_confounder_association.json)

| 参考体系 | 有效 n | ARI | AMI | 修正 Cramér’s V |
|---|---:|---:|---:|---:|
| ClearCode34 | 76 | 0.1515 | 0.1790 | 0.5305 |
| TCGA m1–m4 | 84 | 0.0864 | 0.0678 | 0.2231 |

K4-3 的13例有 ClearCode34 标签者均属于 ccB。K4-1 的23/29例属于 ccA，K4-2 及 K4-4 仍跨两个标签。既有类别内部的分析沿用每组最少5例门槛及逐特征覆盖核验。ccA 的38例合格患者已可按 K=4 区分 VHL 和 PBRM1。ccB 的38例显示 VHL、PBRM1、BAP1 及三项 TIL 差别。TCGA m3 的13例合格病例显示 VHL 及补体、凝血、同种移植排斥和 IL2–STAT5 通路差别。m4 只有一个 K=4 组达到门槛，以描述性统计呈现。[映射列联表](outputs/known_label_contingency.csv) · [既有类内部统计](outputs/within_known_labels_effects.csv)

## 与正式五亚型的比较

| 总体检验达到调整阈值的项数 | K=4 全103例 | K=4 同79例 | 正式五型79例 |
|---|---:|---:|---:|
| CT影像组学，455项 | 283 | 261 | 265 |
| WXS发现突变，13项 | 4 | 3 | 3 |
| Hallmark ssGSEA，50项 | 6 | 9 | 6 |

全103例的 WXS 差异为 VHL、PBRM1、BAP1 与 ATM，其中 ATM 属于13项 WXS 发现矩阵，超出预定义 ccRCC 驱动面板。按同79人比较，两个分型的三项 WXS 差异依然均为 VHL、PBRM1 和 BAP1。K=4 和正式五亚型的 CT 显著项数相近，K=4 在同79例上识别出的 Hallmark 项数更多。全队列结果与共有患者结果的计数差异同时受组大小、患者构成及多重检验影响。[同79例正式统计](outputs/common_79_formal_omnibus.csv) · [效应量和有效分母](outputs/common_79_effects.csv)

| K=4组 | 正式 A | 正式 B | 正式 C | 正式 D | 正式 E | 正式未归属 |
|---|---:|---:|---:|---:|---:|---:|
| K4-1 | 10 | 15 | 0 | 0 | 0 | 14 |
| K4-2 | 0 | 0 | 0 | 0 | 27 | 4 |
| K4-3 | 0 | 0 | 0 | 16 | 0 | 4 |
| K4-4 | 0 | 0 | 11 | 0 | 0 | 2 |

共有79例 ARI=0.8684、AMI=0.9211、修正 Cramér’s V=0.9933。共有患者的对应关系非常明确，正式五型将 K4-1 进一步划分为 A、B。24名未归属患者在四个 K=4 组均有分布。[交叉表](outputs/k4_vs_agent_overlap.csv) · [归属一致性](outputs/k4_vs_agent_agreement.json)

- **驱动异质性。** K=4 已分开 VHL 背景下 PBRM1 偏高的 K4-1 和 PBRM1 未检出的 K4-4，VHL 突变者中 PBRM1 分别为23/29与0/12。正式分型进一步拆开 K4-1 内的两群患者。其25名正式归属患者中，A 型 PBRM1 为10/10，B 型为6/15，组内驱动面板 q=0.0252。限于 VHL 阳性病例，PBRM1 为10/10与3/9（探索性条件检验 q=0.0040）。该差异是本次对照验证到的具体细分结果，驱动突变参与了发现过程。[驱动组合](outputs/driver_combination_summary.csv) · [K4-1内A/B](outputs/agent_split_within_k4_effects.csv) · [K4-1内限定VHL阳性](outputs/agent_split_within_k4_vhl_tests.csv)
- **免疫异质性。** K4-3 已显示高 TIL、BAP1 富集及 IFN-γ 正向富集，K4-1 的 IFN-γ 负向富集。正式 D 对应 K4-3。A、B 内部比较中 IFN-γ ssGSEA 有名义信号，50项校正后 q=0.1167。该拆分带来的新免疫差异仍需验证。
- **代谢异质性。** K4-2 的氧化磷酸化、脂肪酸代谢和糖酵解 GSEA 为正向。K4-1 的氧化磷酸化及糖酵解为负向，K4-4 的氧化磷酸化为负向。正式 E 对应 K4-2。K=4 已具有相反的代谢方向，A、B 内部未检出通过50项校正的 Hallmark ssGSEA 差别。
- **影像、病理及已有分型。** K=4 已表现出三维 CT 结构、TIL 和 ccA/ccB 内部的多模态异质性。A、B 对照的455项影像组学、三维形态及 TIL 均未检出调整后差别。五型方案可保留这些总体表型，同时支持在 K4-1 内进一步表征 PBRM1 组合。组间影像学和分子结论均来自同一发现队列，外部复现以及医学确认仍待完成。

## 复现与交付

在仓库根目录使用现有 Python 环境运行。现有输出已包含新增24例的派生 TIL 指标和校验审计。需要重建这些派生数据时，先运行 TIL 步骤。公开 DICOM 仅缓存至 /tmp。各分析输出在当前目录的 outputs 下。[源文件和结果哈希](outputs/source_manifest.json)

    conda run -n agent python experiments/ch4_comparison/snf_cc_k4/til.py
    conda run -n agent python experiments/ch4_comparison/snf_cc_k4/run.py all

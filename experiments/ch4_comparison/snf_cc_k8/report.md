# SNF–CC K=8 的独立亚型表征

## 分析范围

固定 K=8 共识划分覆盖103例。按冻结标签 K8_C0001–K8_C0008，组大小分别为13、15、16、11、20、8、13、7。K=8 是此前固定 K 扫描按最小组5例、最低 PAC 规则选出的常规基准（PAC=0.3670）。本次只读取其固定标签、独立共识矩阵和原始发现距离。四模态和生物学表征使用与 K=4 相同的分析入口、阈值和患者数据。79例交集仅用于与正式五型进行同患者描述。

CT 组间检验采用 Kruskal–Wallis、秩效应量 ε² 与 BH，事后比较采用 Mann–Whitney、Holm 和 Cliff’s δ。驱动面板和发现突变沿用 Fisher、置换总体检验及各自的多重校正。RNA 按各组对其余组运行 PyDESeq2，Wald 统计量作为 GSEA 排序。50项 Hallmark ssGSEA 沿用原有 RNA 流程独立统计。TIL 复用 K=4 已核验的同一批103例 IDC 患者级计算结果，使用新的 K=8 标签重新统计。未新增图像或绘图，仅保留 PCoA 坐标、坐标诊断、组对共识与代表 WSI 来源。[固定标签](outputs/membership.csv) · [PCoA坐标](outputs/pcoa_coordinates.csv) · [TIL来源覆盖](outputs/til_coverage.csv)

## 结构与技术限制

| n | 组内共识 | 组间共识 | 共识差值 | CT轮廓 | WSI轮廓 | RNA轮廓 | WXS轮廓 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 103 | 0.4574 | 0.0819 | 0.3755 | −0.0698 | −0.1327 | −0.0381 | 0.1630 |

PERMANOVA 四模态的组间 q 均为0.001，WSI 的 PERMDISP 为 q=0.009，说明 WSI 的组间检验可能同时反映组内离散度差异。WXS 的 PERMDISP 在现有实现中不可估计。共识及原始距离的指标描述发现空间中的分离和离散，解释时也需结合采集因素及特征复用。[组对共识](outputs/consensus_group_pairs.csv) · [原始模态结构](outputs/representation_global.csv) · [技术因素](outputs/technical_confounder_association.json)

## 与正式五亚型的病例映射

下表从各 K=8 组中列出正式五型的归属及剩余患者数。

| K=8组 | 正式 A | 正式 B | 正式 C | 正式 D | 正式 E | 正式未归属 |
|---|---:|---:|---:|---:|---:|---:|
| K8-1 | 9 | 1 | 0 | 0 | 0 | 3 |
| K8-2 | 0 | 0 | 0 | 0 | 14 | 1 |
| K8-3 | 0 | 0 | 0 | 0 | 13 | 3 |
| K8-4 | 0 | 8 | 0 | 0 | 0 | 3 |
| K8-5 | 0 | 0 | 0 | 16 | 0 | 4 |
| K8-6 | 1 | 3 | 0 | 0 | 0 | 4 |
| K8-7 | 0 | 0 | 11 | 0 | 0 | 2 |
| K8-8 | 0 | 3 | 0 | 0 | 0 | 4 |


共有79例的 ARI=0.7006、AMI=0.8166、修正 Cramér’s V=0.9418。D 全部16人位于 K8-5，C 全部11人位于 K8-7。E 分布于 K8-2、K8-3 两组，且这两组的正式归属病例全为 E。A 集中于 K8-1（9/10），B 分布于四个 K=8 组（其中8/15位于 K8-4）。K8-1 和 K8-6 的 A/B 混合组中，A 或 B 至少一方低于5例，因此按原定规则保留描述统计。[一致性](outputs/k8_vs_agent_agreement.json) · [A/B组内有效性记录](outputs/agent_split_within_k8_effects.csv)

## 突变和病理表型

| K=8组 | n | VHL | PBRM1 | BAP1 | TIL阳性比例中位数 | Moran’s I中位数 |
|---|---:|---:|---:|---:|---:|---:|
| K8-1 | 13 | 13 | 13 | 0 | 2.23% | 0.326 |
| K8-2 | 15 | 0 | 2 | 0 | 2.06% | 0.322 |
| K8-3 | 16 | 5 | 7 | 2 | 8.04% | 0.337 |
| K8-4 | 11 | 6 | 2 | 0 | 3.20% | 0.358 |
| K8-5 | 20 | 10 | 3 | 11 | 8.94% | 0.410 |
| K8-6 | 8 | 7 | 5 | 0 | 2.26% | 0.320 |
| K8-7 | 13 | 13 | 0 | 0 | 3.92% | 0.353 |
| K8-8 | 7 | 2 | 7 | 0 | 5.92% | 0.360 |

K8-1 的13例均有 VHL 与 PBRM1 共突变，K8-7 的13例均有 VHL 突变且 PBRM1 未检出，表明常规 K=8 已分开这两类驱动组合。K8-5 的 BAP1 突变为11/20，在驱动面板校正后富集。K8-5 的 TIL 阳性比例和平均预测概率中位数最高，K8-3 的 TIL 阳性比例也偏高。三项 TIL 总体检验中，阳性比例（q=0.0022）和平均预测概率（q=0.0030）通过 BH，Moran’s I 未通过（q=0.1562）。质控覆盖阈值改为25%、75%时结论一致。这些病理表型来自计算预测，分母为质控合格组织。[驱动频数](outputs/wxs_driver_subtype_summary.csv) · [驱动组合](outputs/driver_combination_summary.csv) · [TIL统计和阈值敏感性](outputs/til_omnibus.csv) · [代表WSI来源](outputs/representative_wsi_sources.csv)

手术病理原文匹配100例。K8-5 的19份报告中至少8例有明确坏死记录，18例有可归纳的标本肿瘤大小，最大径中位数6.00 cm。坏死、侵犯和去分化的阳性、阴性、冲突、未记录分别保留。新增文本提取仍需逐份医学复核。结构化临床的总分期、分级及 T、M 分期均未通过总体 BH。[临床检验](outputs/clinical_global_association.csv) · [手术病理分母](outputs/surgical_report_subtype_summary.csv) · [原文证据](outputs/surgical_report_evidence.csv)

## 八组的 RNA 与三维 CT 特征

按每个亚型对其余病例做 PyDESeq2，并在19,449个基因内校正。Hallmark GSEA 的显著项为该对照的通路层面结果。下表选出各组有代表性的富集方向，完整结果保留 NES、FDR、leading-edge 基因和实际组大小。

| K=8组 | 显著差异基因数 | 显著 Hallmark GSEA 数 | 代表性 Hallmark 变化 |
|---|---:|---:|---|
| K8-1 | 148 | 9 | 氧化磷酸化与脂肪酸代谢负向富集 |
| K8-2 | 3,170 | 16 | 氧化磷酸化和脂肪酸代谢正向富集，IFN-γ 和同种移植排斥负向富集 |
| K8-3 | 167 | 12 | IFN-γ、IFN-α 和 TNF–NF-κB 正向富集 |
| K8-4 | 716 | 20 | 同种移植排斥、IL6–JAK–STAT3 和 IFN-γ 负向富集 |
| K8-5 | 3,855 | 12 | IFN-γ、IFN-α、炎症反应和同种移植排斥正向富集 |
| K8-6 | 162 | 25 | WNT–β-catenin 正向富集，氧化磷酸化和糖酵解负向富集 |
| K8-7 | 113 | 10 | 上皮间质转化基因集正向富集，氧化磷酸化负向富集 |
| K8-8 | 183 | 11 | E2F 靶基因和 G2M 检查点正向富集，IFN-α 负向富集 |

K8-2 和 K8-3 的正式归属患者均为 E，但这两组的 IFN-γ GSEA 方向相反，NES 分别为−2.610和+2.706，且均通过 FDR。该比较来自各组各自对其余患者的富集结果，尚未检验 E 内部两组的直接差异。K8-5 的 BAP1、TIL 与 RNA 炎症方向一致。基因集富集描述表达模式，具体细胞组成和形态仍需医学证据。[差异表达](outputs/rna_deseq2_core_rest.csv) · [GSEA](outputs/rna_gsea_core_rest.csv) · [患者级ssGSEA](outputs/rna_hallmark_ssgsea_scores.csv)

455项影像组学中224项总体 BH q<0.05。效应量靠前的有 GLSZM 小区域高灰度强调和 GLRLM 低灰度长游程强调。CT 三维形态沿用既有质控，仅45例有效，8组分别为7、4、6、4、15、3、5、1例。四项总体 q 均为0.0368。K8-5 有15例，体积和最大径中位数为136.7 mL和84.7 mm。K8-7 有5例，分别为23.2 mL和41.2 mm。K8-8 仅1例通过质控，形态数据只用于病例描述。来源中心、层厚及层间距与 K=8 有关联，影像学差异可能部分反映这些因素。[影像组学](outputs/ct_omnibus.csv) · [表型效应和分母](outputs/k8_full_effects.csv) · [各组表型分布](outputs/k8_full_profiles.csv)

## 已有分型内部的异质性

| 参考体系 | 有效患者数 | ARI | AMI | 修正 Cramér’s V |
|---|---:|---:|---:|---:|
| ClearCode34 | 76 | 0.1041 | 0.1825 | 0.6093 |
| TCGA m1–m4 | 84 | 0.0292 | 0.0590 | 0.2348 |

沿用最小组5例的准入规则。在 ccA 的35例有效比较中，70项影像组学与 PBRM1 存在校正后差异。在 ccB 的33例中，三项 TIL 指标及 BAP1、VHL 存在校正后差异。TCGA m1 在18例可比较患者中存在 PBRM1 差异。其余参考类别保留统计结果和描述性表型。[参考分型映射](outputs/known_label_contingency.csv) · [分型内部统计](outputs/within_known_labels_effects.csv)

## 同患者比较与结论

| 总体检验 q<0.05 的项数 | K=8 全103例 | K=8 同79例 | 正式五型79例 |
|---|---:|---:|---:|
| CT影像组学（455项） | 224 | 258 | 265 |
| WXS发现突变（13项） | 7 | 6 | 3 |
| Hallmark ssGSEA（50项） | 8 | 7 | 6 |

全队列的7项 WXS 差异是 VHL、PBRM1、BAP1、ATM、DST、FLG、SPTA1。这里统计的是13项发现特征，驱动面板另有单组对其余组检验。八型已经识别出突变组合、免疫和代谢差异，并将正式 E 的共有病例分布在两个表达模式不同的组。与五型相比，同一79例的影像组学显著项数接近，突变及 ssGSEA 的差异项数有所变化。组数、组大小及所用发现特征都影响这些队列内结果。[正式口径同79例统计](outputs/common_79_formal_omnibus.csv) · [同79例分项效应](outputs/common_79_effects.csv)

## 复现

从仓库根目录使用现有环境运行。入口复用 K=4 流程，并读取其已经验证的24例新增 TIL 派生结果。输入与输出哈希记录在同一输出目录。[来源和校验清单](outputs/source_manifest.json)

    conda run -n agent python experiments/ch4_comparison/snf_cc_k8/run.py all

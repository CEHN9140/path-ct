# 数据与工具来源

既有患者级专家标签来自TCGA-KIRC-Radiogenomics，DOI [10.7937/K9/TCIA.2014.K6M61GDW](https://doi.org/10.7937/K9/TCIA.2014.K6M61GDW)。官方页面标注CC BY 3.0；本目录保留原始CSV，并明确派生频率表与本地扫描级判读的区别。

数据引用：Shinagare AB, Vikram R, Jaffe C, Akin O, Kirby J, Huang E, Freymann J, Sainani NI, Sadow CA, Bathala TK, Rubin DL, Oto A, Heller MT, Surabhi VR, Katabathina V, Silverman SG. (2014). Radiogenomics of Clear Cell Renal Cell Carcinoma: Preliminary Findings of The Cancer Genome Atlas-Renal Cell Carcinoma (TCGA-RCC) Research Group. The Cancer Imaging Archive.

正式CT、自动mask、WSI、自动候选坐标与GrandQC来自既有项目，来源路径及核查范围见`source_provenance.csv`。本轮未训练分割模型，也没有新的医生标签。观察文本来自本轮对实际生成联系表的AI视觉初读，不是新的医学模型推理结果或医生结论。

Python库版本见`requirements.txt`。字体及原始许可证在`fonts/`。完整SVS未在本轮重新hash，不能将源路径和大小当作字节完整性证明；导出的冻结输入及本轮产物另行保存hash清单。

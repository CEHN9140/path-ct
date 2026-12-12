# Quilt-LLaVA实际参考图核查

这是独立的探索性实验目录。先前研究记录见`../phenotype_research/model_reassessment/`，本轮方案见`protocol.md`。本轮不修改最终5亚型、既有代表图、患者分组或原始掩膜。

## 输入和实验范围

作者官方示例1张，加上论文[Features of increased malignancy in eosinophilic clear cell renal cell carcinoma](https://pmc.ncbi.nlm.nih.gov/articles/PMC7756750/)图1的5个H&E区域。原论文与图像按CC BY 4.0使用，裁剪坐标和哈希见`reference_inputs.json`，来源URL见`reference_sources.json`。局部裁剪排除面板文字、标尺和人为选区框，不增添、删除或修改组织内容。下载原图实际为709×1031像素；本轮没有更高分辨率WSI或真实多倍率重新扫描，不能把缩放称为新的显微镜倍率。

5个区域为正常肾组织(A)、ccRCC透明细胞区(B)、混合区(G)、透明细胞放大区(H)、嗜酸性细胞放大区(I)。同一图中区域相互关联，尤其G/H/I来自同一双相标本，不能当成独立患者计算医学准确率。图注支持的内容和待判定内容分开记录；没有经过医生重新裁定，也未排除训练重叠。

每个参考区域分别问组织排列与细胞质；答案、论文诊断、患者信息和亚型不传入提示。作者评估代码使用视觉处理器的resize/center crop；配置另指定pad，因此增加作者`process_images`补边方式作为敏感性比较，两种结果分别保存。增加相同提示的白图和16×16降分辨率对照。原图大小与模型实际336×336输入不同，实际处理后的视图保存在`processed_inputs/`。

原定25份回答已完成：官方示例1份、5区域×2问题×2预处理20份、R02的2问题×2种负/降质对照4份。随后因观察到器官误读，追加仅告知“来源为肾组织、不指定肿瘤诊断”的8份后验探索性回答：R01/R02/R05各2问，加R02空白2问，均采用原评估入口中心裁剪。这8份不是预先冻结的比较，不能混在25份中当独立重复。原回答全部保留。

本轮共33份回答，汇总见`responses_review.md`及`responses_unreviewed.csv`，结果解释见`report_zh.md`，完整性与哈希见`execution_manifest.json`。没有对本项目患者执行新推理。

## 部署与复现

`download_runtime.py`下载固定官方权重和作者源码，使用独立CLIP检查点。`model_manifest.json`记录版本和官方LFS哈希，`vendor_source_manifest.json`记录作者代码commit。所有大型权重和vendor源码被Git忽略，迁移结果包不包含它们；目标服务器需要自行按脚本获取。下载地址均为公开仓库，不需要把患者数据传到外部服务。

本轮使用现有Torch、torchvision及Pillow，并将作者要求的Transformers 4.31.0、tokenizers 0.13.3和accelerate 0.21.0装到临时独立目录，没有改项目环境。版本见`requirements_quilt.txt`。这不是完整复制作者的Torch 2.0.1环境，运行成功不等于论文性能复现。推理采用作者模型类、builder、`llava_v1`模板和图像token；唯一配置重定向是将视觉塔路径指向固定的本地官方CLIP文件。

参考复现命令（在有兼容Python/CUDA环境下）：

```bash
python -m pip install -r result_figs/phenotype_quilt/requirements_quilt.txt
python result_figs/phenotype_quilt/download_runtime.py
python result_figs/phenotype_quilt/prepare_reference_inputs.py
CUDA_VISIBLE_DEVICES=0 python result_figs/phenotype_quilt/run_reference_vqa.py
CUDA_VISIBLE_DEVICES=0 python result_figs/phenotype_quilt/run_reference_vqa.py --kidney-context
python result_figs/phenotype_quilt/summarize_verify.py
```

推理脚本通过`__file__`寻找本目录，可整体迁移；参考图原始文件、裁剪输入和坐标均保留。模型文件需另行下载。脚本检查运行时含检查点全部键，并逐张量检查391个视觉参数的两条精度路径。首次过严的“直接float16完全相等”检查在生成前停止；进一步检查发现，Quilt检查点保存为bfloat16，391项均等于原始CLIP转成bfloat16的结果，而作者加载器将原始float32 CLIP直接转float16，两条舍入路径不同。详见`vision_weight_comparison.json`。本轮不修改作者加载器或视觉权重；分别核对运行时等于官方CLIP的float16值，以及Quilt保存值等于官方CLIP转成检查点dtype的值。不能将该舍入差异写成已经发现模型权重损坏或视觉塔训练改变。

## 解释边界

用户暂时无法安排医生复核，因此保留为探索性结果。原始回答不是标注；答对一张公开图、格式正确、两个预处理回答相同或空白拒答，都不能证明对真实患者普遍正确。低分辨率样本也不能强行标成“所有特征均不可见”，需要按具体可见维度解释。未获得可信核验的维度不称为“通过基础医学验证”，不直接扩展到79例。

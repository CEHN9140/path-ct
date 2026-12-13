# 低倍全景与高倍局部图像试跑准备

2026-12-13。使用同张切片的现成全景与双尺度局部 H&E 像素作为模型输入。试跑病例在推理前固定，患者亚型、分子结果、历史报告、既有 AI 判读和文献参考标签均不进入提示。当前 14 个输入已准备好，尚未启动新模型推理。

## 模型可用性

| 模型 | 本轮核查结果 |
| --- | --- |
| PathChat | 支持显微区域问答。作者在原论文的模型可用性说明中表示，受内部训练数据的隐私与知识产权约束，未公开对应权重。 |
| CPath-Omni | 官方发布页面中，生成式 CPath-Omni 仍标为待发布。已发布的 CPath-CLIP 和重建代码用于视觉编码及图文匹配，不能产生本轮需要的组织形态描述。 |
| Quilt-LLaVA | 已核实项目存在同一官方检查点和直接读取肾组织局部像素的实测。此前出现器官误读，白图问答也生成了具体组织特征。本轮停止重复下载，沿用[既有参考图证据](../phenotype_quilt/report_zh.md)，未将它扩展到本队列。 |
| PA-LLaVA | 官方公开 PLIP、领域对齐和指令微调压缩包，推理支持局部图像。官方指令微调权重需要 `meta-llama/Meta-Llama-3-8B-Instruct` 基座。服务器现有 Hugging Face 凭据读取该基座的 `config.json` 返回 403。申请基座访问权限后可用作者的 PLIP 与 XTuner 指令微调流程继续。 |
| NV-Reason-PathWSI | 官方模型卡提供区域图像问答接口。当前公开文件清单只有配置、tokenizer 和文档，未发布权重。 |

来源：[PathChat 论文](https://www.nature.com/articles/s41586-024-07618-3)、[CPath-Omni 仓库](https://github.com/PathFoundation/CPath-Omni)、[PA-LLaVA 作者代码及推理说明](https://github.com/ddw2AIGROUP2CQUPT/PA-LLaVA)、[PA-LLaVA 权重文件](https://huggingface.co/OpenFace-CQUPT/Pathology-LLaVA/tree/main)、[Llama 3 基座申请页](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)、[NV-Reason-PathWSI 模型卡](https://huggingface.co/nvidia/NV-Reason-PathWSI)。

## 已冻结的输入

| 输入 | 张数 | 提问内容 |
| --- | --- | --- |
| WSI-03、WSI-04、WSI-08 低倍缩略图 | 3 | 可见组织分布和整体排列 |
| 三例的 1,024 μm 局部 | 3 | 可见组织结构和细胞群排列 |
| 同中心的 256 μm 局部 | 3 | 可见胞质和核形态 |
| 对应三种视野的纯白对照 | 3 | 复用相应真实视野的原问题 |
| 已有文献区域 R07 与 R05 | 2 | 分别核查图注支持的实性排列、嗜酸性胞质描述 |

选 WSI-03、WSI-04 以延续此前的同病例对照，加上 WSI-08 做第三例。每例使用已有第一个代表区域的同中心双尺度图。全景缩略图长边为 1,024 像素，双尺度局部图实际文件均为 512×512 像素。同一种视野的白图与 WSI-03 对应视野尺寸相同。原始图像分辨率与模型预处理后的实际输入分辨率需在推理时核实。局部观察只归属于已取样的视野。

[pilot_questions.jsonl](pilot_questions.jsonl) 只包括盲法编号、图像文件名和英文问题。图像和来源记录保存在本地 `inputs/`，其中 `sources.json` 保存切片来源、局部视野宽度、输入尺寸及 SHA‑256，并单独保留文献参考标签。

下一次小试先跑三种白图和两张文献参考。白图出现具体组织形态，或参考图出现明显器官错认和与图注直接矛盾的形态时，停止扩展。通过后才解读三例的九张匹配视野。文献图注对照和三例试跑仅提供探索性依据。

## PA-LLaVA 本地准备进展

- 已下载作者仓库发布的 PLIP 和指令微调压缩包（Hugging Face revision `32bb3deb9fe47c53163fc79aac011b81a8031801`）。两份档案均通过发布方 SHA‑256 校验。
- 使用 XTuner 将 16 个 ZeRO‑2 优化器分片与模型状态合并。生成的本地 `/tmp/pathct-pallava/models/instruction_tuning_consolidated.pth` 包含 549 个张量，其中 448 个是 LoRA 参数，101 个属于视觉投影器。合并只使用作者发布的训练档案，未加载语言基座。
- 作者视觉编码器严格加载 PLIP 权重，并使用官方任意分辨率预处理在 GPU 上读取 R07 文献图和与问题匹配的纯白图。两者均产生有限的 `5 × 197 × 768` 隐藏层张量。此项只验证视觉链路，尚无文本回答，无法评价白图幻觉。
- 已在临时 XTuner 环境核查作者权重转换入口和适配后的开放问答入口，两者的 `--help` 均可运行。对照问题与队列视野问题已分别转换为入口接受的 JSON 格式，保存在本地 `inputs/pallava_controls.json` 和 `inputs/pallava_patient_views.json`。适配保留作者的图像处理、提示模板与生成逻辑，填入本地 PLIP 路径并关闭基准数据集专用评分。
- 使用服务器现有凭据再次请求官方 `meta-llama/Meta-Llama-3-8B-Instruct/config.json` 仍返回 `GatedRepoError 403`。待官方授权后完成面向推理的权重转换并运行五个对照。

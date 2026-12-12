# M3D 官方示例技术运行

本目录是独立模型部署试验，不属于生产分型流程。范围仅为固定官方版本的源码、权重和原始 `example_03.npy` 的 caption 技术运行；没有读取或推理本项目患者 CT，没有训练或修改模型源码。

## 固定来源

- 模型：<https://huggingface.co/GoodBaiBai88/M3D-LaMed-Phi-3-4B/tree/329bed510c2cff0ad3fe6f2a1a7075f45e2706e9>
- 源码及原始示例：<https://github.com/BAAI-DCAI/M3D/tree/63e72005a2304eda74579870239bfc7b04b0edae>
- 权重只取四个官方 safetensors 分片；不取重复的 `model.bin` 或独立 `mm_projector.bin`。下载后逐一匹配 Hugging Face LFS SHA256。

## 推理与依赖

官方 Quickstart 使用 `1×32×256×256`、`[0,1]` 的 npy 和 256 个 `<im_patch>` token。本实验直接载入原始 `example_03.npy`（float32，范围 0–1），只补 batch 维并转 bfloat16，不做重新归一化或空间变换。问题使用官方示例注释中的 caption 文本；为便于复核，使用 greedy decoding（`do_sample=False`、最多256个新token、seed42），而不是示例随机采样。

官方仓库 requirements 的 `transformers==4.39.1` 早于 Phi3 原生类，模型 config 标注 `4.42.0.dev0`。本实验在 `/tmp/pathct-m3d-deps` 使用 `transformers==4.41.2`、`tokenizers==0.19.1`，保留官方 `monai==1.3.0` 和 `einops==0.8.0`，并使用 `accelerate==0.30.1`、`sentencepiece==0.2.0`。已有 torch2.10和numpy2.2.6未替换；实际运行版本另存 runtime manifest。源码不改，eager attention 显式指定。无需安装训练、交互式图像查看或benchmark依赖。

`remote_code_review.json` 记录静态检查结果，`architecture_check.json` 仅记录空权重架构实例化，不代表实际部署或生成成功。

## 复现与产物

执行 `bash result_figs/phenotype_m3d/reproduce.sh`。脚本默认本工作区路径；迁移时修改其 `cd`/Python路径。模型和vendor目录按 `.gitignore` 排除，迁移后通过固定版本下载脚本恢复。公开资源请求不带认证头。所有 GPU 推理限定为指定 A40。

- `revisions_manifest.json`：完整权重文件大小/hash、官方版本及源码归档hash，只有下载校验完成才生成。
- `runtime_manifest.json`：输入hash/处理、依赖、硬件和解码设置，模型加载前写入。
- `loading_info.json`：实际加载检查，缺失/多余/形状不匹配权重均要求为空。
- `official_example_result.json`：仅实际生成成功后写入，保留原始回答、全部输入/输出token及时间/显存。

当前阶段以实际产物为准：缺少 `official_example_result.json` 时不得声称部署推理完成。官方示例没有本项目肾癌形态金标准，技术生成成功也不能称为肾癌形态验证通过。专家准确性未评估，不能替代阅片、定位质量检查或用于确认患者结论。

已核查本地固定源码：`Data/data/examples/` 只有7个 npy，没有人工分割、报告、病例说明或肾肿瘤诊断标签。`LaMed/src/demo/online_demo.py:129–150` 将 example_03 配以肝脏box问题、example_04配肺分割问题、example_05配水盐平衡相关器官box问题；这些是演示提问，不是金标准答案。本目录不完成“可靠肾脏肿瘤参考病例验证”。

本次实际运行已成功，详见 `technical_report_zh.md`。`official_example_result.json` 包含真实模型回答；`loading_info.json`四类加载异常列表均为空。此成功仅为技术运行，仍不构成可靠肾脏肿瘤参考验证。

追加的 `zero_control_result.json` 为同参数全零负对照，空白输入仍生成具体血管病变叙述，提示无图像依据的输出风险。见中文报告；没有计算准确率。`inputs/example_03.npy` 已冻结真实示例，hash与官方原件相同；后续脚本默认读该副本。完整必需推理依赖版本闭包见 `requirements-inference.txt`（含PyTorch官方cu128源），全新独立环境可依此安装。

输入核查图提供PDF与PNG；`plot_input_qc.py`可由冻结`inputs/example_03.npy`重画，需matplotlib及兄弟`phenotype_ct_mask_audit/fonts`中的已打包中文字体。图按数组存储方向显示，不推断解剖侧别。

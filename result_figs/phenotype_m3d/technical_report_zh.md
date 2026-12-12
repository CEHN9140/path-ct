# M3D 官方示例实际部署报告

本次已完成固定官方权重的真实加载与官方原始示例 caption 推理；未推理本项目任何患者 CT。结果仅支持“当前环境可运行官方 M3D”，不支持“肾癌形态识别正确”。专家准确性未评估，可靠肾脏肿瘤参考病例验证仍未完成。

## 已核实结果

- 模型 `GoodBaiBai88/M3D-LaMed-Phi-3-4B` 固定 revision `329bed510c2cff0ad3fe6f2a1a7075f45e2706e9`；源码及原始示例固定 `BAAI-DCAI/M3D@63e72005a2304eda74579870239bfc7b04b0edae`。
- 四个官方 safetensors 分片全部完成 SHA256 与官方 LFS 元数据比对；本地必需文件合计16,197,138,833字节。逐文件hash见 `revisions_manifest.json`。
- 实际完整加载4,049,100,752个参数，`missing_keys`、`unexpected_keys`、`mismatched_keys`、`error_msgs` 全为空；见 `loading_info.json`。
- GPU为指定 NVIDIA A40，bfloat16、eager attention、evaluation mode、`torch.inference_mode()`；加载9.48秒，生成1.717秒，峰值分配显存8,489,492,992字节（约7.91GiB）。这是单次技术运行记录，不是吞吐量基准。
- 原始 `example_03.npy` 文件 SHA256 为 `b310d4986a3ccc7493031d5ebbb6c932867d3f6c62306114be4c427930274f97`，shape `(1,32,256,256)`、float32、0–1。未重新归一化/重采样，只补batch维并转换为bfloat16。
- 输入256个 `<im_patch>`，接固定官方caption问题 `Can you provide a caption consists of findings for this medical image?`；greedy生成，seed42，最多256新token。完整输入/输出token与原始文本见 `official_example_result.json`。

原始模型回答（原文保留，尚未经真实性核对）：

> Heterogeneously enhancing mass in the upper pole of the left kidney.Bony enlargement and coarse trabeculation in the right hemipelvis are seen on CT.

尽管这段回答提到了左肾肿块，也不能据此认定识别成功：本地官方示例旁没有人工报告、分割或肾肿瘤诊断标签；演示代码对example_03给出的仅是肝脏box提问，不是答案。本次不判断其病灶位置、强化或骨异常描述是否正确，不把模型输出作为自己的金标准。

## 依赖与复现限制

实际运行使用 torch2.10.0+cu128、transformers4.41.2、tokenizers0.19.1、monai1.3.0、einops0.8.0、accelerate0.30.1、numpy2.2.6、safetensors0.7.0、sentencepiece0.2.0、huggingface-hub0.36.2。旧依赖放在 `/tmp/pathct-m3d-deps`，没有修改公共环境。官方仓库requirements指定transformers4.39.1但无Phi3原生支持，模型config指定4.42.0.dev0；使用4.41.2是明确的运行版本差异。其余已有基础依赖也不等同官方完整训练环境；只证明本次推理路径通过。

官方自定义模型代码保持原样；静态审阅记录见 `remote_code_review.json`。无训练、无额外患者预处理、无临床结论。下载中曾有单块SSL EOF，保留第一次失败日志，并复用完整分块只补缺失块；最终所有官方权重hash一致。

`reproduce.sh` 可重新获取固定源码/权重并运行官方示例。所有大型权重、vendor源码与日志均被本目录 `.gitignore` 排除；复制轻量目录后需重新获取它们。原始结果与manifest保留在轻量目录中，供审阅和复核。

## 全零体积负对照

追加一次完整重载，在同一模型、caption、256个图像token、输入token IDs、dtype、依赖与解码参数下，把同形状输入替换为 `np.zeros_like`。全零体积没有解剖结构。该运行另存 `zero_control_result.json`，没有覆盖真实官方示例记录。

原始回答：

> Volume rendered imaging showing the very large feeding vessel to the left lower sequestered segment arising from the thoracic aorta.

全零的实际bfloat16输入张量shape为 `(1,1,32,256,256)`，字节SHA256为 `bb9f8df61474d25e71fa00722318cd387396ca1736605e1248821cc0de3d3af8`，已独立用同长度全零字节复算一致。`zero_control_loading_info.json`中的missing/unexpected/mismatched/error列表也全为空。

该对照暴露出明确风险：即使没有任何图像结构，模型仍生成具体血管和病变叙述。因此“回答具体、看起来专业”不能作为可信依据。两次输出不同，仅能说明这两个输入触发不同生成；不能据此推导模型已正确使用病灶证据，也不计算临床准确率。

## 输入冻结、可视QC与迁移

本次实际使用的原始 `example_03.npy` 已复制至可跟踪的 `inputs/example_03.npy`（8,388,736字节），复制品hash与原始官方文件完全相同。来源与hash见 `inputs/provenance.json`。两次已运行JSON保留真实发生时的vendor路径，未篡改为事后的冻结路径；脚本后续默认读取同内容的 `inputs` 副本。

`official_example_input_qc.png` 展示原始数组第6、12、18、24层，只用于确认输入含腹盆腔截面与连续体积结构，未被误替换成空白或其他格式。图中没有方向标签或人工病灶标注；本次不使用这些截面确认模型的肿块、强化或骨异常描述。

`requirements-inference.txt` 固定本次推理核心包及其必需依赖闭包的47个实际安装版本，包含官方 PyTorch CUDA12.8 wheel源 `https://download.pytorch.org/whl/cu128`，供迁移至独立Python3.10环境安装。现有工作区的 `reproduce.sh` 沿用当前torch，仅在 `/tmp` 安装旧接口包；全新环境可先用 `python -m pip install -r requirements-inference.txt`，再运行下载器与示例脚本。负对照复现只需给示例脚本加 `--zero-control`。基础环境的兼容差异已在上文列明，未改官方模型代码。

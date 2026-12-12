# SlideChat 部署和 WSI 输入核对

本轮复用已经获授权且留存校验记录的 SlideChat 二阶段权重。官方代码公开，Hugging Face 模型页可公开访问，文件下载需登录并接受访问条件。本机已有 stage2_pth/mp_rank_00_model_states.pt，15,281,388,256 字节，其下载时的 SHA-256 与官方 LFS 指纹一致。依赖复用 agent 环境和临时目录内的 MMEngine、Accelerate、FairScale 等固定版本。运行时版本和权重加载结果见 [运行记录](pilot_runtime.json)。 [官方权重](https://huggingface.co/General-Medical-AI/SlideChat_Weight) · [官方实现](https://github.com/uni-medical/SlideChat)

官方 WSI 接口接收一系列 512 维 CONCH 图块表示，经过 LongNet、投影层后送入 Qwen2.5-7B-Instruct。官方补充材料使用约 20× 的 224×224 非重叠图块，并去掉背景。本轮沿用约 0.5 μm/px 和该图块尺寸，利用现成 GrandQC 标签 1，在所选整张切片的组织范围建立网格，保留干净比例至少 50% 的格子。每张切片超过 6,144 个合格图块时，按光栅顺序等间距选择 6,144 个。这个上限是本轮试跑的资源约束，输入覆盖全切片组织范围的抽样，不能视为读取了每个组织像素。对此前只用自动候选肿瘤图块并扩大视野的试跑，本轮改变的是覆盖范围、切块口径和问题。 [CVPR 2025 补充材料](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Chen_SlideChat_A_Large_CVPR_2025_supplemental.pdf) · [先前试跑](../phenotype_vqa/vqa_report.md)

沿用公开 WSI 推理脚本的张量布局和聊天视觉插槽，用项目此前核对过的 PyTorch Flash Attention 兼容实现，未改模型权重或重新训练。官方建议大型切片使用 A100 80 GB，README 说明短于 20,480 图块时 RTX 4090 24 GB 可运行。本轮使用 A40 做图块编码、A6000 做生成。采用的是公开二阶段检查点和其固定的配套源码，Nature Cancer 的专家评价成绩只描述论文实验，不能代替本队列的形态验证。 [Nature Cancer 论文](https://www.nature.com/articles/s43018-026-01220-4) · [官方部署说明](https://github.com/uni-medical/SlideChat#computational-resources)

从冻结的 79 例中排除上一轮已测病例，再以固定种子按亚型各抽 2 例，打乱顺序后编号 WSI-01 至 WSI-10。推理脚本只读取编号、图块特征和统一英文问题，患者与亚型对应表独立保存。使用同编号、等图块数的纯白图块序列作为一次图像依赖性对照。全部编码和模型推理在本机运行。 [盲态病例来源](pilot_source_key.csv) · [统一原提示](prompt_en.txt) · [编码](prepare_wsi.py) · [推理](run_pilot.py)

如需复算，在 CUDA 可用的 agent 环境运行 prepare_wsi.py 的 freeze 模式，随后编码，再运行 run_pilot.py。需要已有 CONCH、SlideChat、Qwen2.5 配置和固定的官方源码目录，生成阶段额外使用 MMEngine 0.10.7、Accelerate 1.12.0、FairScale 0.4.13、addict 2.4.0、yapf 0.43.0。大体积特征、坐标缓存和机器路径存放在本地 inputs 目录。

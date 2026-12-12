# PathGen-LLaVA病理形态探索

本轮已完成8个区域、40条问答。结论见[中文结果报告](report_zh.md)：当前证据不支持进入原10例或79例患者；完整原文与逐项图注对照均保留。

本轮范围、进入患者解读的条件见[protocol_zh.md](protocol_zh.md)，实际输入及图注证据见[reference_data/README_参考说明.md](reference_data/README_参考说明.md)。输入核查图同时保存PDF和PNG。正文中的肾组织背景、问题及英文原始回答是模型试验材料；图表说明采用中文。

## 在其他服务器重现

本目录包含原图、固定裁切、来源与许可、图注参考、提示、脚本及中文字体。运行路径均以脚本所在目录为基准，不依赖原项目其他文件。`models/`与`vendor/`为忽略上传的下载目录，固定版本由下载脚本和manifest恢复；模型完整权重约28.4 GB。来源网页和模型说明中的科研用途及图像非商业条款仍需遵守。

使用Python 3.10、CUDA可用的PyTorch环境。`requirements-inference.txt`记录当前实际版本；其中PyTorch CUDA构建需按目标机器安装。先安装依赖，再执行：

```bash
python download_runtime.py
python plot_reference_qc.py
CUDA_VISIBLE_DEVICES=0 python run_references.py
```

只重画核查图时，直接运行`plot_reference_qc.py`即可，不需要模型、LLaVA源码或Transformers；`qc_inputs/`保存用于展示的反归一化模型视野PNG，`qc_inputs_manifest.json`记录hash，实际推理张量另存`processed_inputs/`。独立迁移验证见`plot_portability_check.json`。下载脚本支持通过`HF_ENDPOINT`选择镜像，始终使用固定revision和官方LFS SHA256。

已发现并复用本机原有的HF格式PathGen视觉编码器，文件哈希与官方完全一致，详情见`local_weight_audit.json`。本地源路径只是追溯记录；运行使用复制到本目录的权重，迁移后也可从固定版本恢复。

推理前必须确认`weight_verification.json`中`all_match=true`。`run_references.py`读取盲化输入表，不读取图注答案；模型内部视觉路径只改成本地配套编码器目录，其他权重不改。每张图各问题独立推理，固定生成参数，保存实际输入张量、hash、完整对话、token和回答。已有`responses.jsonl`时会报错，避免覆盖已完成试验。

尚未完成推理时，目录存在不代表已经获得模型结果。应以真实响应文件、运行manifest及后续结果报告为准；不从下载或部署成功推导医学识别能力。

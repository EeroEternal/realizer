# 用 RTX 6000D 做本地视觉审片

生成与评审可以分开运行。生成端使用 FastH3，评审端单独运行 vLLM。仅评审已有素材时无需启动 FastH3。

## 启动评审端

在 GPU 主机准备 NVIDIA Qwen3.8-27B-NVFP4 的完整模型目录、已配置 GPU 的 Docker 和 vLLM 镜像。脚本默认使用vLLM 0.34.0 镜像，可通过环境变量 `VLLM_IMAGE` 指定兼容镜像。先确认目标显卡空闲。

```bash
GPU=0 bash engine/serve_vision.sh /path/to/checkpoint
docker logs -f realizer-vision
```

首次启动要等模型加载和 FlashInfer 调优完成。容器只在主机回环地址发布 18084 端口。已有容器可用 `docker start realizer-vision` 重新启动，用 `docker stop realizer-vision` 释放显存。此服务无鉴权，仅用于可信主机。

## 连接与审片

从工作站连接 GPU 主机，将下面的主机别名替换为实际配置。在另一个终端运行后续命令。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18084:127.0.0.1:18084 p1
```

```bash
curl -fsS http://127.0.0.1:18084/v1/models
uv run --extra studio realizer-film my-project.json --local-vision --out data/local-review
```

已有素材请为每镜配置 `sources`，并把 `retakes` 设为 0。需要生成时另加 `--provider omni`，将 `REALIZER_OMNI_BASE_URL` 指向可用的 FastH3 服务。没有指定生成端时，未提供素材的镜头会生成模拟画面。

`--local-vision` 固定请求工作站回环地址的 realizer-vision，不携带云端模型密钥。它与 `--vision` 互斥。肖像、参考拼图、镜头提示词和候选拼图会传给 GPU 主机。服务不可用时任务报错，避免悄悄换用其他评审方式。重跑前先检查已有片段，必要时用 sources 导入以免重复生成。

在 report.json 里检查每个候选的 scores、notes、status 和 seed。只有首批全部未过线才按新种子逐次重拍。首次重拍按首批最高分候选的反馈追加一条预设摄影指令，此后参考最近一次重拍。每次都从原始提示词开始，避免指令累积。没有可用建议时只换种子。报告中 correction 记录建议，revised_from 和 prompt 记录参考候选及实际提交内容。达到次数限制仍未通过时会保留素材和报告并停止合成。

## 近景示例

[双镜头近景项目](../examples/closeup.json)使用两次独立生成的表演作为第一镜候选。第二镜由入选末帧续拍，同时参照首镜六帧拼图，要求面部连续性达到 80 分。最多会生成四段视频。以下命令会实际占用 GPU。

```bash
uv run --extra studio realizer-film examples/closeup.json --provider omni --local-vision --out data/closeup
```

同一镜头再次送审可能得到不同分数。视觉评审只看抽帧，无法保证每一帧的面部稳定性。背光、远景或转身都可能导致面部证据不足。需要保留这些镜头时，按剧情选择是否启用 min_identity。

# Issue 20 · SoL-Engine 接入复验

## 首轮范围（仅上采样，完整 IC 实测见文末）

本轮用单张 RTX 6000D 验证了 H3 草稿的编码、分块布局、3D 卷积上采样和标准解码。测试素材为北平院门、种子 4181、动态权重 0.65 的 H3 Base 生成片段。只有一个镜头，未启用 Ref2VA 去噪和快速解码器，不能推算成片质量或全流程提速。生产服务没有变更。

- [NVlabs/Sana 固定版本](https://github.com/NVlabs/Sana/tree/a95ad62f8ef298a4fab78476f7258751d7c3516e/models/Open-H3-Regenerate-2K/IC) 的 infer.py、ref2va_ic/encode.py、layout.py、media.py、upscale.py。
- [IC 组件与权重](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC/tree/54a7104b204fb46486cf85c2f600942118186d57) 的 latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors。文件 SHA-256 为 `4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6`。该上采样器来自 LBH-123-AI，NVIDIA 的 IC 工程封装了其节点。
- [NVIDIA ComfyUI 基准](https://github.com/NVlabs/Sana/tree/a95ad62f8ef298a4fab78476f7258751d7c3516e/models/minimax_h3/Sol-H3-ComfyUI/docs/benchmarks) 是单张 RTX 5090 上单阶段 T2VA 的历史结果。BF16、FP8、FP8 加非因果 VAE 的端到端时间分别是 103.89、85.62、79.76 秒。不能将该组数字当作 JagTheHero 两阶段工作流的复现。

## FastH3 接入位置

1. Diffusers 0.43.0 的 MiniMax H3 解码块执行 `z * latents_std + latents_mean` 后才调用 VAE。Realizer 的 `engine/server.py::DistributedVAEProxy.decode` 收到的是变换后的数据。若要跳过下一阶段的 VAE 编码，首选在该变换之前保留已经完成去噪的 `block_state.latents`，只取视频目标，单样本去掉 batch 维，转 BF16。勿将预演引导文件或去噪中间态当作最终样片 latent。
2. IC 要求归一化的 [24,T,H/16,W/16]。按时间、行、列和通道内 2×2 像素打包成 96 列。124 帧对应 37 个时间位置。实测两种尺寸的 patchify 和逆变换逐元素相同，不能据此推断 VAE 重编码与生成 latent 等价。
3. 仍需要草稿像素供 Qwen3-VL 生成视频条件。参考 latent 和上采样后的目标分支各自保留。官方 up3 依次使用 0.834942、0.696852、0.468753、0，第一步按 `(1-sigma)*up + sigma*noise` 混合。单独使用最后一个非零点属于额外实验。IC 还需要 transformer_ref、HyperFlow、LMS Sharp 和 IC LoRA。当前 FL2VA 的加速权重不能直接复用为该组合。
4. 官方输入按 24 fps 取前 124 帧，最少 113 帧，不足时复制尾帧。长片必须先切段并单独处理不足 113 帧的末段。标准 2K 路径使用 1344×768 草稿。704p 及其他比例需要先明确裁切或填边策略。
5. IC 内部使用静音音频条件，最终从草稿复用音轨。原版 media.write_video 对含音频的输入使用 -shortest。用 124 帧、24 fps 和 2 秒静音实测只输出 48 帧。对相同长度的视频先补音频静音，再用 -shortest 限长，保留了 124 帧。无音轨时应跳过音频滤镜。正式交付应校验音视频时间戳及解码帧数。

## 单卡实测

640×384、24 fps、124 帧。左右各复制 16 列边缘像素，得到 672×384。使用 IC 标准 FP32 VAE、256/64 分块和种子 4181，得到 [24,37,24,42]。运行 BF16 3D 卷积上采样器至 [24,37,48,84]，用同一 VAE 解码，左右各去掉 32 列，输出 1280×768。另取上采样后的 latent 测试 2560×1440 的张量尺寸和资源占用，未输出 2K 成片。

| 操作 | 首次计时（秒） | 第二次计时（秒） | PyTorch 分配峰值（GiB） |
|---|---:|---:|---:|
| 标准 VAE 编码草稿 | 26.11 | 未测 | 13.83 |
| 标准 VAE 解码草稿 | 13.10 | 未测 | 10.55 |
| 672×384 → 1344×768 上采样 | 14.31 | 0.64 | 1.54 |
| 1344×768 → 2560×1440 上采样 | 6.01 | 3.23 | 3.74 |
| 标准 VAE 解码 1344×768 | 51.68 | 未测 | 13.00 |

每个尺寸仅测两次上采样，首次包含模型加载。2K 上采样与标准 768p 解码在同卡有时间重叠，分配峰值按进程单独记录。以上时间均在 CUDA 同步后读取，未计入最终 H.264 封装。后续吞吐对比应独占设备，预热后重复测量。

以输入灰度帧为参考，标准 VAE 往返后平均 PSNR 为 36.52 dB。上采样输出按面积缩回输入尺寸后为 31.69 dB。两者都包含 H.264 编码影响。缺少高分辨率真值，这两个指标只能说明源图变化，不能证明高分辨率细节是否真实。0.5 秒处士兵侧脸仍然模糊。

## 后续可选对照

优先做同一份去噪结果的两路对照，分别保留解码之前的归一化 latent 和对 MP4 再编码的 latent，固定 Qwen 输入、噪声、IC 权重、up3 调度与解码器。记录接缝、招牌、侧脸、动作和时长。随后在同一个精修 latent 上单独比较标准与 24 层非因果 VAE，避免将解码器差异算作去噪收益。

## 运行三步 IC 精修

Realizer 通过独立命令调用上游 infer.py。需要 FFmpeg、ffprobe、PyAV、支持 MiniMax H3 的 Diffusers 及相应的 CUDA 运行环境。先按上面的固定版本准备 IC 源码和权重目录。源码目录必须包含 infer.py 及 ref2va_ic，权重目录应包含 config.json、base_model、latent_upsampler、lora、sharp 和 assets。使用上游 download.py 准备权重时应保留 LMS Sharp 的曲线文件。若复用已有 H3 基座，需确认包含 transformer_ref 和分词器、处理器、文本编码器及 VAE 等组件。

```bash
python -m realizer.film_sol shot.mp4 \
  --root "$SOL_IC_ROOT" --weights "$SOL_IC_WEIGHTS" \
  --devices 0,1,2,3,4,5,6,7 --seed 4181 --resolution 768p \
  --caption 'A lateral tracking shot of an old Beijing courtyard gate.' \
  --out shot-ic.mp4
```

- 按相同方式使用 `--resolution 2k` 可选择 2560×1440 目标画布。768p 模式选择能容纳输入的最小草稿画布，最大为 1024×576。2k 模式使用 1344×768 草稿。按原比例缩放、居中填边，精修后去掉边距。画面内容最终适配所选画布的最大偶数宽高，5:3 源在两档输出分别为 1280×768 和 2400×1440。
- 每次处理一个方形像素、恒定 24 fps、113 至 124 帧的单镜头。长片应先按镜头处理，不会自动截取前 124 帧。输入先转为无音轨的 FFV1，最终将第一条音轨转成 AAC 并补齐或裁到画面长度。默认使用标准 VAE。选择 `--vae fast` 需要额外的 fast_vae 代码和解码器权重。
- 运行时显式选择 PyTorch native 注意力和 up3。卡数需整除 56 个注意力头，支持 1、2、4、7、8 张。卡数允许不等于显存一定足够。正式输出文件仅在帧数、尺寸和音轨检查通过后创建，拒绝覆盖已有成片。
- 本入口走草稿文件再编码，仍需要完整的 Qwen 和 VAE 编码。它没有开启服务端 latent 缓存。

## 8 × RTX 6000D 完整 IC 实测

同一条 640×384、24 fps、124 帧的无声草稿，种子 4181，提示词为 “Two soldiers walk to the right through an old Beijing courtyard. Weathered red pillars, brass studs, grey bricks. Warm sunlight. The camera tracks left.”。两档独立从原始草稿生成。采用 Diffusers 0.43.0、PyTorch 2.14.0+cu130、原生注意力、8 路上下文并行、HyperFlow 316 层线性映射、IC LoRA 312 层线性映射和 Sharp 1.0。两次均使用标准 VAE。

| 输出 | 条件编码 | 模型准备 | 三步去噪 | 上游解码和写片 |
|---|---:|---:|---:|---:|
| 1280×768 | 43 s | 237 s | 37.8 s | 49 s |
| 2400×1440 | 70 s | 74 s | 154.1 s | 173 s |

各阶段为上游单次日志，未含 Realizer 前后处理。第二次运行时基座文件可能已缓存，不宜对比模型准备时间。两次输出均为 124 帧、5.167 秒。源文件无声，短音轨保护另由 FFmpeg 集成测试覆盖。

| 版本 | 建筑投影误差 px | 门内光流误差 px/帧 |
|---|---:|---:|
| 原片 | 0.456 | 1.519 |
| 首轮仅卷积上采样 | 0.510 | 1.730 |
| IC 768p | 0.516 | 1.570 |
| IC 2K 画布 | 0.533 | 1.553 |

每版先用 FFmpeg area 缩放到 640×384，使用相同 Blender 参考和连续初始化投影评估。门内运动评估覆盖 117 个帧间区间、406,693 个参考采样点。首轮仅上采样采用边缘复制，本轮采用黑边填充，且两档的草稿画布不同，不能把所有差异都归因于 IC。建筑偏差有小幅增加。第 13 帧侧脸仍软，2K 画布没有明显恢复远景五官。建议先以 768p 做镜头复核，再按交付需要选择高分辨率。不要将单个镜头的数值用作全片门槛。

## 同一份 IC latent 的解码对照

沿用上面的北平院门镜头和种子，在每种分辨率分别保存一次 up3 的最终归一化 BF16 latent。每个解码器各用一张 RTX 6000D，CUDA 能力为 12.0。固定版本的 FastVAE 在该卡自动选择 PyTorch 参考实现。本次显式选择 ref，未测试融合 CUDA 内核。需要上述 IC 权重仓库同一版本的 `infer/ref2va_ic/fast_vae/` 和 `vae_fast/fast_h3_vae_v2_24l.safetensors`，权重 SHA256 为 `b7527bf0dbac4b4ffc37e106478e5caabc96894f29cd1ebfe38cea0b44982eb0`。

| 交付尺寸 | 解码器 | 解码秒数 | 峰值分配 GiB | 对标准版 RGB PSNR | 建筑误差 px | 光流误差 px/帧 |
|---|---|---:|---:|---:|---:|---:|
| 1280×768 | 标准 | 44.55 | 13.00 | — | 0.516 | 1.570 |
| 1280×768 | 24 层 ref | 7.57 | 31.70 | 39.08 dB | 0.521 | 1.571 |
| 1280×768 | 24 层 ref，分批 | 7.33 | 23.73 | 39.08 dB | 未测 | 未测 |
| 2400×1440 | 标准 | 163.82 | 21.40 | — | 0.533 | 1.553 |
| 2400×1440 | 24 层 ref，分批 | 22.80 | 66.77 | 41.55 dB | 0.535 | 1.554 |

每行一次独立进程计时，包含输出转 CPU，排除加载权重、写片、裁边和音频处理。PSNR 使用写片前 124 帧完整画布的 RGB 均方误差。运动指标在裁边交付后按上节流程测量。768p 的两种 ref 结果相互比较为 62.38 dB，最大绝对差为 4/255。分批只切分前馈网络的时间维，每批两个 latent 时间位置，保留所有注意力窗口和全局令牌。快速版改变像素且占用更多显存，不能从此实验推断人脸清晰度或全流程加速比。默认仍使用标准解码。

### 一次出片和独立复测

```bash
realizer-sol shot.mp4 --out preview.mp4 --save-latent \
  --root "$SOL_IC_ROOT" --weights "$SOL_IC_WEIGHTS" \
  --devices 0,1,2,3,4,5,6,7 --resolution 2k --seed 4181 \
  --vae fast --vae-engine ref-chunked

realizer-sol-decode shot.mp4 --latent preview.latent.pt --out comparison.mp4 \
  --root "$SOL_IC_ROOT" --weights "$SOL_IC_WEIGHTS" --engine standard
```

一次出片的 ref-chunked 选项仅在独立 IC 工作进程里替换 FastVAE 类，不修改上游文件。加载后要求 768p 至少剩余 27 GiB、2K 至少剩余 72 GiB，显存不足时直接报错。普通 ref 和 auto 仍遵循上游的显存估计和标准解码回退逻辑，检查日志中的实际解码器。

独立复测也可指定 `--engine ref --ff-chunk 2`。传入生成该 latent 的同一个原始镜头，供裁边、帧数和音轨恢复。上游文件未记录原始画幅、音轨或镜头标识，无法识别误配。此处复用的是 IC 去噪后的最终结果，草稿编码和 IC 去噪仍在首次运行时执行。

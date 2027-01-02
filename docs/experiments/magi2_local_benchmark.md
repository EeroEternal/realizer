# 本地 MAGI-2 (NVFP4) Sand Ark 接入与冻结 I2V 基准实测

关联 Issue #20。本文记录 `engine/magi2_server.py` 的本地 Sand Ark 兼容服务用法，以及在冻结的 4 条 I2V 基准（Case A 英文近景对白、Case B 雨夜霓虹街长镜头，各 seed `1951 / 1952`）上对开源量化权重 `mesmertech/MAGI-2-NVFP4` 的端到端客观指标与冷/热启动耗时实测。

> **对比口径声明**：本基准为新冻结的「单首帧 I2V」协议，**不混入**历史上 `384×224` 无对白身份实验（`docs/experiments/issue20_sol_engine.md`）或双参考 Ref2VA 历史数据。第 2.1、2.2 节报告原生指标，跨模型比较请看第 2.3 节。

---

## 1. 冻结基准协议

- **原生画布**：MAGI-2 用 848×480，FastH3 要求宽高为 32 的倍数，采用 864×480。
- **目标时长与帧率对齐**：目标约 `5.20s`
  - **MAGI-2**：`5.0s` 请求 → `65 帧 @ 12.5 fps = 5.20s`（16 步 Euler，无 CFG，原生 44.1 kHz 立体声）
  - **FastH3**：`124 帧 @ 24 fps = 5.17s`（按时间戳对齐，显式标注帧率与帧数差异）
- **条件输入**：仅使用首帧图像（纯 I2V，不传 R2V 参考图/视频/音频）；Case A 的角色参考照 `data/h3lab/actor.jpg` **仅用于 SFace 离线评分**。
- **随机种子**：`1951`、`1952`（每组 2 个 seed，共 4 条片段）
- **实测推理配置**：
  - 模型：`mesmertech/MAGI-2-NVFP4`（41 shards, `253.55 GiB`）+ `unsloth/Qwen3.5-27B-GGUF`（`Q4_K_M`, `15.6 GiB`）+ `Wan2.2_VAE.pth` + `sand-ai/MAGI-2-TurboVAED` + `ear_vae_44k.pyt`
  - 后端：`ComfyUI-MAGI2Wrapper` 无头后端 + `WeightSession` 持久化缓存（`ram_cache_gb=260`, `vram_cache_gb=auto`）
  - 硬件：单张 NVIDIA GeForce RTX 5090（`32 GiB` VRAM，`sm_120`）+ `1 TiB` 主机内存

FastH3 使用 8 张 RTX 6000D，fl2va 分区、Base FP8、24 步、flow_shift=12，关闭编译。仅上传首帧，duration=124/24。因容器内 NVENC 探测崩溃，本次使用 libx264（fast，CRF 14）编码，未修改服务默认编码器。编码差异会影响清晰度和 PSNR。

### 冻结原始 Prompt 与素材

| Case | 首帧素材 | 评分参考图（不输入模型） | 原始 Prompt（逐字冻结） |
| --- | --- | --- | --- |
| **A（英文近景对白）** | `data/h3lab/memory/first.png` | `data/h3lab/actor.jpg`、`data/h3lab/memory/first.png` | `Medium close-up. The young American soldier in an olive drab uniform leans out of the stationary train window. He turns towards his friend, smiles briefly and says in English, "See you around, old friend." His lips relax as he looks down. Gentle handheld push in. Soft daylight, clearly resolved eyes, period color film. Single continuous shot. No music or captions.` |
| **B（雨夜街景长镜头）** | `data/frames/a6e421b87892.jpg` | — | `A single continuous slow forward dolly down the rainy neon street. Keep storefronts and signs fixed in the scene. An approaching car passes the camera. Natural stereo rain and tire sounds. No dialogue, music or captions.` |

---

## 2. 实测结果总表

### 2.1 Case A：英文近景对白（身份保持 + 唇音同步）

使用仓库既有评估函数 `realizer.film_face_eval.compare_many(..., stride=1, sface=True)`（`sface-2021dec`）、`realizer.film_identity_loss.identity_loss` 与 `realizer.film_performance.analyze(..., vad_model=silero_vad.onnx, lips=True)`：

| 后端 | Seed | 帧数 / FPS | 检出/匹配帧 | 对照 `actor.jpg` (Med / P10 / Weak / Loss) | 对照 `first.png` (Med / P10 / Weak / Loss) | 清晰度中位数 | 唇音同步 (`lip_timing`) |
| --- | ---: | --- | ---: | --- | --- | ---: | --- |
| **MAGI-2 (NVFP4)** | `1951` | 65 / 12.5 | `65 / 65` | `0.6180 / 0.5927 / 0.5853 / 0.396500` | `0.9011 / 0.8485 / 0.8397 / 0.127400` | `420.63` | `corr=0.302` (`inconclusive`, 短句 1.2s) |
| **MAGI-2 (NVFP4)** | `1952` | 65 / 12.5 | `65 / 65` | `0.6322 / 0.5811 / 0.5786 / 0.393975` | `0.9095 / 0.8624 / 0.8327 / 0.121475` | `518.86` | `corr=0.489` (**`near_zero`, `lag=0ms`**) |
| **FastH3 (I2V 基线)** | `1951` | 124 / 24 | 124 / 74 | 0.6119 / 0.4106 / 0.4094 / 0.489050 | 0.8407 / 0.6001 / 0.5814 / 0.284275 | 335.60 | inconclusive（有效发声不足） |
| **FastH3 (I2V 基线)** | `1952` | 124 / 24 | 74 / 74 | 0.6190 / 0.5489 / 0.5219 / 0.422800 | 0.8796 / 0.8370 / 0.7410 / 0.165700 | 360.25 | inconclusive（有效发声不足） |

原生表的匹配帧取同一模型两个种子的检出交集。FastH3 的两条片段都有音轨，无法据此估计同步延迟。

**MAGI-2 主观审片与音频核查补充（Case A）**：
- 两个 seed 均在 65/65 帧保持了极高的人脸身份、皮肤纹理、军装细节与火车车窗结构锁定，无崩脸或塑料感；均完整清晰地说出了英文台词 `"See you around, old friend."` 且无字幕。
- `seed 1951` 在 `2.2–3.5s` 开口，随后自然低头放松嘴唇，全程无配乐、纯自然环境底噪（由于 12.5 fps 下发声窗口仅 ~1.2s，其余 4s 微笑/静默，自动相关值偏低为 `0.302`，但目测/耳听口型对齐准确）。
- `seed 1952` 在 `1.0–2.2s` 开口，`lip_timing` 自动判定 `near_zero`（`0ms` 延迟），但后半段渗入了轻微弦乐铺底，未严格遵守 `No music`。

### 2.2 运动稳定性、首帧锁定与冷/热启动耗时（Case A & B）

| 片段 | 后端 | 缓存状态 | 首帧 PSNR (dB) | 光流均速 / P95 (px) | 帧间抖动均值 / 最大 (px) | 光流散度均值 | 编码 (s) | 采样 (s) | 解码 (s) | 峰值显存 / 常驻缓存 |
| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| `caseA_soldier_1951` | MAGI-2 (NVFP4) | **cold** | `31.17` | `0.571 / 1.040` | `0.177 / 0.599` | `+0.00253` | `27.8` | `928.4` | `3.8` | `18.21 GiB` / `237.2 GiB RAM + 15.2 GiB VRAM` |
| `caseA_soldier_1952` | MAGI-2 (NVFP4) | **warm** | `31.20` | `0.604 / 0.966` | `0.148 / 0.857` | `+0.00336` | `27.8` | `796.8` | `3.7` | `18.21 GiB` / `237.2 GiB RAM + 15.2 GiB VRAM` |
| `caseB_street_1951` | MAGI-2 (NVFP4) | **warm** | `34.96` | `0.972 / 2.161` | `0.192 / 0.978` | `+0.00512` | `20.3` | `831.5` | `3.9` | `18.20 GiB` / `237.2 GiB RAM + 15.2 GiB VRAM` |
| `caseB_street_1952` | MAGI-2 (NVFP4) | **warm** | `34.87` | `1.003 / 2.066` | `0.176 / 0.741` | `+0.00489` | `20.3` | `796.2` | `4.1` | `18.20 GiB` / `237.2 GiB RAM + 15.2 GiB VRAM` |
| caseA_soldier_1951 | FastH3 | 首请求 | 22.64 | 0.635 / 1.377 | 0.112 / 2.206 | +0.00191 | — | 21.153 | 3.159 | 61.185 GiB |
| caseA_soldier_1952 | FastH3 | warm | 22.62 | 0.739 / 2.017 | 0.113 / 0.785 | +0.00146 | — | 18.858 | 2.224 | 61.426 GiB |
| caseB_street_1951 | FastH3 | warm | 27.09 | 0.246 / 0.943 | 0.027 / 0.381 | +0.00093 | — | 18.846 | 2.224 | 61.422 GiB |
| caseB_street_1952 | FastH3 | warm | 27.05 | 0.260 / 0.731 | 0.024 / 0.210 | +0.00107 | — | 18.848 | 2.223 | 61.422 GiB |

FastH3 服务就绪后四次请求总耗时依次为 29.467、23.848、23.736、23.656 秒。表中列出扩散和 VAE 耗时，未单独记录编码。显存仅统计 rank 0 的 PyTorch 峰值。两套硬件、卡数与计时范围不同，不能直接计算加速比。

**MAGI-2 主观审片与音频核查补充（Case B）**：
- 两个 seed 首帧还原极高（`34.87–34.96 dB`），持续前推过程中两侧店铺与日文霓虹招牌 3D 透视稳定无融化；迎面车辆按指令从远景平稳驶过镜头前景（`1951` 两车先后从右侧通过、`1952` 分别从右侧与左侧通过），立体声雨声与轮胎压水声随车距真实起伏，无对白、无配乐、无字幕。
- 耗时方面：单卡 RTX 5090（`32 GiB`）冷启动第 1 步加载缓存 `143.0s`（总采样 `15m 28s`），预热后单步稳定在 `43.8–49.8s`（总采样 `13m 16s – 13m 52s`），`TurboVAED + EAR_VAE` 音视频联合解码仅 `3.7–4.1s`。

### 2.3 对齐时间与画幅后的比较

FastH3 左右各裁去 8 像素。按 i/12.5 秒（i 从 0 到 64）取最近帧，不插帧。对白按同一种子两个模型同时检出人脸的帧评分，身份损失越低越好。音频仍按原片分析。

| 场景与种子 | 模型 | 共同检出 | 角色损失 | 首帧身份损失 | 平均光流 (px) | 光流幅值平均变化 (px) | 平均散度 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A 1951 | FastH3 | 65/65 | 0.49335 | 0.30298 | 1.181 | 0.327 | 0.00408 |
| A 1951 | MAGI-2 | 65/65 | 0.39650 | 0.12740 | 0.571 | 0.177 | 0.00253 |
| A 1952 | FastH3 | 39/65 | 0.42145 | 0.16050 | 1.333 | 0.386 | 0.00274 |
| A 1952 | MAGI-2 | 39/65 | 0.39665 | 0.10883 | 0.604 | 0.148 | 0.00336 |
| B 1951 | FastH3 | — | — | — | 0.414 | 0.084 | 0.00139 |
| B 1951 | MAGI-2 | — | — | — | 0.972 | 0.192 | 0.00512 |
| B 1952 | FastH3 | — | — | — | 0.479 | 0.071 | 0.00227 |
| B 1952 | MAGI-2 | — | — | — | 1.003 | 0.176 | 0.00489 |

这两次对白中 MAGI-2 的角色和首帧身份损失均较低。FastH3 转头幅度更大，1952 的侧脸有漏检，交集评分未覆盖这些帧。街景中 MAGI-2 前推更明显。光流同时受车辆和镜头运动影响，幅值变化不能单独衡量相机抖动。每个场景只有两个种子，暂不调整默认路由。

将同名原片放入两个目录，备好上表参考图及本地评分模型后，在仓库根目录运行

```bash
python -m examples.compare_i2v data/magi2_test/frozen_bench data/magi2_test/frozen_bench/h3 > common.json
```

---

## 3. 本地 Sand Ark 兼容服务与 Realizer 接入方式

### 3.1 启动本地 MAGI-2 Ark 服务

```bash
python engine/magi2_server.py \
  --host 127.0.0.1 --port 8015 \
  --wrapper-dir /path/to/ComfyUI-MAGI2Wrapper \
  --models-dir /path/to/magi2/models \
  --model-name MAGI-2-NVFP4 \
  --text-encoder Qwen3.5-27B-Q4_K_M.gguf \
  --default-resolution 480p \
  --default-fps 12.5 \
  --default-steps 16 \
  --ram-cache-gb 260 \
  --device cuda:0
```

### 3.2 Realizer 侧配置（零改动业务链路）

```bash
export REALIZER_H3_PROVIDER=sand
export REALIZER_SAND_MODEL=magi-2-local
export REALIZER_SAND_BASE_URL=http://127.0.0.1:8015/api/v3
export REALIZER_H3_POLL_TIMEOUT=1800
```

- 与本地 `FastH3`（`omni`）配合分镜路由时，设置 `REALIZER_FILM_BACKENDS=omni,sand` 并启用 `--route`：`long_take` 与 `establishing` 自动路由至本地 `MAGI-2`（`sand`），快节奏动作与分层扩散控制保留在 `FastH3`（`omni`）。
- 云端 `sand_model="magi-2"` 的 `1080p` 限幅、`SAND_API_KEY` 必填校验与计费估算保持完全不变。

## 4. 《茶未凉》车窗对白重制实验

这组实验使用 FastH3 输出帧作为 MAGI-2 的新输入，和第 2 节的单首帧基准分开记录。安装 `.[performance]`，在 `REALIZER_MODEL_DIR`（默认 `data/models`）准备 MediaPipe 的 `face.task` 和 SFace 2021dec 的 `sface.onnx`。在项目根目录运行以下命令，输出文件须不存在。

```bash
python -m realizer.film_keyframe \
  --actor data/h3lab/actor.jpg \
  --reference data/h3lab/memory/first.png \
  --out window.png \
  data/magi2_test/frozen_bench/h3/caseA_soldier_{1951,1952}.mp4
```

仅在同一场景、相同帧率和分辨率的候选镜头间比较。工具排除首尾各 6 帧、眨眼、张嘴和未检出清晰单人脸的帧，按角色照相似度、原始首帧相似度、清晰度和脸部区域五帧灰度变化的相对排名打分，权重为 0.40、0.30、0.15、−0.15。灰度变化也会受光照影响。输出 PNG 保留整个构图，标准输出给出候选数和从零开始的帧索引。工具不自动发起模型请求。

在两段 864×480、24 fps 的试拍中，102 帧通过筛选，选中种子 1952 的第 7 帧（索引 6）。CPU 复跑导出的 PNG 与最初 GPU 筛选的输入逐字节一致。用该帧和第 1 节的英文提示词运行 MAGI-2 NVFP4，生成种子 1951、12 步、848×480、12.5 fps。新旧两次 MAGI-2 输出均在 65 帧检出人脸，对角色照的身份损失由 0.39650 降至 0.35337。输入和采样步数同时改变，单次结果不能归因于任一项。

成片采用运动补偿补帧到 24 fps、Real-ESRGAN 细节恢复（强度 0.48），并按这条对白的 SyncNet 结果把音轨提前 40 毫秒。网页版取 54.75 至 59.00 秒复测，估计偏移 0 毫秒，±120 毫秒对照通过。其他镜头需独立校时，并人工检查台词和嘴部动作。

## RTX 6000D 单卡与四卡分层实验

`engine/benchmark_magi2.py` 复用上文 Case A 的首帧和英文提示词，固定 seed 1951、848×480、5 秒请求、12.5 fps、16 步调度。默认只运行前 3 次去噪预测。每次计时从调用 Transformer 前开始，直至参与计算的 CUDA 设备同步完成。第 1 次包含逐层载入，第 2、3 次复用同一请求的权重缓存。计时不含文本与首帧编码、适配器初始化、Euler 更新、解码和视频封装。

将上述 Case A 的提示词原文单独保存为 prompt.txt。下列命令假定当前目录包含 ComfyUI-MAGI2Wrapper、weights、first.png、prompt.txt，且已将两个实验脚本放在同一目录下。

```bash
args=(--wrapper ComfyUI-MAGI2Wrapper --weights weights --image first.png --prompt-file prompt.txt)
CUDA_VISIBLE_DEVICES=0 python3 benchmark_magi2.py "${args[@]}"
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 benchmark_magi2.py "${args[@]}" --four
```

四卡实验依赖该 wrapper 的内部接口 `StreamingTransformer._run_layers`、`HostCache` 和 `run_layer`。按层号 0–10、11–19、20–28、29–39 连续分配，确保每张卡有 9 层 MoE。层间顺序执行，跨卡传递隐藏状态，最后回到第 0 卡做输出投影。每卡为压缩矩阵设置 70 GiB 缓存上限，实际可用容量受后端显存余量检查影响。小参数仍由原后端按层读取。当前实验未改变服务默认路径。

`prediction_sha256` 覆盖最后一次 Transformer 输出的原始字节。相同摘要仅验证该次预测的逐位一致性，无法替代整片质量评测。不同摘要需进一步比较数值误差及单卡重复运行的变化。

### 单次试验结果

使用 RTX 6000D、PyTorch 2.14.0+cu130，27,332 tokens，每批 64 个专家，token_chunk=2048。两组分开启动，未主动清空操作系统文件缓存。四卡组运行时，主机另外四张卡上有独立服务。

| 方案 | 首次前向 (s) | 第 2 次 (s) | 第 3 次 (s) | 后两次均值 (s) | 每卡峰值显存 (GiB) |
|---|---:|---:|---:|---:|---|
| 单卡 + 主存缓存 | 63.065 | 27.387 | 25.608 | 26.498 | 71.46 |
| 四卡分层 | 66.655 | 21.369 | 21.210 | 21.290 | 66.70 / 65.29 / 65.27 / 66.60 |

四卡的压缩权重缓存为 63.769 / 62.464 / 62.464 / 63.769 GiB，合计约 252.47 GiB。后两次前向平均耗时下降 19.7%，前三次合计从 116.060 秒降至 109.234 秒，降幅 5.9%。首步耗时增加 3.590 秒。样本量只有一个镜头、一个种子，无法据此推断完整 16 步的端到端收益。分层运行仍需占用四张卡，追求多请求吞吐时应另测多路单卡并发。

两组第三次预测的 SHA-256 不同。用以下命令共享一次文本和首帧编码，依次比较单卡重复前向、四卡独立演进至同一步、四卡重放单卡该步输入的差异。比较覆盖视频和音频有效行，不含文字和补齐行。重复前向仅用于数值核验，不计入上表。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 benchmark_magi2.py "${args[@]}" --compare
```

| 第 3 次前向与单卡基准的比较 | 视频 MAE | 视频余弦相似度 | 音频 MAE | 音频余弦相似度 |
|---|---:|---:|---:|---:|
| 单卡重放相同输入 | 0.02029 | 0.999816 | 0.01448 | 0.999854 |
| 四卡重放相同输入 | 0.02085 | 0.999802 | 0.01486 | 0.999854 |
| 四卡独立运行前三步 | 0.10158 | 0.988986 | 0.02751 | 0.999342 |

同一输入下的跨卡误差接近单卡重复前向误差。独立运行时两条轨迹已经分化，尚未测量多次单卡独立轨迹的分布。以上是模型预测值的误差，不代表像素或波形误差。

### 完整四卡渲染

将 `engine/magi2_server.py` 与两个实验脚本放在同一目录，安装服务端依赖并确保 ffmpeg 可执行。以下命令运行全部 16 步并保存新文件。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 benchmark_magi2.py "${args[@]}" --four --output caseA_1951.mp4
```

单次完整实测采样用时 387.104 秒。从文本编码开始到 MP4 写完共 409.037 秒，不含进程启动和导入。第 1 次前向 69.376 秒，后 15 次平均 21.177 秒。采样期各卡 PyTorch 峰值分别为 66.75、65.31、65.30、66.64 GiB。输出为 848×480 H.264，65 帧，12.5 fps，AAC 44.1 kHz 双声道。音视频均为 5.20 秒，FFmpeg 全量解码通过。未做同卡单卡完整 16 步对照或盲评。

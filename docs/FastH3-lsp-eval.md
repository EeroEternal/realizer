# FastH3 局部修复的离线基线评测（#35 P0）

工具只读本地文件，按帧比较原片与候选。先对同一条 FastH3 轨迹分别做无修改回放（replay）和 VAE 解码、编码再解码（vae），测量两种误差后再登记容差。整镜重拍（retake）和局部修复（local）沿用相同标注和容差。每个种子使用各自的原片和跟踪标注。

## 输入和复现

使用项目的 cast 和 dev 可选依赖。准备同尺寸、同帧数、同恒定帧率、起始帧对齐的两段视频。建议统一无损编码，避免把转码误差计入模型误差。工具检查帧率，以实际解码的视频帧数与标注逐帧核对，避免较长的音轨影响 MKV 帧数估算。工具不按时间戳重新对齐，不评测音轨。

用 numpy.save 保存全片逐帧 uint8 数组，形状为 (帧数, 高, 宽)。每个像素只取一个值，0 为背景，1 为当前可见目标，2 为显式保护区，3 为遮挡区。标注时将被遮挡的目标改标为 3，避免把遮挡物计入修复目标。时间窗从第 0 帧计数，包含 start，排除 stop。

以下为示例文件名和帧范围，需替换为实际素材和标注。

```bash
python -m realizer.film_lsp_eval window-1947.mkv window-1947-replay.mkv window-1947.npy \
  --mode replay --seed 1947 --start 24 --stop 72 --radius 2 > window-1947-replay.json
python -m pytest -q tests/test_lsp_eval.py
```

报告记录输入文件 SHA-256、OpenCV 版本、尺寸、帧率、窗口和边界半径。模式及种子由调用方声明。实验时另存模型版本、生成输入、提示词、调度器、精度及采样配置，按种子 1947、1948、1949 分别归档。单元测试仅用合成 FFV1 片段验证计算。

## 读数

- 时间窗内按帧将目标向外扩展 radius 像素（方形邻域），只把扩展覆盖的背景计为 boundary。其余背景、目标、保护区和遮挡区单独统计。窗外所有像素归入 outside_window。
- pixels 是跨帧累计像素数。mae 是 8 位解码画面三个颜色通道的平均绝对差，max_abs 是最大单通道绝对差。没有样本时两项均为 null。
- boundary_flicker 测量相邻帧边界交集上带符号残差（候选减原片）的帧间变化，范围为 0 到 510。只比较相同坐标，不补偿运动。快速移动导致边界无重叠时不能据此判断闪烁。
- 目标区变化量无法证明瑕疵改善。结合原速盲评、身份及对白检查决定是否采用候选。工具不自动选片或覆盖原片。

## 离线局部去噪分支

`engine/h3_local_repair.py` 仅供显式调用，不修改服务默认采样。使用同一 FastH3 镜头的单卡、单样本、步前检查点，保存完整 timesteps、当前 step_index、生成器及可选音频。将 engine 加入 PYTHONPATH，调用示例如下。

```python
from h3_local_repair import replay_local

(original, audio), (local, local_audio) = replay_local(
    manager, "window", device=video.device,
    video_shape=(frames, height, width),
    labels=torch.from_numpy(np.load("window-1947.npy", allow_pickle=False)),
    start=24, stop=72, reference=make_original_step, edit=make_edit_step,
)
```

两个工厂分别接收独立的 DenoiseBranch，按检查点恢复各自的调度器、控制和随机数状态，返回一步函数 `step(index, timestep, video, audio) -> (video, audio)`。每次必须使用传入的当前样本，沿同一噪声调度前进一步。只在编辑分支改变去噪条件。工厂由采样调用方提供，算子无法验证其内部调度器历史或模型版本。参考分支在 CPU 保存每一步输出，内存占用随剩余步数线性增长。编辑分支在每步后恢复参考分支的非目标 token 和全部音频 latent。最终两组结果均在 CPU 上。成片仍需复用原音轨并核对时长。

video_shape 来自生成配置，须与标注完全一致，使用实际 17*n+5 帧及 32 的整数倍宽高。沿用几何轨迹的等距时间端点，将每帧归入最近的一个时间格，共 5*n+2 格。每格内每个 32×32 块只要出现目标即可编辑，但任何窗外帧、保护或遮挡像素都否决整个对应块。窄窗可能没有可编辑块。该近似映射不能保证 VAE 解码后逐像素隔离，仍须测量边界和背景漂移。

```bash
python -m pytest -q tests/test_h3_local_repair.py tests/test_fast_dit_controls.py tests/test_lsp_eval.py
```

合成测试从中途检查点开始，用 1947、1948、1949 验证两步原地更新与逐步保护。真实车窗样片仍待验证。

### 回放前检查掩膜在潜变量网格上的覆盖率

按下文的多种子基线格式准备 plan.json，每个种子目录只需 reference.mkv 和 labels.npy。安装 torch、safetensors 及项目的 cast 依赖，在仓库根目录运行。此步骤只用 CPU，按帧核对原片尺寸、帧数和帧率，无需权重或候选。

```bash
OMP_NUM_THREADS=1 PYTHONPATH=engine python -m h3_mask_preflight window/plan.json > window/coverage.json
OMP_NUM_THREADS=1 python -m pytest -q tests/test_h3_mask_preflight.py tests/test_h3_local_repair.py
```

报告保留计划、尺寸和各个种子的原片与标注 SHA-256。与基线报告中的对应文件摘要核对后再引用结果。预检和回放共用网格投影。grid_shape 按时间、行、列排列，editable_tokens 统计可编辑格数。

- target_coverage 是窗口内落在可编辑格中的可见目标像素数除以全部可见目标像素数，按帧累加。status 为 empty 时无目标、比值为 null，blocked 表示全部被挡，partial 表示部分可编辑，full 表示全部可编辑。四种情况均输出报告。前两种情况下局部分支无法改变视频 latent，先复核标注与窗口。
- blocked_target_pixels 逐项统计被挡的目标像素。同格多种限制只计一次，依次优先计入窗外帧、遮挡、保护区。frames 列出窗口内各帧的时间格编号、目标和可编辑目标像素数，可据此定位快速移动或窗口边缘的覆盖缺口。
- editable_background_pixels 统计可编辑格覆盖的非目标像素，包含评测边界。即使某帧目标已移走，同一时间格内的其他帧也可能使这里可编辑。该数值衡量可能受影响的范围，实际画面漂移仍须解码后测量。预检不修改标注或放宽保护条件。

### 用 MiniMaxH3Scheduler 回放音视频检查点

使用 Diffusers 0.43.0 时，可在同一模型的预测前捕获两个独立调度器。以下片段放在单样本去噪循环内，i 是下一步的零基索引。传入去掉条件行的生成 latent。不要在 scheduler.step 内捕获，此时模型已完成本步预测。

```python
from h3_scheduler_replay import H3SchedulerReplay

saved = H3SchedulerReplay(
    index=i, video=latents[num_condition_video_rows:],
    audio=audio_latents[num_condition_audio_rows:],
    scheduler=pipe.scheduler, audio_scheduler=pipe.audio_scheduler,
    control=proxy.control,
)
original, local = saved.replay(
    device=latents.device, video_shape=(frames, height, width),
    labels=labels, start=24, stop=72,
    reference=make_original_predictor, edit=make_edit_predictor,
)
```

两个工厂各接收独立的 DenoiseBranch，返回预测函数
`predict(i, video_t, audio_t, video, audio) -> (video_velocity, audio_velocity)`。
调用方负责按索引组装条件行、执行冻结模型并只返回生成行的速度，控制状态使用 branch.control。预测函数不得修改输入或推进调度器。适配器保留两个调度器各自已应用 shift 的时间表和当前位置，按视频、音频的顺序执行 step。默认使用全局随机流，与该版本 H3 去噪块一致。仅当原循环向两个 step 显式传入同一生成器时，才向构造函数传入该 generator。初始化噪声用的种子不能替代步前随机状态。

检查点仅在内存中保留，可顺序重复回放。不支持预览或几何引导包装器，不改动服务。以下测试使用真实 CPU 调度器和合成速度，对比三个种子中途恢复与不中断运行的最终 latent，覆盖确定性和随机采样。需要安装 torch、safetensors 和包含 MiniMaxH3Scheduler 的 diffusers。

```bash
python -m pytest -q -rs tests/test_h3_scheduler_replay.py tests/test_h3_local_repair.py tests/test_fast_dit_controls.py
```

### 直接用 FastH3 回放同布局提示词编辑

在 Diffusers 0.43.0 的单镜头离线去噪循环中，取得包含预测和调度器更新字段的 block_state。在第 i 步预测前同步调用以下函数。fast_tr 为原循环使用的单进程 FastH3Transformer，已设为 eval 模式。调用期间不要推进原循环。

```python
from h3_packed_replay import replay_packed_prompt

(reference, reference_audio), (local, local_audio) = replay_packed_prompt(
    fast_tr, block_state, index=i,
    scheduler=components.scheduler, audio_scheduler=components.audio_scheduler,
    edit_prompt_embeds=edited_embeds,
    labels=labels, video_shape=(frames, height, width), start=24, stop=72,
)
```

用原编码器事先准备 edited_embeds，保持文本行数、模板、视觉占位符位置和其他模态布局不变。函数检查嵌入形状、精度和设备，无法从嵌入验证占位符语义。无修改对照传 block_state.prompt_embeds。适配器检查生成视频的时空坐标顺序和剩余步骤的音视频噪声水平，每步拼回原始条件行，预测后仅更新生成行。返回两对 CPU 生成 latent，未包含条件行。局部结果逐步恢复掩膜外的参考视频和全部参考音频。交付时还需解码并复制原音轨，核对帧数和时长。

此入口默认关闭，仅适用于固定 attention_kwargs 的原生单卡循环，不经过分布式代理、动态控制、预览或几何引导。测试固定随机初始化的小型单层 FastH3 权重，用 1947、1948、1949 生成合成输入，比较中途分支与连续运行，另测转置标注、提示词长度变化及时间表错配。未验证真实权重的画面质量。

```bash
OMP_NUM_THREADS=1 python -m pytest -q -rs tests/test_h3_packed_replay.py tests/test_h3_scheduler_replay.py tests/test_h3_local_repair.py tests/test_fast_dit_controls.py
```

### 从同一检查点追加整镜重拍对照

对种子 1947、1948、1949 分别执行以下调用。每个种子保留未经干预的原循环输出作为 reference.mkv，另存检查点索引 i、编辑提示词及编码配置。将返回的第一路解码为 replay.mkv，用于测量无修改回放误差。

```python
replay, local, retake = replay_packed_prompt(
    fast_tr, block_state, index=i,
    scheduler=components.scheduler, audio_scheduler=components.audio_scheduler,
    edit_prompt_embeds=edited_embeds, include_retake=True,
    labels=labels, video_shape=(frames, height, width), start=24, stop=72,
)
```

三路各为一对 CPU 视频、音频 latent。后两路从同一步独立恢复随机状态和调度器，使用相同的编辑提示词，每步恢复参考音频。local 仅在可编辑格内保留修改，retake 允许修改全片所有生成视频行，包括窗外、保护区和遮挡区。这里的整镜重拍沿用检查点前的采样历史。若要从初始噪声开始比较，须在第 0 步预测前调用。

三个回放入口默认都只返回参考和局部两路。启用 include_retake 会多执行一次剩余去噪循环，复用已有参考轨迹。使用底层接口时，edit 工厂会调用两次，每次须独立初始化预测状态。合成测试以覆盖全片的全目标掩膜单独运行两路回放，核对其编辑结果与 retake 一致。

## 从解码帧导出保留原音轨的候选

先用同版本 FastH3 VAE 和原有后处理将局部和整镜分支分别解码为完整镜头的 RGB 帧。工具不接受 latent，也不负责 VAE 解码。按种子保存无批次维的 uint8 数组，形状为 (帧数, 高, 宽, 3)。若 rgb 是后处理得到的 [0, 1] 浮点数组，沿用 engine/server.py 的量化方式。

```python
np.save("window/1947/local-rgb.npy", np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
np.save("window/1947/retake-rgb.npy", np.clip(retake_rgb * 255.0, 0, 255).astype(np.uint8))
```

安装带 FFV1 的 ffmpeg 和 ffprobe。在每个种子目录使用同一次生成的 reference.mkv，以下示例只处理 1947。保留输出 JSON 以便与后续 compare 的候选摘要核对。

```bash
python -m realizer.film_lsp_candidate window/1947/reference.mkv \
  window/1947/local-rgb.npy window/1947/local.mkv > window/1947/local-export.json
python -m realizer.film_lsp_candidate window/1947/reference.mkv \
  window/1947/retake-rgb.npy window/1947/retake.mkv > window/1947/retake-export.json
python -m pytest -q tests/test_lsp_candidate.py tests/test_lsp_baseline.py
```

原片须为从零开始的恒定帧率视频。程序用 FFV1 无损编码整段画面，直接复制所有原音轨，包括延迟起播的轨道和超过画面末尾的部分。无声原片生成无声候选。导出前核对尺寸、帧数、帧率、逐帧时间戳、解码像素和音轨参数，并逐包比对音频摘要、PTS 和包含采样裁切信息的附加数据。MKV 重封装时，ffprobe 推算的包时长可能有毫秒级舍入差异，因此不比较该字段。若重新封装改变时间戳则拒绝导出。通过检查后在目标目录用硬链接创建新 MKV，不覆盖已有文件。报告包含输入和成片的 SHA-256。音轨一致仍需配合口型和表演复核。

## 离线缺陷定位复核

每份 JSON 仅评一个镜头中的一种具体缺陷。由独立评审填写，另由人工逐帧标记该缺陷的可见像素为 1。若修复掩膜覆盖整张脸而评审目标是斑点，需另画斑点标注。工具不调用模型、不外发音视频，也不启动修复。原有对白盲评的外发授权流程不变。

以下示例中的哈希需换成原速视频文件的 SHA-256（小写），reviewer 填评审编号或模型版本。使用原视频帧号和解码后像素坐标，左上角为原点。帧区间和矩形均含起点、不含终点。每段内框固定，移动时拆段，可细至单帧。按时间排序且不得重叠，未报告的帧留空。未发现缺陷时填空数组并解释证据。

```json
{
  "video_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "reviewer": "human-01",
  "defect": "车窗士兵脸颊斑点",
  "evidence": "第 24 至 25 帧有黑点，遮挡后第 28 帧再现，无法排除反光。",
  "confidence": 0.65,
  "uncertain": true,
  "spans": [
    {"start": 24, "stop": 26, "left": 340, "top": 212, "right": 350, "bottom": 222},
    {"start": 28, "stop": 29, "left": 352, "top": 215, "right": 362, "bottom": 225}
  ]
}
```

```bash
python -m realizer.film_lsp_review window-1947.mkv spots-1947.npy review-1947.json \
  --start 24 --stop 72 --min-confidence 0.8 > localization-1947.json
python -m pytest -q tests/test_lsp_review.py tests/test_lsp_eval.py
```

工具核对视频哈希、解码尺寸和帧数，报告保留原评审、标注及评审文件哈希。人工窗口外视为无缺陷，整片预测均参与计分。负样本使用全零标注。

- temporal_iou 为人工可见帧集合与预测帧集合的交并比。region_iou 仅在双方均报告的帧上累计像素交集和并集后相除。分母为零时返回 null。
- hit_frames 仅要求该帧至少一个像素重叠。无重叠的预测帧计入 false_positive_frames，无重叠的人工可见帧计入 missed_frames。位置完全错误可同时计入两者。部分重叠的偏差另见 false_positive_pixels 和 missed_pixels。
- uncertain 为 true 或置信度低于阈值时标记 manual_review，仍保留全部误差。默认 0.8 仅为可配置的分流示例，尚未用真实样片校准。未标记也不代表修复通过验收。

## 固定单镜多种子基线并登记容差

每个镜头单独建目录。先准备 `plan.json` 和生成输入。以下配置仅演示格式，实际使用时填入不可变的 FastH3 模型版本、完整提示词和采样参数。多文件输入可打包成一个文件，连同其他控制配置一起存档。工具记录声明并核对文件内容，无法从视频推断真实生成参数。

```json
{
  "shot": "茶未凉-车窗",
  "model_revision": "FastH3-替换为权重摘要",
  "generation_input": "inputs.tar",
  "prompt": "替换为完整提示词",
  "scheduler": "替换为调度器版本及参数",
  "precision": "bf16",
  "steps": 24,
  "fps": 24,
  "seeds": [1947, 1948, 1949],
  "start": 24,
  "stop": 72,
  "radius": 2
}
```

在计划文件旁按种子建子目录（至少三个不同的非负整数）。每个目录放 `reference.mkv`、`replay.mkv`、`vae.mkv` 和 `labels.npy`，遵循上面的帧对齐和标注约定。所有种子共用窗口、尺寸、帧数和帧率，窗口内必须有可见目标。先运行下列命令，逐种子查看无修改回放和 VAE 往返的误差。

```bash
python -m realizer.film_lsp_baseline measure window/plan.json > window/baseline.json
sha256sum window/baseline.json
```

根据实测结果和审片要求填写 `window/limits.json`。把上一步摘要写入 baseline_sha256。以下零值只演示严格无误差的检查，不能当作真实镜头的推荐容差。

```json
{
  "baseline_sha256": "替换为64位小写十六进制摘要",
  "background": {"mae": 0, "max_abs": 0},
  "boundary": {"mae": 0, "max_abs": 0},
  "protected": {"mae": 0, "max_abs": 0},
  "occluded": {"mae": 0, "max_abs": 0},
  "outside_window": {"mae": 0, "max_abs": 0},
  "boundary_flicker": {"mae": 0, "max_abs": 0}
}
```

在查看候选前运行 `sha256sum window/limits.json`，将摘要独立登记在实验记录中。之后在各个种子目录补齐 `retake.mkv` 和 `local.mkv`。比较时将先前登记的摘要赋给 shell 变量 REGISTERED_SHA256。工具能检测文件变化，登记时间由实验记录证明。

```bash
python -m realizer.film_lsp_baseline compare window/plan.json window/baseline.json \
  window/limits.json --registration-sha256 "$REGISTERED_SHA256" > window/comparison.json
python -m pytest -q tests/test_lsp_baseline.py tests/test_lsp_eval.py tests/test_lsp_review.py
```

比较前核对登记文件、基线报告、配置、OpenCV 版本、输入和基线素材。输出保留每个种子的四组读数及候选摘要。drift.status 为 exceeded 时逐项列出超限指标，等于上限算合格。无样本项列入 unmeasured，无超限但缺项时为 incomplete，需人工判断适用性。只有所有受检项均有样本且均未超限才返回 within_limits。目标区只记录变化量。状态仅用于检查画面漂移，不能代替缺陷、身份和有声对白评审。超限仍正常输出报告，不自动替换原片。

## 比较时核验候选的原音轨与画面时间戳

四格片只播放原片音轨，盲评片无声。即使两类审片都正常，单独交付的候选仍可能丢音或错位。安装 ffprobe 后，在 compare 上显式启用 --verify-media，可单用或配合 --review-dir 或 --blind-dir。

```bash
python -m realizer.film_lsp_baseline compare window/plan.json window/baseline.json \
  window/limits.json --registration-sha256 "$REGISTERED_SHA256" \
  --verify-media > window/verified-comparison.json
python -m pytest -q tests/test_lsp_baseline.py -k verify_media
```

对每个种子的 local 和 retake，按单片导出规则与同种子 reference 核对尺寸、帧数、恒定帧率、逐帧时间戳、音轨数量及各轨的参数、包摘要、时间戳和附加数据。无声原片要求候选也无声。任一项不符会报错退出，不创建审片目录，请保留失败素材和错误记录。replay 和 vae 仍只参与画面评测。

通过后，比较报告的 media_verification 按种子记录核验分支、帧数、帧率和音轨数。多人汇总在对应种子下保留该记录。默认关闭，旧报告或未开启时无该字段。核验通过仍须检查漂移、口型与台词。测试用 1947、1948、1949 三组合成片段，包含双音轨、延迟起播和长于画面的音轨。

## 导出原速四格审片与掩膜叠图

本地安装带 FFV1 的 ffmpeg 和 ffprobe，沿用登记时保存的 REGISTERED_SHA256。给 compare 添加可选参数，指定一个尚不存在的目录。省略参数时仍只输出评测 JSON。

```bash
python -m realizer.film_lsp_baseline compare window/plan.json window/baseline.json \
  window/limits.json --registration-sha256 "$REGISTERED_SHA256" --review-dir window/screening
python -m pytest -q tests/test_lsp_baseline.py -k screening
```

每个种子生成一份同名 MKV，按原分辨率并排放置各画面，标题栏在画面外。左上 A 为原片，右上 B 为整镜重拍，左下 C 为局部修复，右下 D 为原片加半透明标注。仅在编辑窗口内叠色，红色为可见目标，黄色为评测边界，绿色为保护区，蓝色为遮挡区。叠图使用像素标注及计划中的 radius，实际可编辑的潜变量格可能更少。固定顺序适合查错，盲评需另行随机化。

三路输入各需一个从零开始的恒定帧率视频流。导出时用 ffprobe 核对逐帧时间戳（允许一个时间基单位的舍入误差）、帧率和帧数。输出使用 FFV1，直接复制原片的全部音轨，保留超过画面末尾的音频，原片无声时输出也无声。候选音轨不参与合成，需单独复核对白。无损四格视频可能较大，请预留磁盘空间。

全部种子成功后，目录内的 comparison.json 与标准输出一致，保留完整比较结果及超限和缺测项。screening 按种子记录文件名、SHA-256 和音轨数量。工具拒绝覆盖已有目录，不筛掉失败候选，不上传素材。测试使用三组人工构造的短片，仅验证导出流程，真实车窗镜头的修复效果仍待验证。

## 随机双画面盲评与计票

需要独立判断画面修复效果时，给同一次登记的 compare 传入 --blind-dir，指定一个新目录。该选项与 --review-dir 互斥。二者都省略时不生成审片素材。

```bash
python -m realizer.film_lsp_baseline compare window/plan.json window/baseline.json \
  window/limits.json --registration-sha256 "$REGISTERED_SHA256" \
  --blind-dir window/blind > window/private-comparison.json
```

每个种子生成原片、整镜重拍、局部修复的全部三种配对，包含漂移超限和缺测样本。三个种子共九段。每次导出随机打乱播放顺序和每对的左右位置。两幅画面均为原分辨率、原帧率，左 A 右 B，无掩膜。为避免音轨或原文件标题透露来源，盲评片从解码像素重新编码为无声 FFV1。原文件保持不变。另行用有声素材复核对白和口型。

- 评审只看 window/blind/review/ 的内容。组织者保管上级目录中的 comparison.json 和命令标准输出，二者包含种子、来源顺序、输入及成片摘要和漂移结果。复核同一次评审时使用归档的原目录，重新导出会改变顺序。
- 事先约定同一评审目标，例如车窗士兵脸颊斑点是否改善，同时观察接缝、身份和背景。按编号原速观看。复制 review/ballot.json 为独立答卷，填写 reviewer 编号和每一项的 choice 与 reason。choice 只能填 A、B、tie（相当）或 unusable（无法判定），每项都写可见证据或不可用原因。保留文件名和摘要。按下例逐份计票。

```bash
python -m realizer.film_lsp_baseline tally window/blind window/human-01.json > window/results-01.json
python -m pytest -q tests/test_lsp_baseline.py -k blind
```

计票核对私有清单、审片文件和答卷中的 SHA-256，拒绝漏票、重复票或不完整配对。counts 中 local_vs_reference 和 local_vs_retake 从局部修复角度统计，retake_vs_reference 从整镜重拍角度统计。win、tie、loss、unusable 分别为胜、平、负、不可用次数。results 保留种子、左右顺序、原票和理由。结果仅代表单份人工画面评审，不自动选片，不外发素材。测试沿用三个种子的合成短片，不代表真实镜头改善。

## 按种子汇总多人盲评与漂移

同一轮盲评中，让至少两位评审各自独立填写同一份空白答卷。组织者收齐后在本地运行以下命令，传入原始答卷，保留私有清单和全部审片文件。

```bash
python -m realizer.film_lsp_baseline summarize window/blind \
  window/human-01.json window/human-02.json > window/panel.json
python -m pytest -q tests/test_lsp_baseline.py -k blind
```

每份答卷沿用 tally 的完整性检查。评审编号去掉首尾空白后必须互不重复。不同轮次的随机配对清单不能混用。报告包含解盲信息，只供组织者复核。

- counts 按配对累计所有票，每人每个种子各投一票。三个种子、两位评审时，每种配对共六票。判断改善能否跨种子复现时，逐一查看 seeds 下的 comparisons，避免把同一种子的多票当成多次生成。
- 每组保留原始选择、左右顺序、评审编号、理由和解盲结果。胜、平、负中出现两种以上结果时 disagreement 为 true。有分歧或任一票不可用时 vote_review_required 为 true，全部不可用也需复核。
- 每个种子的 drift 并列显示无修改回放、VAE 往返、局部修复和整镜重拍的超限与缺测项。票数一致也需独立核对这些项目及身份、对白表现。程序不以多数票选片，不覆盖原片。

## 逐种子比较三路缺陷与保护区漂移

完成盲评后，组织者可用 defects 检查同一种缺陷是否在多个种子中减少。第一个参数为 compare 生成的完整比较报告（盲评时使用私有的 blind/comparison.json），第二个参数为含原始种子目录的实验根目录。命令仅读取本地文件，结果包含解盲信息。

在每个种子目录中，对 reference、local、retake 三个原速视频分别准备以下文件，以 local 为例。

- `local.review.json` 沿用上文单片缺陷评审格式，填入 local.mkv 的摘要。所有评审的 defect 必须相同，未发现也要交空 spans 和证据。
- `local.defect.npy` 由人工独立逐帧标注整段视频，包括编辑窗外。使用与该视频一致的 uint8 [T,H,W] 二值数组，1 表示该缺陷的可见像素，无缺陷用全零数组。不要复用编辑用的 labels.npy，也不要将原片标注复制给候选。

```bash
python -m realizer.film_lsp_baseline defects window/blind/comparison.json window \
  --min-confidence 0.8 > window/defects.json
python -m pytest -q tests/test_lsp_baseline.py -k defects
```

工具按比较报告核对每路视频和评审的视频摘要，沿用比较时解码得到的尺寸和帧数，记录比较文件、评审及标注摘要。标注和视频的实际对应关系仍需人工确认。

- reviews 的定位指标按全片计算。人工标注为真的窗外缺陷也可命中。manual_review 列出低置信度或标记不确定的分支，保留其定位误差。
- human 分别累计编辑窗内外有缺陷的帧数及逐帧缺陷像素数。delta_from_reference 为候选减原片，负数表示减少。inside_pixel_change_counts 按窗内像素差的正负和零值统计种子数，含原片无缺陷的种子。
- 例如窗内减少 2 个像素、窗外新增 1 个像素时，该种子仍计入 reduced。请同时检查窗外变化、drift、身份和表演。遮挡或人脸变小也会减少标注面积，工具不会据此选片。

## 与无修改回放逐帧比较身份漂移

仅用于同一演员的单人镜头。完成盲评后，组织者可在本地运行 identity。需要 ffprobe、项目的 performance 和 cast 依赖，以及 REALIZER_MODEL_DIR（默认 data/models）中的 MediaPipe face.task 和 OpenCV SFace 2021dec sface.onnx。模型准备见 [FastH3 角色对照说明](FastH3-cinema.md)。

```bash
python -m realizer.film_lsp_baseline identity window/blind/comparison.json window > window/identity.json
python -m pytest -q tests/test_lsp_baseline.py -k identity
```

第一个参数也可用 compare 输出的完整 JSON。第二个参数为种子目录的上级目录。工具按比较报告核验 reference、replay、vae、local、retake 五路视频的摘要、尺寸、帧数和帧率，并要求各路画面时间戳与原片相同。报告保存比较文件和模型摘要、软件版本及候选的保护区读数，不写出人脸特征，不校验音轨。音轨核验仍需在 compare 时启用 --verify-media。

- 每个种子的 inside 对应从零计数的编辑窗 [start, stop)，outside 合并窗前和窗后。similarity 为各路与同帧原片的 SFace 余弦相似度统计。median 为中位数，p10 为第 10 百分位，worst_frame 为最低值首次出现的原片帧号。
- delta_from_replay 先在原片、无修改回放和对应候选均能测量的帧上，用候选相似度减去回放相似度，再统计差值。负数表示该帧候选比回放更偏离原片。两路候选独立配对，比较前核对 matched 帧数和各路 missing_frames。
- 无脸、多人、脸太小或偏转过大等情况会缺测。没有匹配帧时统计值为 null。若演员被遮挡或画面切换到另一张脸，请人工复核。相似度受视角、表情和清晰度影响，不能单独判定身份变化或决定采纳。

## 三路对白同步对照

仅用于单个可见说话人、单条原声音轨的连续镜头。按 [FastH3 对白诊断说明](FastH3-cinema.md) 准备 SyncNetModel、PyTorch、python_speech_features 和 MediaPipe，在 REALIZER_MODEL_DIR（默认 data/models）中放置 face.task 与 syncnet_v2.model。需要 ffmpeg 和 ffprobe。盲评后在本地运行，不上传素材或改动音轨。

```bash
PYTHONPATH="$PWD/data/syncnet_python:$PYTHONPATH" OMP_NUM_THREADS=4 \
  python -m realizer.film_lsp_baseline syncnet window/blind/comparison.json window > window/syncnet.json
python -m pytest -q tests/test_syncnet.py tests/test_lsp_baseline.py -k sync
```

也可传入 compare 输出的完整 JSON。工具逐种子重新核验 reference、local、retake 的摘要、视频时钟和音频包，要求音轨从零开始且连续（允许 1 毫秒舍入误差）。三路共用原片解码出的音频。报告附比较文件与模型摘要、依赖版本及保护区读数。

- 保持原片播放速度，按原帧率把编辑窗 [start, stop) 换算为秒。沿用 SyncNet 内部的 25 Hz 采样和 5 帧窗口。full 统计全片，inside 按窗口中心落入编辑窗的时间统计。visible_windows 和 shared_windows 是去掉搜索边缘之前的单路与三路共同可见窗口数。
- scores 中的 0、-120、120 分别对应原音轨、提前和推迟 120 毫秒。各路只用共同可见窗口，搜索范围为 ±480 毫秒。windows 是有效窗口数，少于 10 或不足 eligible 的 80% 时标记 insufficient。短于 1.6 秒、音轨过短或全静音的镜头仅记录状态。
- 只有原片和对应候选的位移对照都稳定时才给出 delta_from_reference_ms，即候选估计偏移减原片估计偏移。正值表示声音相对嘴部动作变晚。manual_review 列出对照不稳定或证据不足的分支。零差值也可能是两路同样不同步。仍需原速复听并对照剧本检查台词，工具不自动采纳候选。

## 原速复听与中文台词一致性

完成盲评后，每人独立以 1 倍速复听每个种子的 reference.mkv，先逐字听写整镜台词，再分别观看 reference、local、retake 三路有声原速片，记录口型是否自然。汇总人从剧本填写同一镜头的 expected，用 sha256sum window/blind/comparison.json 得到比较报告的摘要。以下为合成示例，保存为 window/listening.json。多人时在 reviews 中追加独立记录，每人须覆盖全部种子各一次。

```json
{
  "comparison_sha256": "替换为比较报告的64位小写十六进制摘要",
  "expected": "茶未凉。",
  "reviews": [{
    "reviewer": "甲",
    "playback_rate": 1,
    "runs": [
      {"seed": 1947, "heard": "茶未凉", "reference": "natural", "local": "natural", "retake": "natural"},
      {"seed": 1948, "heard": "茶未冷", "reference": "natural", "local": "mismatch", "retake": "natural", "note": "最后一个字嘴未动"},
      {"seed": 1949, "heard": null, "reference": "uncertain", "local": "uncertain", "retake": "uncertain"}
    ]
  }]
}
```

```bash
python -m realizer.film_lsp_baseline dialogue window/blind/comparison.json window window/listening.json > window/dialogue.json
python -m pytest -q tests/test_lsp_baseline.py -k dialogue
```

- 需要 ffprobe。重新检查三路文件摘要、视频时钟和原音频包，要求只有一条音轨。三路共用一次听写，避免把相同音频算成三次独立证据。播放速度由审片人声明。工具只处理本地记录，不上传素材。
- 对剧本和听写做 Unicode NFKC 规范化、大小写折叠，忽略空白和标点。cer 为字符插入、删除和替换的最少总次数除以剧本字符数，可超过 1。听清没有台词填空字符串，计为全部漏字。听不清填 null，不计错误率。示例三组依次为 0、1/3、未测。
- manual_review_seeds 汇集台词差异、无法判断、口型异常和审片分歧，具体原因见每个种子的 manual_review。结合 SyncNet 和原速片复查，保留原片。报告不自动采纳或发布候选。

## 审片后核算每次采纳修改的成本

可选的 costs 命令读取 compare 输出的完整 JSON 和人工台账。盲评时使用私有的 blind/comparison.json，等收齐答卷并完成原速人工复核后再登记选择。先用 sha256sum 计算该文件摘要，填入 ledger.json 的 comparison_sha256。每个计划种子恰好填一条记录。下例仅展示一个种子的格式，实际需补齐其余种子。

```json
{
  "comparison_sha256": "替换为比较文件的64位小写十六进制摘要",
  "runs": [{
    "seed": 1947,
    "shared": [{"gpu_seconds": 21, "peak_gpu_bytes": 8000000000, "checkpoint_bytes": 600000000}],
    "local": [
      {"gpu_seconds": 3, "peak_gpu_bytes": 9000000000, "checkpoint_bytes": 0, "failure": "显存不足"},
      {"gpu_seconds": 8, "peak_gpu_bytes": 7500000000, "checkpoint_bytes": 0}
    ],
    "retake": [{"gpu_seconds": 7, "peak_gpu_bytes": 7500000000, "checkpoint_bytes": 0}],
    "keep": "reference",
    "reason": "局部修复有接缝，整镜重拍改变了表情"
  }]
}
```

- 从运行日志填写各次尝试。shared 记录原片、基线和两分支共用的工作，local 和 retake 只记各自新增的工作。每组按时间列出失败尝试及原因，最后一项为本次比较所用的成功输出，省略 failure。画面不可用但已生成的结果通过 keep 和 reason 记录。此命令用于三路素材齐全的比较。
- gpu_seconds 为各卡占用秒数之和，peak_gpu_bytes 为单卡峰值，checkpoint_bytes 为本次新增写入的检查点字节数。复用时填 0，重写按实际写入累计。total 与 by_stage 分别汇总全批和各阶段的时间、显存最大值、累计写入量和重试次数。累计写入量不表示当前磁盘占用。
- 人工填写 keep 为 reference、local 或 retake，并说明理由。gpu_seconds_per_accepted_edit 用全批 GPU 秒数（含失败及保留原片的种子）除以采纳 local 或 retake 的种子数。全部保留原片时为 null。报告并列保留漂移结果，便于核对超限项。摘要绑定文件版本，无法验证人工读数或判断审片结论，命令不会替换素材。

```bash
python -m realizer.film_lsp_baseline costs window/blind/comparison.json window/ledger.json > window/costs.json
python -m pytest -q tests/test_lsp_baseline.py -k costs
```

## P1 · 茶杯对象记忆与参考图回退

这是可选的离线接口。仅向已批准的镜头登记观测，随 FilmMemory 保存，不自动加入 Ref2VA 或采样。下面用合成描述向量演示同镜遮挡后再现和切回院门。将 cup.png 换成对应帧的茶杯参考图。

```python
from pathlib import Path
from realizer.film_project import Shot
from realizer.memory import FilmMemory, ObjectFeature, ObjectObservation

memory = FilmMemory()
scenes = memory.scenes
scenes.record_approved_shot(1, Shot(scene="gate", prompt="院门前的茶杯"))
scenes.record_objects("gate", 1, [
    ObjectObservation(
        object_id="cup", shot_index=1, frame_index=2, view="front",
        visibility=0.9, bbox=(0.2, 0.3, 0.5, 0.7),
        reference_image=str(Path("cup.png").resolve()),
        feature=ObjectFeature(model_version="test-v1", values=(0.25, 0.75)),
    ),
    ObjectObservation(
        object_id="cup", shot_index=1, frame_index=4, view="front", visibility=0,
    ),
])
for shot, frame in [(1, 6), (3, 0)]:
    anchor = scenes.object_anchor(
        "gate", "cup", shot_index=shot, frame_index=frame,
        view="front", model_version="test-v1",
    )
    assert anchor.reason == "feature" and anchor.source.time == (1, 2)
```

- 镜头从 1 计，帧从 0 计。bbox 为以画面左上角为原点的归一化左、上、右、下坐标。visibility 在 0 到 1 之间，0 表示完全不可见，此时不填框、图或特征。只登记可信的可见观测。每次 record_objects 替换整镜标注，重复批准同一镜头时清除旧标注。
- 仅查找同场景、同对象、严格早于目标帧的最近可见记录。视角和模型版本标签须完全一致。调用方提供小型外观向量，版本标签应包含权重、预处理和特征层版本。接口不验证提取过程，不存放或传递生成 latent。
- 视角不符、缺少特征或版本不符时，返回的 source.feature 为空，reason 分别为 view_mismatch、no_feature 或 model_mismatch。回退图不存在或没有历史时返回 None。路径只检查文件是否存在，建议使用绝对路径并保留原文件。
- 运行 `python -m pytest -q tests/test_lsp_object_memory.py` 复现检索测试。合成输入不涉及采样种子。真实样片仍需分别评测遮挡后和切回后的数量、外观与位置。

### 分开评测同镜遮挡与切回场景

每个种子、每个候选各运行一次。输入为 FilmMemory 快照和逐帧标注，不修改记忆或采样配置。接着上面的 Python 示例生成一组测试文件。

```python
import json

scenes.record_approved_shot(2, Shot(scene="window", prompt="车窗"))
memory.save(Path("memory.json"))
cup = dict(bbox=[0.2, 0.3, 0.5, 0.7], view="front",
           feature=dict(model_version="test-v1", values=[1, 3]))
case = dict(scene_id="gate", object_id="cup", shot_index=1, frame_index=6,
            event="occlusion", expected_bbox=[0.2, 0.3, 0.5, 0.7], detections=[cup])
cases = [case, dict(case, event="return", shot_index=3, frame_index=0, detections=[])]
Path("cases.json").write_text(json.dumps(dict(
    model_version="synthetic-v1", seed=47, cases=cases,
)), encoding="utf8")
```

```bash
python -m realizer.film_lsp_objects memory.json cases.json > continuity.json
python -m pytest -q tests/test_lsp_object_memory.py
```

- 顶层 model_version 和 seed 记录生成模型版本与种子，合成示例仅演示字段。报告包含两份输入的 SHA-256。真实评测请同时归档相应的原速样片、参考图与特征提取配置。工具不从视频自动检测对象，也不核验标注与样片是否对应。
- 每帧预期同一对象恰好出现一次。提前标注目标帧的 expected_bbox，使用与记忆相同的归一化坐标。detections 列出该对象在候选中的所有可见实例。空列表计为漏检，多项计为重复，两者均保留帧号和数量，排除在位置与外观均值之外。
- occlusion 要求同镜最近一次可见观测与目标帧之间有完全遮挡记录。return 要求最近一次可见观测与目标镜头之间有其他场景的已批准镜头。两组独立报告。示例中遮挡组的框 IoU 与外观余弦相似度均约为 1，切回组漏检 1 帧。
- 单实例的位置按目标框 IoU 计分。仅在视角、特征版本、维度一致且向量非零时，才与最近可见记录比较余弦相似度。缺失得分用 null 表示，各均值附有效帧数 scored。请结合逐帧 reason 和可用参考图人工复核，不通过均值自动采纳。

## P1 · 按 Blender 可见轨迹搬运首帧建筑特征

这个实验取同一段 Blender 预演经 H3 VAE 编码后的首个时间格作为参考。沿用 film_camera_data 的相机投影和双端可见性检查，读取 trajectory_tracks 中的首帧坐标、目标坐标和首帧相机距离。使用静态布景，排除移动物体和电影贴图。搬运发生在视频引导中，不训练模型，也不读取其他模型的 latent。

在有 bpy 的环境渲染，再在装有 Diffusers 0.43.0 和匹配 H3 权重的 GPU 环境编码。使用新输出目录。

```bash
python -m realizer.film_camera_data transport124 --guide-seed 1 --clean-guide
python engine/h3_geometry_guide.py transport124/manifest.json transport124/guide.safetensors --with-transport --root /models/MiniMax-H3
```

将 FL2VA 服务的 H3_GEOMETRY_GUIDE 指向生成的文件。按 [几何引导说明](FastH3-cinema.md) 使用同一行预演的首尾帧、提示词、320 × 192、24 fps 和 5 秒时长。固定模型、调度器和精度，每个种子（1947、1948、1949）分别使用下列三组 extra_params，保留原速样片和请求记录。

| 组别 | extra_params |
| --- | --- |
| 无引导 | `{"duration":5}` |
| 原有几何引导 | `{"duration":5,"geometry_guide":{"strength":0.55,"release":0.58}}` |
| 首帧特征搬运 | `{"duration":5,"geometry_guide":{"strength":0.55,"release":0.58,"transport_mix":1}}` |

transport_mix 默认为 0，保持原有几何引导。正值要求文件含有搬运索引，且不能与非零 structure_mix、plate_strength 或检查点预览组合。每个 2 × 2 区块的四个位置分别映射，每个位置搬运全部 24 个通道。同一目标位置收到多个可见点时取首帧距离最近者，等距取最小源索引。此距离只用于消解离散化冲突。目标帧的遮挡判断由 Blender 完成。

开启后，仅在有直接对应的位置按 transport_mix（上限 1）将目标预演特征混向首帧特征，再使用目标位置自己的噪声和原有几何权重、释放曲线。新露出或采样稀疏导致的空格不注入任何引导。因此从 0 切换到正值也会改变覆盖范围。首个时间格仍使用原锚点。

```bash
python -m realizer.film_camera_eval --projection-manifest transport124/manifest.json --temporal unguided.mp4 geometry.mp4 transport.mp4
python -m pytest -q tests/test_h3_geometry_guide.py tests/test_camera_eval.py
```

逐种子记录重投影误差、跟踪覆盖率和原速人工复核的直线弯曲、遮挡边缘重影与纹理重复。跟踪不足的镜头保留为无法判定。CPU 联测使用 Blender 平墙横移、640 × 384 对应的 40 × 24 潜变量网格和 Diffusers 0.43.0 打包的合成特征。840 个可见位置向左移动 5 格，右侧 120 个新露出位置保留预测值。尚未验证真实 FastH3 样片的画质收益。

### 在三路共同跟踪到的表面上比较几何误差

单独评测时，各路可能丢失不同的点。用下面的离线计划 geometry.json 对齐同一种子的三个版本。路径相对计划文件，row 从 0 起，默认取最后一行。示例只列一组，将实际模型版本、输入、提示词、调度器、步数和精度填入计划，并在 runs 追加 1948、1949。种子和生成参数依赖实验记录，工具无法从视频反推，仍须留存三路请求。

```json
{
  "manifest": "transport124/manifest.json",
  "model_revision": "替换为权重版本",
  "generation_input": "替换为首尾帧与引导文件版本",
  "prompt": "A continuous shot along an empty street between low buildings.",
  "scheduler": "MiniMaxH3Scheduler",
  "precision": "bf16",
  "steps": 25,
  "runs": [{
    "seed": 1947,
    "unguided": {"video": "1947/unguided.mp4"},
    "geometry": {"video": "1947/geometry.mp4"},
    "transport": {"video": "1947/transport.mp4"}
  }]
}
```

```bash
python -m realizer.film_lsp_geometry geometry.json > geometry-report.json
python -m pytest -q tests/test_lsp_geometry.py tests/test_camera_eval.py tests/test_h3_geometry_guide.py
```

- 限用 film_camera_data 的 320 × 192 预演布局。ffprobe 按实际时间戳检查 24 fps 和完整帧数（124 帧或短样本 22 帧）。每条视频独立用上次实测平移初始化双向光流。samples 中 visible 为 Blender 双端可见点数，matched 为各路通过往返检查的点数，common 为三路交集大小。
- 每个时刻在交集上取重投影距离中位数，再等权平均为 mean_median_px。transport_minus_px 为搬运版减去对应对照的误差，负值表示误差降低。任一时刻共同点少于 12 个或不足可见点的 10%，该时刻与整镜汇总均缺测，保留其他逐时刻结果。共同点可能偏向易跟踪区域，遮挡处须另审。
- 原速看完整条视频后，可在对应 video 同级添加如下 review 并重新运行。sha256 取首次报告中对应 clips 条目的值。每个区间从第 0 帧计数，含 start 不含 stop。同类重叠区间在 affected_frames 中按帧去重。空数组表示确认未见，null 表示无法判断，未交 review 时整个 affected_frames 为 null。报告保留证据和失败记录，不自动选片。

```json
{
  "reviewer": "A",
  "playback_rate": 1,
  "sha256": "替换为视频的64位小写十六进制摘要",
  "bent_lines": [{"start": 24, "stop": 29, "evidence": "右侧窗框弯曲"}],
  "occlusion_ghosts": [],
  "repeated_texture": null
}
```

CPU 合成回归使用随机种子 11 的纹理，124 帧内分别向右移动 0、18、36 像素，参考轨迹右移 36 像素。搬运组相对两组对照的平均误差差值约为 −18.5、−9.25 像素。这里只验证计量，未运行模型或评判真实画质。

## P1 · 单镜回放中的人物跨帧注意力

沿用上文单卡 FastH3 检查点回放。在同一镜头选一个表演可信的时间格，把参考面部和嘴部在原始 labels 中标为保护区（2），保留遮挡标注（3）。其余时间格中待引导的位置要落在编辑区（1）。先用 project_labels 查看各帧所属的压缩时间格。人工检查同格内所有帧，避免把闭眼、遮挡或过渡口型作为参考。

另备 CPU uint8 张量 regions，形状与 project_labels 返回的 grid 相同，按时间、高、宽排列。每个 32 × 32 空间格只能选一类，0 忽略，1 面部身份区域，2 嘴部。逐格跟踪同一人物，参考格与目标格用相同编码。无法分开嘴和脸时跳过嘴部实验。参考格的非零位置投影后必须为保护区，即使在编辑窗外也检查遮挡。目标自动与编辑窗内可编辑格取交集，每个开启的区域都要有来源和目标。

```python
from h3_local_repair import project_labels
from h3_packed_replay import PersonGuide, replay_packed_prompt

grid, bins = project_labels(labels, start=24, stop=72)
assert regions.shape == grid.shape
guide = PersonGuide(regions, reference_bin=int(bins[8]), layer=0,
                    identity=0.25, mouth=0.0)
reference, guided = replay_packed_prompt(
    fast_tr, block_state, index=i,
    scheduler=components.scheduler, audio_scheduler=components.audio_scheduler,
    edit_prompt_embeds=block_state.prompt_embeds,
    labels=labels, video_shape=tuple(labels.shape), start=24, stop=72,
    person_guide=guide,
)
```

仅修改局部分支，不与 include_retake 合用。`layer` 可传单个层号或无重复的多层序列（例如 `layer=(10, 12, ..., 32)`），在指定层的每个剩余去噪步取当前噪声水平的同类参考视频 K/V，对目标 Q 单独做注意力，再按 [0, 1] 的强度混入原注意力输出。`replay_packed_prompt` 另支持可选 `prompt_scale`（默认 `1.0`，范围 `(0, 4.0]`），用于在不改变 token 布局的前提下放大局部提示词嵌入差分。省略 person_guide 或两项强度为零时走原路径。后续层和步骤仍可能在可编辑区域内传播变化，保护区和音频每步由原轨迹恢复。

CPU 复现使用 Diffusers 0.43.0、单层随机权重（1947）与三组合成输入（1947、1948、1949）。测试包含移动换位、遮挡、单步查询行选择、分支隔离和零强度回放。

```bash
OMP_NUM_THREADS=1 python -m pytest -q -rs tests/test_h3_packed_replay.py tests/test_h3_scheduler_replay.py tests/test_h3_local_repair.py tests/test_fast_dit_controls.py tests/test_h3_mask_preflight.py
```

真实权重实验仍待执行。固定原提示词、检查点、参考格与标注，分别保留关闭、仅身份、仅嘴部、两者开启的原速样片。记录强度和层号，逐种子检查身份漂移、眨眼、口型同步、表情自然度和冻结脸。示例强度仅用于实验。

### 四路人物引导对照与原速复核

仅用于同一演员的单人镜头。沿用上文身份评测的本地依赖与模型。准备 person/plan.json，在同级的每个种子目录（如 person/1947/）分别保存 off.mkv、identity.mkv、mouth.mkv、both.mkv。四路从同一检查点出发，关闭的通道强度取 0，开启的通道使用计划中的强度。先按候选导出流程保留原音轨。评测以 off 为基准核验画面时钟、尺寸、音轨数和音频包，拒绝重复使用同一文件。静音片可以测运动，口型同步留空。

以下为示例。用真实版本、输入标识、提示词、检查点和区域文件摘要替换占位值。每个种子在 runs 中各写一项。reference_frame 为生成时选定的可信参考格中的原始帧号。检查点、区域与生成参数由实验者登记，工具只在本地读取样片和评测模型，无法从成片反推生成参数。

```json
{
  "model_revision": "FastH3 revision", "generation_input": "window input revision",
  "prompt": "镜头中的士兵说话", "scheduler": "MiniMaxH3Scheduler",
  "precision": "bf16", "steps": 20, "layer": 0, "identity": 0.25, "mouth": 0.15,
  "frames": 124, "width": 960, "height": 544, "fps": 24, "start": 24, "stop": 72,
  "runs": [{
    "seed": 1947, "reference_frame": 8,
    "checkpoint_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "regions_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
  }]
}
```

```bash
python -m realizer.film_lsp_person person/plan.json > person/report.json
python -m pytest -q tests/test_lsp_person.py tests/test_lsp_geometry.py
```

- 逐种子在 [start, stop) 取四路共同检出且通过单脸质量检查的帧。identity_median 为相对 off 可信帧的 SFace 余弦相似度中位数，worst_frame 指向最低分帧。参考缺测时身份指标为 null。报告保留模型摘要与软件版本，不保存人脸向量。
- mean_absolute_step 逐项统计相邻有效帧的双眼闭合、下颌张开、抬眉和微笑系数的平均绝对变化。blink_spans 只记连续帧内从睁眼（≤0.3）到闭眼（≥0.6）再睁眼的事件，区间从达到闭眼阈值起，到恢复睁眼前止。无连续三帧时为 null。阈值是诊断用的经验值。任一路窗内缺测、可信参考缺失或窗太短均标为 inconclusive，保留可测部分供复查。
- 对照 off 检查运动明显减少或眨眼消失的位置。下颌运动不能判定唇音同步，短时间静止也可能符合表演要求。原速看完全片后，可在对应 run 内按分支名添加复核记录再运行。以下示例的 sha256 须换成审片文件的摘要。帧号从零起，重叠区间按类别去重。[] 表示已检查未发现，null 表示无法判断。工具不自动选片或外发素材。

```json
{
  "both": {
    "reviewer": "A", "playback_rate": 1,
    "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
    "unnatural_expression": [], "abnormal_blink": [], "lip_mismatch": null,
    "frozen_face": [{"start": 36, "stop": 51, "evidence": "转头时眉眼和嘴角持续僵住"}]
  }
}
```

## P2 · 在局部回放后用梯度减小编辑残差的空间突变

首个可微目标只用于离线实验。用同一次 FastH3 回放返回的前两路 CPU 样本，沿用该次的原始画幅、标签和时间窗。不要传入其他模型、其他种子或独立生成的参考。函数能核对布局、非编辑区和音轨，无法从张量辨认权重版本。默认流程不会调用此算子。

```python
from h3_latent_opt import optimize_local
from h3_packed_replay import replay_packed_prompt

reference, local = replay_packed_prompt(**run)  # include_retake=False
optimized, report = optimize_local(
    reference, local, labels=run["labels"], video_shape=run["video_shape"],
    start=run["start"], stop=run["stop"], steps=3, max_delta=0.01,
)
```

- 对每个视频 token 计算候选减原片的残差。只比较同一时间格内上下左右相邻且至少一端可编辑的残差，排除遮挡和窗外格，背景及保护区残差固定为零。没有可见编辑边界时拒绝运行。losses 记录所有入选边的通道均方差，boundary_before 和 boundary_after 只看跨界边。
- 每步对残差差值平方和的一半求梯度，步长 1/8。仅编辑行建立 FP32 计算图，模型不参与反传。每个分量相对 local 的累计改动限制为 max_delta（0 到 1，左开右闭）。转回原精度后越界的分量沿用上一步。总损失未下降或边界变差就停止，返回最近一次接受的结果，最多试 5 步。保留两路输入和原音轨。
- report 可直接写入 JSON，和种子、检查点、掩膜、模型及输入版本一起留档。elapsed_seconds 包括优化与设备传输，不含校验和回放。默认 CPU，显存为 null。传 device=torch.device("cuda") 时记录该进程在该设备自上次重置以来的 PyTorch 分配峰值。专用进程可在调用前自行执行 torch.cuda.reset_peak_memory_stats()，峰值仍含驻留权重。
- 把 optimized 作为独立候选按前文解码并原速审片。压低残差可能削弱有效修改，尤其是狭小区域。仍需比较目标缺陷、边缘闪烁、身份和保护区。不得按此损失自动选片。

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/test_h3_latent_opt.py tests/test_h3_packed_replay.py
```

CPU 复现使用 PyTorch 2.15.0+cpu、diffusers 0.44.0 和 tests/test_h3_packed_replay.py 的单层随机权重模型（初始化种子 1947）。合成输入 5×32×64，4 步调度的第 1 步前分支（从 0 起），提示向量取负，左半可编辑。按上例三步均被接受。

| 输入种子 | 优化前边界均方差 | 优化后边界均方差 | 最大改动 |
|---|---:|---:|---:|
| 1947 | 0.000149129 | 0.000069388 | 0.00999999 |
| 1948 | 0.000120231 | 0.000054482 | 0.00999999 |
| 1949 | 0.000075752 | 0.000033997 | 0.00940295 |

这组输入仅验证梯度和分支隔离，没有真实镜头或解码样片。

## P2 · 受限执行一次局部修复提案

离线入口 `engine/h3_lsp_program.py` 默认关闭。调用方固定镜头、模型、检查点、原提示和编辑提示向量、调度器、时间窗及区域标签。只把提案的原始 JSON 文本交给 `execute_program`，避免先解析时丢失重复键。此入口不调用外部服务，也不读写素材。

沿用上文 `replay_packed_prompt` 的单镜头参数，示例使用 5 帧合成输入。区域名指向导演预先批准的完整标签张量，每个张量独立标明目标、保护区和遮挡。

```python
from h3_lsp_program import Limits, execute_program

source = """
{"op":"local_prompt_smooth","region":"face","start":0,"stop":5,
 "strength":1,"predictions":6,"steps":3,"max_delta":0.01}
"""
inputs = run.copy()
regions = {"face": inputs.pop("labels")}
reference, local, optimized, audit = execute_program(
    source, regions=regions, limits=Limits(6, max_steps=3, max_delta=0.01),
    **inputs,
)
```

- 每次只接受一个至多 2048 字符的 JSON 对象。只允许表中两种操作，拒绝重复键、额外字段、未知区域和越界值。不能指定文件、代码、设备、整镜重拍或额外控制项。示例 inputs 只含必需的回放参数，省略 include_retake 和 person_guide。
- 从零计帧，左闭右开区间必须包含在调用方窗口内。按压缩网格投影后必须有可编辑格。strength 在原提示与编辑提示向量间做线性插值，范围为 (0, max_strength]，上限默认 1。它不限制像素变化幅度。
- predictions 是本次模型前向次数上限，不能超过 max_predictions。预检按实际调度序列从 index 起的剩余长度乘二计费，涵盖原片和局部分支。预算不足直接拒绝。此项不限制耗时、显存或多次调用的累计成本。

| op | 附加字段 | 返回候选 |
|---|---|---|
| local_prompt | 无 | local，optimized 为 None |
| local_prompt_smooth | steps 和 max_delta | local 及其独立 CPU 优化结果，要求可见边界 |

梯度步数和累计改动上限沿用上一节，并受调用方 max_steps、max_delta 限制，两项默认均为零。将 audit 与模型、输入、种子和区域标签版本一起保存，可核对提案、调用方预算、分支位置、预测次数、可编辑格数及可选优化报告。单次调用不选片、不覆盖原片。

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/test_h3_lsp_program.py tests/test_h3_packed_replay.py
```

沿用上一节的 CPU 模型和输入。1947、1948、1949 三个种子各有 2 个可编辑格，实测各调用模型 4 次。三路视频张量与直接调用回放和优化函数逐项相等，音频保持原样。另测切换区域、缩短时间窗和半强度插值，仅选中的 1 个格发生变化。以上仅验证执行约束，未评测真实镜头的修复效果。

## P2 · 可选的多目标潜变量损失

沿用上文同一次回放的 reference 和 local。仅可信调用方可给 optimize_local 传 goals，受限 JSON 入口不接受监督张量或权重。各权重独立取 [0, 1]，默认全零，保持原空间损失、步长和报告格式。只需提供已开启项的数据。以下示例同时开启五项。

```python
from h3_latent_losses import LatentGoals
from h3_latent_opt import optimize_local

goals = LatentGoals(
    identity=0.5, face=face_mask,
    lip_sync=0.01, mouth=mouth_mask, lip_axis=axis, lip_target=curve,
    motion=0.25, geometry=0.25, geometry_pairs=links, protection=1,
)
optimized, report = optimize_local(
    reference, local, labels=run["labels"], video_shape=run["video_shape"],
    start=run["start"], stop=run["stop"], steps=3, max_delta=0.01, goals=goals,
)
```

所有监督张量放在 CPU。以 project_labels 返回的网格 [T,H,W] 为准，时间格与原始视频帧的对应关系取其第二个返回值。掩膜必须非空且只选可编辑格。

| 项 | 输入与计算 |
|---|---|
| identity | face 为 bool 网格。对选中行计算与原片潜向量的平均余弦距离，原片方向须有效。 |
| lip_sync | mouth 为 bool 网格，至少覆盖两个时间格。用预先校准的 float32 单位向量 lip_axis [96] 投影嘴部潜向量，按时间格取均值，与原音轨对齐的开口目标 lip_target [T] 计算均方差。仅统计嘴部可见的时间格。 |
| motion | 在相邻时间格同一位置且两端均可编辑时，匹配原片的时间一阶差分，计算均方差。 |
| geometry | geometry_pairs 为 int64 [N,2]，每行给出同一可见表面点在较早和较晚时间格的展平索引 (t*H+y)*W+x。由调用方按深度和相机投影筛除遮挡，两端必须可编辑。匹配原片沿对应点的特征差分。 |
| protection | 标签 2 本身始终锁定。对其四邻域内去重后的可编辑格计算相对原片的均方差。若该项上升，拒绝本步，即使整体边界误差下降。 |

启用任一项后，losses 为原空间均方差加各项加权和。weights 记录非零权重，components 记录初始及各接受步的未加权分项。每步将梯度按最大绝对分量归一化后乘 max_delta / steps，沿用累计限幅、原精度检查及边界回退。步数只计本次优化。监督数据不参与求导，另行留档其版本、曲线校准和投影来源。

这些损失是潜空间代理指标。身份项依赖原片脸部可信，唇音项需要调用方提供与当前模型匹配的投影轴和同尺度目标曲线，代码不从音频自动估计二者。仍需解码后评测身份和同步。

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/test_h3_latent_opt.py tests/test_h3_packed_replay.py
```

沿用上文 CPU 随机权重模型和输入种子 1947、1948、1949。左列用作脸和嘴部，右列标为保护区，几何对应为左列跨时间格的点对。用原片第一个通道合成开口目标，仅验证计算路径。三个种子均降低加权损失，边界误差未增加，累计分量改动不超过 0.01，保护区及音频逐项不变。

## P2 · 单镜有限轮次与回退

离线入口 `engine/h3_lsp_iteration.py` 默认关闭。每镜一次调用，使用同一检查点、模型、种子、提示和区域表。传入已保存的无修改回放 CPU 样本 original，及上文受限执行示例中的 inputs、regions。每轮独立回放，核对原片视频和音频张量完全一致后再评审。若不一致，停止并保留此前结果。

以下用两组模拟评审演示第二轮目标分达标但质量退化时的回退。实际使用时由可信调用方在 review 中解码候选副本，按与原片相同的预登记标准打分。提案只能提供受限 JSON，不能指定分数、评审函数或总预算。

```python
import json
from h3_lsp_iteration import Review, iterate_shot
from h3_lsp_program import Limits

reviews = iter([Review(0.6, 0.9, (True, True)), Review(0.95, 0.8, (True, True))])
result = iterate_shot(
    original, [json.dumps(json.loads(source) | {"strength": 0.5}), source],
    baseline_score=0.2, baseline_quality=0.85, target=0.9,
    max_rounds=5, prediction_budget=12, review=lambda sample: next(reviews),
    regions=regions, limits=Limits(6, max_steps=3, max_delta=0.01), **inputs,
)
assert result.audit["best_round"] == 1
assert result.audit["stop_reason"] == "regression"
```

- 每镜限 1 至 5 轮。每次执行前核算双分支实际所需的前向次数，剩余额度不足时不再取提案。原片已达标、候选达标、轮次用完或提案耗尽均提前结束。总额度只计循环内的回放，原片准备、候选解码与评审另计。每轮内部的梯度步数仍受 Limits 限制。
- 普通提案评 local，平滑提案评 optimized。score 为修复目标分，quality 为保留质量分，均在 [0, 1] 内且越高越好。相对当前最佳（初始为原片）任一分下降就停止并回退。只有全票通过、目标分严格提高且质量不降才更新最佳。同分保留先前结果。
- votes 至少一票，True 表示通过。全票否决即停止。意见不一致时优先停止并标记 manual_review，另存争议样本 disputed，不替换 best。结果中的 original 和 best 均为内存样本，best_round 为 0 表示回退到原片。audit 包含各轮程序、成本、评审、采纳情况与停止原因，可序列化为 JSON。入口不覆盖或发布素材。

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/test_h3_lsp_iteration.py tests/test_h3_lsp_program.py tests/test_h3_packed_replay.py
```

CPU 集成测试沿用上文单层模型和种子 1947，用模拟评分依次评审局部编辑和平滑结果。两轮各调用模型 4 次，第二轮达标，返回的最佳视频与独立执行平滑提案逐项一致，音频与原片一致。

## LSP v2 · 动态跟踪 Mask 与音画联合对白局部重绘

在保持默认行为不变（静态框 + 全音轨锁定）的前提下，新增两项按需开启（opt-in）能力：

1. **动态跟踪 Mask（`realizer/lsp_tracker.py` + `box_keyframes` / `mouth_keyframes`）**：
   - `track_face_and_mouth` 使用 MediaPipe `FaceLandmarker` 逐帧跟踪人脸与嘴部（支持多脸按初始框锁人、EMA 平滑、遮挡置 `occluded: true`），并通过 4D Ramer-Douglas-Peucker 压缩为紧凑 `box_keyframes` 与 `mouth_keyframes`。
   - `track_object_box` 使用双向多尺度归一化互相关（`cv2.TM_CCOEFF_NORMED`）跟踪任意非人脸局部区域并自动标记遮挡帧。
   - `engine/h3_lsp_service.py` 新增 `interpolate_box_keyframes` 与 `build_labels_from_track`，`build_person_guide_from_spec` 支持逐时间分箱动态 `mouth_keyframes`。
2. **时间窗音频解冻（音画联合对白 LSP）**：
   - `engine/h3_local_repair.py` 新增 `editable_audio_tokens`，按 MiniMax-H3 通道优先布局 `[audio_channels, num_audio_latents]` 将 `[audio_start, audio_stop)` 映射为精确音频潜变量掩膜。
   - `replay_local`、`H3SchedulerReplay.replay`、`replay_packed_prompt`、`optimize_local` 及 `/v1/videos/lsp-repair`（`unlock_audio` / `audio_window`）支持只解冻对白窗口内的音频潜变量与视频局部共同去噪，窗口外视频与音频潜变量均严格锁定为 `0.0`，并在解码 PCM 边界做 20ms 升余弦平滑拼接。

### 真机 50 层 MiniMax-H3 实测（960×544 · 124 帧 · 24 步 · 第 8 步分叉）

在《茶未凉》车窗告别镜头（`start=20, stop=110`，动态跟踪得 10 个人脸关键帧 + 13 个口型关键帧，100% 覆盖 / 0 遮挡）上，联合开启 12 层 `PersonGuide(identity=0.50, mouth=0.30)`、`prompt_scale=2.5`、P2 `optimize_local(steps=3, max_delta=0.05)` 与对白音频窗 `audio_window=[24, 96)`：

| 指标 | 实测值 | 说明 |
|---|---|---|
| 可编辑视频 Token | `2270 / 18870`（12.0%） | 动态紧贴移动人脸与口型轨迹 |
| 选区外视频潜变量最大误差 | `0.0` | 严格逐项锁定 |
| 选区内视频潜变量最大变化 | `2.5715` | 显著局部重绘 |
| 像素背景漂移 `BgMAE` | `0.0719 / 255` | 低于静态框 `0.0833`，相对整镜重拍降 **90.0%** |
| 像素前景变化 `FgMAE` | `2.6082 / 255` | 前后景选择比 **36.3×** |
| 可编辑音频 Token（`[24, 96)`） | `242 / 414` | 仅解冻对白窗口 |
| 窗口外音频潜变量最大误差 | `0.0` | 严格逐项锁定 |
| 窗口内音频潜变量最大变化 | `0.5324` | 音画联合重绘生效（窗口内 PCM 最大变化 `0.1859`） |
| P2 `optimize_local` | 3/3 步接受（`0.109s`） | 总损失 `0.01861 → 0.01782`，边界损失 `0.00298 → 0.00288` |
| 峰值显存 | `56.26 GiB` | 单卡 FP8 FastH3 + VAE 解码 |

验证命令：

```bash
python -m pytest -v tests/test_lsp_tracker.py tests/test_lsp_api.py
python -m pytest -v -rs tests/test_h3_local_repair.py tests/test_h3_latent_opt.py \
  tests/test_h3_lsp_service.py tests/test_h3_packed_replay.py \
  tests/test_h3_scheduler_replay.py tests/test_h3_lsp_program.py tests/test_h3_lsp_iteration.py
```

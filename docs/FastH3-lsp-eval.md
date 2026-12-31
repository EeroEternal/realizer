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

合成测试从中途检查点开始，用 1947、1948、1949 验证两步原地更新与逐步保护。尚未接入真实 FastH3 调度器或验证车窗样片。

## 缺陷定位与人工对照

先由审片人独立标注原速片段，按 `sha256sum window-1947.mkv` 的结果填写 video_sha256。以下为 `human.json` 格式示例，哈希和坐标都是占位值。确认无缺陷时填写空数组。

```json
{
  "video_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
  "findings": [{
    "category": "identity",
    "start_s": 1.0, "end_s": 1.5,
    "box": {"left": 0.45, "top": 0.3, "right": 0.51, "bottom": 0.39},
    "evidence": "车窗旁士兵左脸出现暗斑"
  }]
}
```

时间窗以秒为单位，含起点、不含终点。矩形左上角原点，横纵坐标分别除以画面宽高，一个时间窗用一个包围框。快速移动时分段标注。类别沿用 period、props、identity、motion、framing、continuity，面部斑点归入 identity。包围框只供定位，不直接当作修复掩膜。

以下第一条命令需配置 GEMINI_API_KEY，会外发 8 fps 静音预览和场景简述，仅在获准外发这些内容时运行。定位默认关闭，不改变有声素材的授权要求。第二条只读本地 JSON，每次对照一个镜头。

```bash
python -m realizer.film_gemini window-1947.mkv --brief '车窗旁的士兵' \
  --localize --html review.html > review.json
python -m realizer.film_defect_eval review.json human.json --threshold 0.5 > scores.json
python -m pytest -q tests/test_film_gemini.py tests/test_film_defect_eval.py
```

- 归档原片哈希、生成配置、评审模型、简述、人工标注、评审响应和评分。拒绝哈希不一致、评审未完成、时间越界或缺失定位信息的输入。
- 同类别且时间 IoU 与区域 IoU 都达到阈值才可配对。先最大化一对一匹配数量，再最大化各对两项 IoU 乘积之和。matches 逐对记录两项 IoU，false_positives 和 false_negatives 分别列出未匹配的预测和人工标注索引。索引从 0 开始，重复预测也计误报。
- 置信度低于 0.7 或 uncertain 为真的预测列入 manual_review，仍参与评分。用 HTML 定位后回看原速素材，8 fps 预览可能遗漏短时缺陷。0.7 和默认 IoU 阈值 0.5 都是实验初值，尚未用真实样片校准。工具不触发重拍或自动选片。

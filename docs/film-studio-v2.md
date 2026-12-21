# Realizer Film Studio V2

想从一句故事创意开始，可用 [自动编剧](writer.md) 生成可编辑的项目和分镜。

用 JSON 管理分镜、演员和声音素材。命令行逐镜拍摄或导入候选，选片后将胜出片段的末帧交给下一镜，最后输出影片与质量报告。

## 先离线试跑

需要 Python 3.10 以上、FFmpeg 和 ffprobe。以下命令从仓库根目录运行，每次使用新的输出目录，以免覆盖之前的素材。

```bash
uv sync --extra studio
uv run --extra studio realizer-film examples/film.json --out data/ferry-demo
```

默认 mock 生成测试图案，能验证剪辑和混音流程。它不会根据人物或首帧绘制画面，因此模拟生成时不强制接缝检查。查看 `master.mp4`、抽帧图 `master.jpg` 和 `report.json`。报告记录种子、任务、各项分数、淘汰原因、入选镜头与剪辑时间线，包含本地路径和剧本内容。工具不会自动发布或上传成片。

## 使用真实素材

- **本地 H3** 在环境或 .env 设置 `REALIZER_OMNI_BASE_URL`，默认地址为 `http://127.0.0.1:8003`。下列命令会提交真实生成任务，服务需支持同步视频接口。当前 FastH3 按帧组对齐，Omni 的整数请求限制为 5 至 14 秒，实际时长以生成文件为准。
- **已有视频** 在单个镜头填入 `"sources": ["a.mp4", "b.mp4"]`，该镜头跳过生成，评估所有导入片段。媒体路径相对项目 JSON 所在目录解析。导入镜头的 retakes 必须为 0。

```bash
uv run --extra studio realizer-film examples/film.json --provider omni --out data/ferry-h3
```

## 编排镜头

需要交叉剪辑或跨镜头记录剧情时，参阅[多场景剧本与剧情连续性](story.md)。使用 `--plan-only` 可在生成前核对剧情变化、接拍来源和请求数量。

从[双镜头示例](../examples/film.json)复制项目，完整字段见[项目模型](../realizer/film_project.py)。

- 在 actors 给角色设置 appearance、costume、最多四张 portraits 与台词文件表 lines。在每个镜头的 cast 中按名字引用。外观、服装、焦距与 movement 会加入生成提示词。
- 每镜可指定一种首帧来源。continue_previous 使用上一镜入选片段的末帧，first_frame 指定图片，portrait_of 使用演员第一张肖像，use_previs 使用 Blender 起始帧。生成端仅接收单张首帧，多张肖像用于可选视觉评审。角色外貌仍可能漂移。
- takes 为首轮候选数，范围 1 到 8。每镜的起始种子为项目 seed 加上从零开始的镜头序号乘 12。首轮没有候选过线时最多追加 retakes 次，范围 0 到 4。提交结果不明确时停止，重跑前应先核对报告与服务上的任务。
- 默认按曝光、运动、可用的音视频时长差及接缝 PSNR 评分。threshold 默认 65。静物镜头可设置 allow_static 放宽静止检查。只有合格的候选才能入选。
- 显式添加 `--vision` 会把提示词、肖像、角色首次单独出镜的入选拼图（若有）、首帧和当前候选的六帧拼图发送至配置的视觉模型，可能产生费用。配置 REALIZER_LLM_BASE_URL、REALIZER_LLM_MODEL 和服务所需的 REALIZER_LLM_API_KEY，开启 REALIZER_LLM_VISION。评审包含角色、物理表现、表演、构图和连续性，缺失维度按可用权重重算。抽帧评审无法验证每一帧或口型同步。

## 检查服装颜色连续性

在需要对比的每个镜头中，为同名角色设置取样框。例如，《末班渡轮》的两镜都可以用以下配置检查雨衣下半部。

```json
{
  "cast": {
    "Lin": {
      "wardrobe": {"box": [0.47, 0.76, 0.53, 0.90], "min_match": 65}
    }
  }
}
```

- `box` 按左、上、右、下排列，坐标从画面左上角开始，宽高都归一化到 0 至 1。角色移动时可加 `end_box`，工具在起止框之间线性插值。取样框需要手动指定。
- 首次启用检查时，每个候选从六个样本中选出与其余样本颜色分布总体最接近的一张，检查镜内稳定性。只有入选候选的参照样本会用于后续镜头。计划换装时可在相应镜头省略 `wardrobe`，原参照会保留。
- 建议先省略 `min_match`，只记录分数。查看每镜的 `take-*-costume-*.png`，确认六格都覆盖同一件衣服，再按素材设置门槛。低于门槛会直接淘汰候选，颜色分数不参与合格候选排序。
- 在 `report.json` 的 `shots[].takes[].wardrobe` 中，`reference_sample` 表示参照图中的格号，`samples` 是当前六格的颜色相似度。为容忍一次短暂遮挡，评分时排除最低分的格子（`ignored_sample`），取其余最低分作为 `score`。格号从左到右由 1 开始。系统不会判断最低分是否真的由遮挡造成。

《末班渡轮》实测中，第一镜得 88.71 分，第二镜与第一镜对比得 86.98 分。对第二镜整幅画面做 120 度色相旋转后得 0 分，在 65 分门槛下被淘汰。逆光、背景和连续遮挡都可能影响分数。颜色相近无法证明演员身份一致，抽样也可能漏掉短暂换色。

## 单人镜头的面部连续性

可从已完成的影片[导出数字演员档案](actor-profiles.md)，在新项目第一镜就使用多角度参考图。

在单人镜头里设置 `"min_identity": 85` 并加上命令行参数 `--vision` 或 [`--local-vision`](local-vision.md)。角色需要有肖像，或在前面已有单人镜头。优先提供清晰的正脸或侧脸肖像，避免首个入选镜头只有背影。没有参照或未开启视觉评审时，工具会在开始拍摄前报错。

此时模型按可见面部特征给 identity 打分，忽略服装。分数低于门槛或模型返回 null（无法看清面部）时，该候选会被淘汰。全部候选不合格时，生成镜头可按 retakes 设置重拍。分数来自视觉模型对拼图的判断，不代表身份概率。此功能只筛选候选，无法直接修改生成画面中的五官。背影、剪影和远景建议省略此门槛。

## 布光、曝光检查与调色

镜头里的 `lighting` 会加入生成和审片提示词，例如 `"lighting": "Low dawn sun behind Lin, soft reflected fill on the face"`。导入已有素材时不会重新布光。

在每个候选的 `inspection.lighting` 和成片的 `master.lighting` 中查看六帧亮度。每帧的 `mean_luma` 范围为 0 至 255，`near_black_pct` 与 `near_white_pct` 分别统计亮度不高于 5 和不低于 250 的像素百分比。镜头可设置 `"max_luma_jump": 25`，相邻抽样帧的平均亮度变化超过 25 时淘汰该候选。默认只记录。快速闪烁可能落在采样间隔里，开灯、转场和大幅运镜也可能引起亮度变化。

将以下字段放到项目顶层，复现《末班渡轮》清晨版的调色。选片后统一处理全片，原始素材、衔接首帧和服装参照保持原样。

```json
{
  "color_grade": {
    "contrast": 1.035,
    "gamma": 1.08,
    "saturation": 0.91,
    "split_tone": 0.045
  }
}
```

对比度和伽马的默认值为 1，饱和度默认为 1，设为 0 可去色。分离色调 `split_tone` 范围为 −0.3 至 0.3，正值使暗部偏蓝、高光偏红，负值反向，默认 0。省略整个配置可跳过调色。

## 3D 预演（Bob / Blender）

```bash
uv run --extra studio realizer-film examples/film.json --previs-only --bob --out data/ferry-layout
```

支持使用 **Bob**（推荐，单文件零依赖、毫秒级启动）或 **Blender** 渲染 3D 预演：
- `--bob [PATH]`：使用 Bob 渲染；省略路径时自动按 `REALIZER_BOB_BIN`、`PATH` 中的 `bob`、`~/github/bob/dist/bob-linux-x86_64` 顺序查找。每镜输出 `stage.pipe`、`stage.glb` 和首、中、尾三张 PNG（`start.png`、`middle.png`、`end.png`）。
- `--blender PATH`：使用 Blender 或已安装 `bpy` 的 Python，每镜输出 `stage.blend` 和三张 PNG。
- `--previs-only` 未指定引擎时，会优先自动使用 Bob，找不到再回退到 `blender`。

`camera` 的 `start`、`end`、`target` 和演员的 `start`、`end` 使用 Z-up 三维坐标，角色用几何体表示。正式生成时附加 `--bob`（或 `--blender blender`）可一并渲染预演。仅在 `use_previs` 为真时将预演首帧传给生成端，完整三维轨迹不会传入 H3。

## 声音与导出

参阅[表演分析与对白混音](performance.md)，了解逐帧表演检查、口型偏移估算、对白分轨、声像与配乐压低。

在角色中写入 `"lines": {"call": "sound/call.wav"}`，在该镜头对应角色的 cast 条目中填入 `{"line": "call", "delay_s": 0.4, "gain_db": -2}`。台词相对镜头起点延迟，可跨切点延续。将镜头 original_db 设为 null 可静音原声。

项目顶层可加入 `"tracks": [{"kind": "ambience", "file": "sound/pier.wav", "start_s": 0, "gain_db": -12}]`。start_s 从全片开头计时。支持 dialogue、foley、ambience、effects、music 和 reverb 外部音轨，需自行提供录音，包括混响素材。按入选片段实际时长剪辑，输出 24 fps H.264 和 48 kHz 双声道 AAC，音轨截到片尾。

## 跨镜头角色检查

开启 `--vision` 后，系统按 cast 中只有一位角色的条件，保存每个角色首次单独出镜的入选拼图。后续该角色再次出场时，连同 portraits 一起发送给配置的视觉模型。报告中 solo_references 记录了引用路径。实际生成的画面可能包含其他路人，请核对入选拼图。

服装颜色检查可完全离线运行。在每个需要检查的镜头中为角色标出衣服区域，例如以下 cast 字段。

```json
{
  "cast": {
    "Lin": {
      "wardrobe": {
        "box": [0.47, 0.76, 0.53, 0.90],
        "end_box": [0.47, 0.56, 0.53, 0.73],
        "min_match": 65
      }
    }
  }
}
```

- 坐标依次为左、上、右、下，按画幅宽高归一化到 0 至 1。取样框从 box 直线移动至 end_box，省略后者则固定。取样位置需要人工指定。
- 每镜抽取六帧，保存为 `take-XX-costume-N.png`。第一镜用该候选中颜色分布最接近其余样本的一帧检查镜内变化。首次启用检查的入选镜头确定该角色的固定参考，后续候选均与这个参考比较。
- 每帧的颜色直方图重合度换算为 0 到 100 分，取第二低分，允许一次短暂遮挡。报告中 wardrobe 记录各帧分数和参考来源。省略 min_match 仅记录结果。设置后低于阈值的候选在视觉审片前淘汰，适用原有的重拍上限。
- 建议先不设阈值，检查裁剪图后再选择分数线。照明变化、出框、背景混入都会影响结果。相近颜色的不同服装也可能通过。计划换装的镜头可省略 wardrobe。此检查不判断脸部身份。

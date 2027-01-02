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

### Bob 2.0 动态预演

在提交生成任务前，可以先离线检查运镜和遮挡。以下示例使用静止演员、两件道具和同一座码头，按顺序展示手动、固定、推进、拉远、横移、环绕和升降。每镜 4 秒。

```bash
uv run --extra studio realizer-film examples/bob-camera.json \
  --bob --previs-only --previs-video --previs-fps 24 --previs-fast \
  --out data/bob-camera-demo
```

- `--previs-video` 选择 Bob 并启用 FFmpeg H.264 编码。每个 `shot-NNN/` 写入无声 `previs.mp4`，输出根目录按镜头顺序无重编码合并为 `previs.mp4`。时长采用各镜头原始 `duration`，不应用最终剪辑、音频或转场。
- `--previs-fps` 默认 24，接受 1 到 120 的整数。`--previs-fast` 对视频使用 Bob 快速光栅化。两项都需要 `--previs-video`。三张 PNG 保留原有渲染模式，光照可能与快速视频不同。
- 每镜 `camera.json` 记录帧数、帧率、焦距和从 0 开始的位置、目标关键帧。手动模式在首尾之间线性插值，其他路径复用 Blender 的 `trajectory()`。横移同步移动目标，负 `travel_m` 表示向左。`camera.roll_deg` 让 Bob 从水平逐步倾斜至指定角度，默认 0。GLB 为首帧布景快照。
- 仅加 `--previs-video` 而不加 `--previs-only` 会继续正式制作。视频供审片使用，`use_previs` 仍只取首帧。

### 预演布景和道具

Bob 根据命名场景的 `setting` 选择码头、街道、室内或灰色摄影棚。没有场景 ID 时按镜头提示词匹配中英文关键词，连续镜头继承来源镜头的布局。规则无法识别时回退到摄影棚。可以在 `scenes` 中显式指定布景，也可以让 `--idea` 编剧输出结构化布景和运镜字段。编剧的 `camera_path` 在编译时写入 `camera.path`。

```json
{
  "title": "码头",
  "setting": "清晨的渡口",
  "previs_set": {
    "layout": "pier",
    "props": {
      "crate": {"center": [-1.25, 0.2, 0.36], "size": [0.9, 0.8, 0.72], "color": [0.82, 0.58, 0.21]}
    }
  }
}
```

`layout` 可选 `auto`、`studio`、`pier`、`street`、`room`。道具是轴对齐长方体，中心和尺寸按 XYZ 顺序以米计，RGB 色值在 0 到 1 之间。同名道具可覆盖模板。每镜的 `previs.json` 保存解析后的布局。同一命名场景共享静态几何，动态位置按下文规则更新。

### 持久化场景和跨项目续拍

先用三个镜头演示递送包裹、切到办公室、返回码头，再在独立进程中从上次的码头状态续拍。

```bash
uv run --extra studio realizer-film examples/bob-world.json \
  --previs-only --previs-video --previs-fast --out data/parcel-a

uv run --extra studio realizer-film examples/bob-world-next.json \
  --previs-only --previs-video --previs-fast \
  --previs-state data/parcel-a/world/state.json --out data/parcel-b
```

命名场景使用 `scene` ID 保存独立的位置记录。每次返回时继承上一次在该场景预演结束时的位置，包括普通切镜。不同场景可以使用相同的道具名。无场景 ID 时，只有 `continue_previous` 继承上一镜的位置，跨项目复用需要命名场景。摄影机仍由每镜独立指定。正式制作的首帧选择仍由 `resume_scene`、`continue_previous` 和 `use_previs` 等规则决定。

```json
{
  "scene": "pier",
  "prompt": "Lin slides the parcel toward Bo.",
  "cast": {"Lin": {"end": [-1.05, 0.2, 0]}, "Bo": {}},
  "prop_moves": {"parcel": [1.65, -0.45, 0.32]},
  "camera": {"path": "locked", "lens_mm": 35}
}
```

- 演员只在列入本镜 `cast` 时显示。省略 `start` 时沿用该场景最后的位置，首次出场默认在原点。显式指定 `[0,0,0]` 会回到原点。没有 `end` 则保持起点。
- `prop_moves` 指定道具中心的绝对终点，按 XYZ 顺序以米计。该道具从起点线性移动。编剧可通过 `actor_starts`、`actor_ends` 和 `prop_moves` 输出这些位置。线性移动不计算碰撞。
- 导入状态时，下一项目可以省略对应场景的 `previs_set`。显式指定的布局和非空道具定义必须与导入值一致。改变场景 ID 即可使用新布景。断点续跑时使用原始输入状态重新演算，避免把最后一镜的落点当作第一镜的起点。
- `world/state.json` 在每镜成功预演后原子更新，保存已完成的命名场景和演员颜色编号。道具当前中心优先读取 `positions`，未移动的道具保留初始中心。每镜的 `world.json` 记录来源镜号和结束状态，`previs.json` 记录解析后的起点和终点。
- `world/manifest.json` 映射演员、布景、可移动道具和镜头编号。固定布景按场景导出一次，演员脚底与可移动道具中心分别置于局部原点，每项都有独立的 `.pipe` 和 `.glb`。镜头仍从结构化参数生成自包含的 `stage.pipe`。修改导出的 GLB 不会回写到状态中。

## Bob 双足演员与提箱动作

运行[码头送件示例](../examples/bob-courier.json)，查看取件、步行、松手、箱子回弹和演员跑回的两个连续镜头。

```bash
realizer-film examples/bob-courier.json --previs-only --previs-video --previs-fast --previs-fps 24 --out data/bob-courier
```

- 在演员定义中设置 `"previs_rig": "biped"`。默认使用简化角色 `marker`，导入世界时省略该字段会继承已有骨架。镜头内的 `cast.Lin.gait` 可选 `walk` 或 `run`，路径为等高直线。静止时朝向 −Y。
- 在箱子上设置 `"handle": true`，在演员走位中设置 `"carry": "case"`。提手中心位于箱顶上方 0.095 米。起始时，提手应位于行进方向右侧 0.36 米处，水平误差不超过 0.08 米，高于脚底 0.89 至 1.05 米。一个箱子只允许一名演员搬运，不能同时使用 `prop_moves`。
- 镜头进度达到 12% 时右手握住提手，22% 时提起并出发，72% 时到达，78% 时松手。默认轻放，需要终点有等高支撑面。设置镜头字段 `"prop_drops": {"case": 0.32}` 可改为松手下落。未被搬运的箱子从首帧开始下落。恢复系数范围为 0 至 0.6，取 0 时不回弹。
- 下落按 9.81 米/秒² 的重力和 120 Hz 采样计算，额外记录碰撞时刻。落点取地面或水平投影重叠的最高静止箱体顶面。镜头内无法落稳时会报错。当前不模拟旋转、侧向碰撞、手指抓握或移动物体间的碰撞。
- 编剧可用 `actor_gaits` 和 `carries` 按演员指定步态与道具，用 `prop_drops` 按道具指定恢复系数。下一镜继承最终位置和骨架类型，朝向根据新路径重新计算。
- 独立的双足演员资产 `world/actor-NNN.glb` 包含蒙皮与 `idle`、`walk`、`run` 三段动画。`stage.glb` 只保存镜头首帧，完整动作见 `stage.pipe` 和 `previs.mp4`。`use_previs` 仍只向生成端传递首帧。

## Bob 几何引导与 H3

从仓库根目录运行，需安装 `studio` 依赖、Bob 2.0 和 FFmpeg。输出目录必须是新目录。下面把码头第一镜的动作压到 5 秒请求时长，生成与 H3 帧数规则匹配的 124 帧视频。

```bash
python -m realizer.film_bob_guide examples/bob-courier.json data/bob-h3 --shot 1 --duration 5
```

`--shot` 从 1 开始计数。导出器先按剧本解析之前各镜的世界状态。每次导出一镜，`--duration` 默认为 5，可设为 5 至 14 的整数。画幅固定 640 × 384，24 fps，帧数向上补到 `17*n+5`。同一份 `stage.pipe` 驱动 RGB 渲染和网格求值。每次独立计算渲染帧及 H3 潜空间采样时刻的场景。

| 文件 | 约定 |
|---|---|
| `guide.mp4`、`frame001.png`、`frame124.png` | 引导视频及无损首尾参考帧，末帧编号随时长变化 |
| `geometry.json` | 像素内参 K、各帧 3 × 4 世界到相机矩阵、物体 ID 表和道具名。相机坐标向右、向下、向前为正，像素中心在半整数位置 |
| `layers/frameNNN.npz` | `depth` 为相机 Z 深度（米），`object_id` 为网格编号。背景两者均为 0。按 `props` 的零起始下标查找 `prop_N`，双足演员按部件编号 |
| `layers/flowNNN.npz` | 从本帧到下一帧的可见点，`xy` 为源像素，`delta` 为目标减源的二维像素位移。无效和被遮挡的点省略 |
| `manifest.json` | H3 输入。每隔 8 像素采样首帧，按三角形重心坐标追踪表面点，记录归一化的源与目标 XY 和目标深度。5 秒请求产生 36 组对应点 |

在有 H3 权重和 CUDA 的模型环境中运行编码。只需复制 `guide.mp4` 和 `manifest.json` 到同一目录。生成对照时也要带上首尾 PNG。

```bash
python engine/h3_geometry_guide.py data/bob-h3/manifest.json data/bob-h3/guide.safetensors --with-transport
```

按 [FastH3 配置](FastH3-cinema.md) 将服务环境变量 `H3_GEOMETRY_GUIDE` 指向该文件。请求使用相同的尺寸、帧率、时长和首尾参考帧，在 `extra_params` 中设置 `{"duration":5,"geometry_guide":{"strength":1,"release":1}}`。去掉 `geometry_guide` 即为基线。`--with-transport` 导出映射，搬运首帧特征仍需显式设置 `transport_mix`。

该路径支持 Bob 生成的固定拓扑不透明网格，包含关节动画和移动箱子。拓扑改变时中止。遮挡检查使用目标像素的 ID 和深度容差，薄边缘可能丢点。H3 读取的是视频和可见轨迹，稠密深度、ID 与相邻帧位移用于检查或后续处理。此流程独立于 `use_previs`。

### 码头送件的对照评估

对固定机位的码头送件示例，可在安装 NumPy 和 OpenCV 的环境中比较同一种子、提示词和首尾帧的基线与引导视频。

```bash
python examples/eval_bob_courier.py data/bob-h3 data/bob-h3/guide.mp4 base.mp4 guided.mp4
```

脚本将视频按首尾对齐到预演帧，按颜色、面积和宽高比选出最大的黄色候选区域。所有帧都计入平均交并比（IoU），漏检记为 0。中心误差只统计检测成功的帧。箱体变色、多个黄色物体或变形可能干扰检测，需结合视频判断。此指标只衡量该示例中的箱体位置与轮廓。

### 码头实测

在四张 RTX 6000D 上运行 FastH3 FL2VA，使用 Turbo4 LoRA、FP8 和 640 × 384 首尾参考图。种子为 3103、3105、3107，每个种子采用相同的首尾帧和提示词，分别关闭引导和启用 `strength=1, release=1` 的引导。每个条件共计 372 帧，全部检测到黄色候选区域。

| 采样步数 | 引导 | 箱子中心平均误差（像素） | 箱子平均 IoU |
|---|---|---:|---:|
| 4 | 关 | 47.05 | 0.330 |
| 4 | 开 | 2.61 | 0.875 |
| 8 | 关 | 46.50 | 0.330 |
| 8 | 开 | 1.67 | 0.908 |

四步时种子 3105 的人物有重影，3103 的头盔有拖尾。八步抽查画面更干净。八步仍使用相同的 Turbo4 权重，仅修改请求中的 `num_inference_steps`。这一组结果只适用于该固定机位、强引导、风格化送件镜头。强引导会保留预演画风，写实换风格和复杂运镜仍需分别验证。

实验包中 `compare8-种子.mp4` 从左到右依次为 Bob、基线和开启引导的结果。`comparison.json` 保存单片评分。八步基线文件以 `base8` 开头，八步引导文件以 `extended` 开头，种子 3103 省略后缀。每条生成视频的同名 JSON 记录请求参数与引导开关。

### V7 写实参考帧与分区引导

已编码的 Bob 引导可离线附加区域信息。使用同一镜头的 `geometry.json` 和 `layers/frameNNN.npz`，在安装了 NumPy 和 safetensors 的环境中运行。此步骤不需要重新运行 VAE。

```bash
python -m realizer.film_bob_regions data/bob-h3 data/bob-h3/guide.safetensors data/bob-h3/regions.safetensors --prop case
```

每个潜空间时刻取时间最近的渲染帧，在每个 32 × 32 像素区域内计算可见演员和选中道具的面积占比。`--prop` 可重复，未选道具归入背景。新的 `regions` 张量有两列，第三类背景占比为 1 减去前两列之和。只校验网格和尺寸，需确保原始引导和掩码来自同一镜头。

将 `H3_GEOMETRY_GUIDE` 指向新文件并重启 FL2VA 服务。参考图使用构图匹配的写实首尾帧。码头示例的请求参数如下。

```json
{"duration":5,"geometry_guide":{"strength":1,"release":0.22,"actor_scale":0.65,"prop_scale":1,"background_scale":0}}
```

三个比例范围均为 0 到 1，默认 1。引导权重乘以各区域比例的面积加权平均值，保留原来缺乏可见轨迹的空洞。纯背景区域在本例中不注入预演特征。混合区域仍会受到演员或道具的影响。`release` 是扩散采样进度，和镜头内动作时间无关。旧版引导可以继续使用，缺少区域数据时拒绝非默认比例。

评估时可以额外指定写实首帧，比较固定机位两侧静态区域的 RGB 平均绝对误差。此指标不衡量人物写实程度。`multiple_yellow_candidates` 统计同帧出现多个符合尺寸条件的黄色连通区域，`excess_yellow_area` 统计黄色总面积超过目标 1.4 倍的帧数。相互遮挡或较淡的重影可能漏检，需要抽查视频。

```bash
python examples/eval_bob_courier.py data/bob-h3 --background data/bob-v7/frame001.png data/bob-v7/base-3103.mp4 data/bob-v7/early-3103.mp4
```

#### 三个随机种子的实测

以 Bob 码头送件首尾帧为构图参考，用 imagegen 生成同一真人风格工人的首尾参考图。FastH3 FL2VA 使用 Turbo4 LoRA，8 步，FP8，640 × 384，24 fps，种子 3103、3105、3107。每个条件均有 372 帧。视频名的后缀是种子，同名 JSON 保存请求或改时记录。

| 条件 | 箱子平均中心误差（像素） | 同帧多个黄色候选 | 边缘 RGB 平均绝对误差 |
|---|---:|---:|---:|
| base 写实首尾帧 | 42.82 | 0 | 11.62 |
| early 提前退出区域引导 | 32.93 | 71 | 12.13 |
| retime 基线视频重排时间 | 23.71 | 0 | 11.75 |

`early` 在 3103 上保留了写实画面，但 3105 出现第二个人，3107 出现第二个箱子。只在 3103 试验的全画面强引导 `full` 中，中心误差为 1.21 像素，人物和环境明显转回简化模型。只计最大黄色区域会高估重影画面的质量。不能根据该评分自动选择引导强度。以上结果只适用于本例，现有默认参数保持不变。

#### 可选的剪辑时序调整

```bash
python -m examples.retime_bob_courier data/bob-h3 data/bob-v7/base-3103.mp4 data/bob-v7/retime-3103.mp4
```

该示例要求固定机位、24 fps、帧数匹配，且每帧只检测到一个候选箱子。脚本用动态规划按约四分之一秒的间隔匹配目标轨迹，保留首尾帧并约束每段速度。输出为无声视频和记录零起始源帧号的 JSON。三条基线分别重复了 17、16、14 帧，并跳过同等数量的帧。动作可能有顿挫，手提高度仍受原片限制。该方法直接使用评分所依据的目标位置进行优化，结果只说明本镜头的时序拟合程度。

### V8 写实参考视频的局部特征搬运

本例固定使用 V7 的 `retime-3103.mp4` 提供外观，用 Bob 的轨迹计算可见权重和箱子目标位置。三个生成种子共用同一个参考片，不能据此判断不同参考片或新场景的泛化效果。只有手提箱实验使用颜色检测，服务端只读取预先计算的特征和位移。

在 H3 模型环境中运行编码。需要 Bob 的原始 `guide.mp4` 和 `manifest.json`。写实参考片必须与原始引导视频等长、同尺寸，帧率为 24 fps。编码器会记录参考片的 SHA-256，后续步骤会核对它。

```bash
python engine/h3_geometry_guide.py data/bob-h3/manifest.json data/bob-v8/donor.safetensors \
  --donor-video data/bob-v8/retime-3103.mp4
python -m examples.guide_bob_courier data/bob-h3 data/bob-v8/retime-3103.mp4 \
  data/bob-v8/donor.safetensors data/bob-v8/protected.safetensors --protect-background
```

第二步使用 NumPy、OpenCV 和 safetensors，可在 CPU 上运行。逐帧检测黄色箱子，将参考中心减去 Bob 可见掩码中心得到反向采样位移。在潜空间时间点附近用最多五帧平滑，保留首尾原始特征。每个时间点仅在本帧内双线性采样，单位为 16 像素的潜空间单元。局部影响随距离衰减。比箱子中位深度近 0.15 米以上的外部遮挡物保持原位。可选的 `--protect-background` 将影响范围进一步限制在箱子扫过的轮廓与邻近深度表面，降低远处栏杆的变形风险。颜色检测要求每帧只有一个清晰候选，目标不可见或采样点的平滑位移超过 80 像素时需重新对齐镜头。

将 `H3_GEOMETRY_GUIDE` 设置为导出的引导文件并启动 FL2VA 服务。使用与参考片匹配的写实首尾帧、提示词和 640 × 384 画幅。示例的 `extra_params` 如下。

```json
{"duration":5,"geometry_guide":{"strength":1,"release":1,"motion_scale":1}}
```

`motion_scale` 范围为 0 至 1。默认 0 保留原始参考特征，1 应用全部位移。非零时需要引导文件含 `motion_offsets`，且不能同时启用 `transport_mix`。位移只作用于参考特征，不直接修改生成片像素。目标网格和检测器均基于同一组箱子掩码，因此中心误差属于本场景内的拟合指标。视觉检查仍需覆盖手部、箱体、腿部和背景。

```bash
python examples/eval_bob_courier.py data/bob-h3 --background data/bob-v8/frame001.png \
  data/bob-v8/donor-3103.mp4 data/bob-v8/move-3103.mp4 data/bob-v8/protected-3103.mp4
```

`rail_rgb_mae` 在目标箱子横坐标为 240–400 像素时，计算中心左右各距 50–90 像素、纵坐标 164–191 的区域相对写实首帧的 RGB 平均绝对误差。该值也会受到水面变化、人物遮挡和光照的影响，仅用于辅助检查本例背景。

#### 码头对照结果

四张 RTX 6000D，FastH3 FL2VA，FP8，Turbo4 LoRA 采样 8 步。种子 3103、3105、3107，每个条件 372 帧，均能检测到黄色候选。三组使用相同写实首尾帧、提示词及参考片。箱子平均中心误差和栏杆误差越小越好，IoU 越大越好。

| 条件 | 平均中心误差（像素） | 平均 IoU | 栏杆 RGB 误差 | 多个黄色候选帧 |
|---|---:|---:|---:|---:|
| donor 原位特征 | 24.13 | 0.341 | 23.50 | 0 |
| move 完整位移 | 4.62 | 0.636 | 26.16 | 0 |
| protected 完整位移加背景保护 | 5.66 | 0.575 | 23.71 | 1 |

完整位移更贴近箱子中心，但会拉弯栏杆，种子 3103 中还出现了不自然的抬臂。背景保护改善了局部背景，仍可见手部模糊和箱子下沿残影。当前是固定机位、单个黄色箱子的实验，默认不开启特征搬运。

实验包的 `compare-protected.mp4` 为种子 3105 的对照，`compare.mp4` 为 3103 的未保护版。画面依次是 Bob 目标、固定写实参考片、原位参考特征引导和特征搬运结果。`guide.safetensors` 对应未保护版，`protected.safetensors` 对应背景保护版。`p60`、`p75`、`p85` 改变位移比例，`medium` 在保护版上使用 0.6，`fade` 和 `focus` 分别改变退出时间和背景强度。单条参数见同名 JSON，评分见 `scores.json`。

### V9 搬运时联动右臂与箱子

在 V8 码头示例上增加 `--arm-model`。使用 MediaPipe Pose Landmarker 的本地模型，读取写实参考视频的右肩、右肘和右腕。需要安装 `performance` 相关依赖、OpenCV 和 safetensors。模型路径可以替换。

```bash
python -m examples.guide_bob_courier data/bob-h3 data/bob-v8/retime-3103.mp4 \
  data/bob-v8/donor.safetensors data/bob-v9/joint.safetensors \
  --protect-background --arm-model data/models/pose.task
```

在镜头进度 12% 至 78% 之间固定肩部，腕部与箱子使用相同的目标位移，按上下臂的投影长度计算向后弯曲的肘部。将两段手臂的位移沿骨段插值并与箱子周围的位移混合。保留箱体和近处遮挡表面。服务端仍用 `motion_scale=1`、`strength=1`、`release=1`。此模式假定单人向右侧身搬运、右臂清晰可见。投影长度随透视变化，无法保证真实三维关节角度或手指接触。默认关闭。

```bash
python -m examples.eval_bob_grip data/bob-v8/retime-3103.mp4 \
  data/bob-v8/protected-*.mp4 data/bob-v9/joint-*.mp4 --model data/models/pose.task
```

每帧比较生成片和参考片的“右腕坐标减箱子中心坐标”。这是相对手位误差，不是腕部到提手的绝对距离。`shared` 仅计入各视频都识别出单人、单箱且腕部置信度足够的时刻。三个种子 3103、3105、3107 共用一条参考片，六条视频在 81 个抓取帧中有 64 个共同有效时刻。

| 指标 | V8 深度保护 | V9 右臂联动 |
|---|---:|---:|
| 相对手位平均误差（像素） | 13.55 | 9.76 |
| 三个种子各自的 P90 误差均值（像素） | 29.09 | 17.82 |
| 全片箱子平均中心误差（像素） | 5.66 | 5.48 |
| 可测量抓取帧数（共 243 帧） | 238 | 228 |

V9 共同有效帧的手位更接近参考，但可测量帧少了 10 帧。抽查仍有箱子下沿残影和手臂模糊。不能把这一结果直接推广到其他演员、视角或动作。

### V10 多物体与动态机位

[交会镜头](../examples/bob-crossing.json)使用 24° 环绕和 3° 倾斜。演员提黄色箱子往右走，青色推车从身后向左通过。[参考镜头](../examples/bob-crossing-source.json)采用相同的相机轨迹和不同的道具起止位置。两个输入都是 Bob 渲染的视频，方便逐帧核验真值。本实验独立于 V9 的写实单人姿态实验。

```bash
python -m realizer.film_bob_guide examples/bob-crossing-source.json data/bob-v9/source
python -m realizer.film_bob_guide examples/bob-crossing.json data/bob-v9/target
python engine/h3_geometry_guide.py data/bob-v9/target/manifest.json \
  data/bob-v9/crossing.safetensors --donor-video data/bob-v9/source/guide.mp4
python -m realizer.film_bob_objects data/bob-v9/source data/bob-v9/target \
  data/bob-v9/crossing.safetensors data/bob-v9/multi.safetensors --prop case --prop cart
```

用道具名匹配两组 ID 图，支持重复指定 `--prop`。相机内参、逐帧外参、画幅和帧数必须完全一致。依据各自可见轮廓的包围盒计算平移。隐藏、尺寸比例低于 0.65 的道具跳过该时刻，位移超过 80 像素时停止。目标格点映射回参考图时检查道具 ID，清除原位置残留时跳过前景遮挡和其他选中道具。首尾帧的位移归零。该方法适合刚性平移，不能恢复完全被挡住的外观或跨机位重建几何。

### V11 交会保护

增加 `--guard`，根据源、目标两边各道具与其他选中道具间的最短可见距离调节校正量。小于等于 32 像素时暂停该道具的位移修正，32 至 64 像素之间平滑衰减，达到 64 像素时恢复完整位移。该策略在近距离交会时更多沿用参考片动作。

```bash
python -m realizer.film_bob_objects data/bob-v9/source data/bob-v9/target \
  data/bob-v9/crossing.safetensors data/bob-v9/guard.safetensors --prop case --prop cart --guard
python -m examples.eval_bob_crossing data/bob-v9/target \
  data/bob-v9/control-*.mp4 data/bob-v9/multi-*.mp4 data/bob-v9/guard-*.mp4
```

每个服务加载一个引导文件，使用目标镜头首尾参考图。对照组和多物体组使用 `multi.safetensors`，分别设置 `motion_scale` 为 0 和 1。保护组使用 `guard.safetensors` 和 `motion_scale=1`。全部使用四卡 FastH3 FL2VA、Turbo4 LoRA、8 步采样、640 × 384、24 fps 和相同的三个种子。轮廓 IoU 按颜色阈值和目标物体可见掩码计算，交会段固定取第 55 至 70 帧。越高表示可见轮廓越接近预演，不能衡量手部接触或电影画质。

| 条件 | 箱子全片 | 推车全片 | 箱子交会段 | 推车交会段 |
|---|---:|---:|---:|---:|
| 原位参考 | 0.546 | 0.664 | 0.802 | 0.811 |
| 多物体位移 | 0.698 | 0.812 | 0.802 | 0.790 |
| 交会保护 | 0.684 | 0.818 | 0.792 | 0.806 |

与原位参考相比，校正位移让两件道具的全片轮廓更接近目标。交会保护恢复了部分推车重合度，但箱子交会段得分略降。部分画面仍有道具边缘重影，保护选项默认关闭。当前结果不支持将保护作为所有镜头的默认策略。

实验包中 `data/bob-v9/grip.mp4` 是写实参考、V8、V9 三路对照，`compare.mp4` 是环绕目标、原位参考引导、多物体位移、交会保护四路对照。每条生成视频的同名 JSON 记录请求参数。`paired-grip.json` 保存手位评估，`scores.json` 保存固定机位箱子评分，`crossing.json` 保存双物体评分。

### V12 写实首尾帧与环绕镜头

用写实首尾帧替换 V11 的预演参考图，沿用四卡、8 步和目标镜头。种子为 3103、3105、3107。基线仅传首尾帧，轻引导组使用 `guard.safetensors`，设置 `strength=1`、`motion_scale=1`、`release=0.18`、`background_scale=0.10`、`actor_scale=0.50`。两组均启用 CPU 指令广播。请求时长为 5 秒，VAE 对齐后实际生成 124 帧。

| 三个种子的平均轮廓 IoU | 箱子全片 | 推车全片 | 箱子交会段 | 推车交会段 |
|---|---:|---:|---:|---:|
| 仅首尾帧 | 0.168 | 0.351 | 0.007 | 0.258 |
| 轻引导 | 0.221 | 0.367 | 0.130 | 0.259 |

箱子交会段的提升主要来自种子 3105。种子 3107 的箱子全片得分从 0.159 降到 0.139。写实场景的光照、海面颜色和遮挡会影响颜色分割，暂不将轻引导设为默认。实验目录 `data/bob-v12/` 中的 `compare.mp4` 展示种子 3103 的预演、基线、较强早期引导与轻引导。可用以下命令复算配对结果。

```bash
python -m examples.eval_bob_crossing data/bob-v9/target data/bob-v12/cpu-*.mp4
```

### V13 提箱姿势与候选筛选

在 `examples/bob-crossing.json` 的 `shots[0].cast.Lin` 中保留 `"carry": "case"`，可增加 `"carry_pose": "hip"`（右肘微弯、提手靠近腰带）或 `"carry_pose": "thigh"`（右臂放下、箱子贴近大腿）。省略时保持原提示词。这个选项仅影响 `Project.prompt()`，不改 Bob 骨骼或模型参数。手写提示词要避免给出冲突动作。

使用 V12 写实首尾帧和轻引导参数，取 3103、3105、3107 三个种子，逐一对照项目生成的提示词。下表为三种子均值。中心距离按最大黄色候选相对 Bob 可见箱子中心计算，九条片均检出 124 帧。

| 姿势 | 箱子全片 IoU | 箱子交会 IoU | 推车全片 IoU | 箱子中心误差 px |
|---|---:|---:|---:|---:|
| 省略 | 0.194 | 0.030 | 0.388 | 38.42 |
| thigh | 0.228 | 0.119 | 0.291 | 38.30 |
| hip | 0.260 | 0.185 | 0.299 | 33.08 |

另九条手写长提示词实验未显示同样收益。轻引导下，低提和腰侧提箱的平均箱子 IoU 分别为 0.127 和 0.123，低于 V12 的 0.221。姿势描述和种子均会影响推车表现，不建议统一替换。

```bash
python -m examples.eval_bob_crossing data/bob-v9/target data/bob-v13/{old,carry,belt-carry}-*.mp4 --rank
python -m examples.eval_bob_courier data/bob-v9/target data/bob-v13/{old,carry,belt-carry}-*.mp4
```

`--rank` 针对本例的颜色和尺寸。连续至少三帧出现多个黄色候选时，标记 `review_duplicates` 并排到末组。每组按箱子和推车各自全片与交会段的四项 IoU 最低值从高到低排序，同分比较均值。颜色分割不能判断手部接触。实验目录 `data/bob-v13/` 的 `rank.json` 记录九条项目候选，`compare.mp4` 并排展示种子 3105 的预演与三种姿势。

### V14 按道具调节引导

重新运行 V11 的 `film_bob_objects`，或给已有引导添加目标画面的分道具可见面积。后者沿用旧位移场，需选用同一镜头的目标数据。

```bash
python -m realizer.film_bob_regions data/bob-v9/target data/bob-v9/guard.safetensors   data/bob-v14/named.safetensors --prop case --prop cart
```

用 `H3_GEOMETRY_GUIDE` 加载新文件，在 `extra_params.geometry_guide` 中设置以下字段。

```json
{"strength":1,"release":0.18,"motion_scale":1,"actor_scale":0.5,"background_scale":0.1,"prop_scales":{"cart":0.25}}
```

各道具取值范围为 0 到 1。未指定的道具沿用 `prop_scale`，默认 1。每个 32 × 32 区域按可见面积加权，控制的是引导强度，位移场仍共用。旧文件可照常使用全局设置。缺少分道具数据或名称不匹配时，服务拒绝按名称调节的请求。

下表使用 V13 的 hip 提示词和三个相同种子，列出平均轮廓 IoU。最后一组同时调整 release 为 0.26、actor_scale 为 0.20、background_scale 为 0.02，无法单独归因于某一参数。

| 箱子 / 推车强度 | 箱子全片 | 箱子交会 | 推车全片 | 推车交会 |
|---|---:|---:|---:|---:|
| 1 / 1 | 0.260 | 0.185 | 0.299 | 0.220 |
| 1 / 0.25 | 0.259 | 0.200 | 0.287 | 0.195 |
| 0.25 / 1 | 0.194 | 0.038 | 0.284 | 0.165 |
| 0.45 / 1，延长引导 | 0.243 | 0.163 | 0.375 | 0.256 |

延长引导时出现色块与推车重影。颜色评分会把重影计入轮廓，需人工审片。保留原默认设置。实验目录 `data/bob-v14/` 中的 `compare.mp4` 对照种子 3105 的前三组与 Bob 目标，`rank.json` 对照全部十二条候选。使用 `--rank` 时，timing 记录两种颜色的可见像素横坐标中位数首次稳定交叉的帧号。交叉前后均需连续三帧，每种颜色至少一百像素。正误差表示偏晚，无法确认时返回 null。此指标不参与排名。

### V15 推车重影筛查

`examples.eval_bob_crossing --rank` 增加了推车复核标志 `review_cart`。从 Bob 可见掩码获取宽、高和面积的第 95 百分位数。忽略面积小于参考面积 5% 的青色区域。单块宽、高或面积超过对应参考值的 1.4 倍时标记该帧。分离区域只检查 HSV 亮度至少 130 的部分，合并跨度超限时也标记。连续三帧触发时与重复箱子一样排入复核组。报告的 `cart.spill_frames` 从 1 开始计数，`cart.spill_streak` 为最长连续帧数。

以下对照沿用 V14 延长引导、三个种子和每条 124 帧，仅修改 `structure_mix`。异常帧为三条视频合计，IoU 为三条均值。

| structure_mix | 推车异常帧 / 372 | 推车需复核条数 | 推车全片 IoU | 箱子交会 IoU |
|---|---:|---:|---:|---:|
| 0 | 106 | 2 | 0.375 | 0.163 |
| 0.15 | 87 | 2 | 0.354 | 0.092 |
| 0.35 | 10 | 1 | 0.304 | 0.075 |
| 0.70 | 3 | 0 | 0.291 | 0.066 |

强结构引导减少超出轮廓的色块，但交会动作偏离预演。此检测针对固定配色与尺度，可能漏掉轮廓内部的重影，也可能将透视放大误判为异常。保持默认参数。实验目录 `data/bob-v15/compare.mp4` 依次展示 3107、3103、3105 的四路对照，评分可按下列命令复算。

```bash
python -m examples.eval_bob_crossing data/bob-v9/target data/bob-v14/late-*.mp4 data/bob-v15/m*-*.mp4 --rank
```

### V16 交会时动态混合结构引导

使用 V15 相同的提示词、种子、引导文件和采样参数。远距离比例为 `structure_mix`，近距离比例为 `crossing_structure_mix`。道具可见中心距离在 3 至 6 个网格间时平滑过渡。比例降低时保留更多原始引导细节。省略近距离参数可复现固定比例。

| 远 / 近 | 推车异常帧 / 372 | 箱子交会 IoU | 推车交会 IoU | 推车全片 IoU |
|---|---:|---:|---:|---:|
| 0.70 / 0.70 | 3 | 0.066 | 0.171 | 0.291 |
| 0.70 / 0 | 0 | 0.197 | 0.198 | 0.292 |
| 0 / 0.70 | 97 | 0.059 | 0.211 | 0.343 |
| 0.70 / 0.25 | 2 | 0.077 | 0.181 | 0.294 |

本例中 0.70 / 0 的两项交会均值都比固定 0.70 高，但箱子提升主要来自种子 3105。种子 3103 的交会仍晚 6 帧，箱子交会 IoU 为 0。种子 3107 的推车全片 IoU 从 0.163 降至 0.147。异常帧来自颜色与区域检测，不能排除轮廓内部的重影。暂不改变默认值。

```bash
python -m examples.eval_bob_crossing data/bob-v9/target data/bob-v14/late-*.mp4 \
  data/bob-v15/m70-*.mp4 data/bob-v16/{detail,smooth,balance}-*.mp4 --rank
```

本地实验目录 `data/bob-v16/` 的 `compare.mp4` 依次对照种子 3107、3103、3105。左上为固定 0.70，右上为 0.70 / 0，左下为 0 / 0.70，右下为 0.70 / 0.25。`schedule.json` 记录 37 个时间格的混合比例，`summary.json` 汇总各组的重合度、异常帧和交会时间误差。

### V17 双道具交会剪辑与筛选

仅用于本例的黄色箱子、青色推车和 24 fps 无声剪辑。命令创建新目录，保存候选视频和 report.json。原片不变，输出不含音频。不要直接用于需要同步对白的镜头。

```bash
python -m examples.finish_bob_crossing data/bob-v9/target data/bob-v17/recheck \
  data/bob-v16/detail-*.mp4 data/bob-v17/detail-*.mp4 --local
```

脚本根据预演和原片分别检测交会帧。首尾帧保持不变，交会前后三帧维持原速。启用 `--local` 后，每侧只在 max(6, 3 × 绝对误差帧数) 帧内平滑调整播放速度。省略时在交会前后八帧之外使用全段变速。速度曲线约束在 0.5 到 1.5 倍，取最近的原始帧，会跳帧或重复帧。已经对齐的片段直接复制视频流。无可信交会时刻或变速空间不足时跳过该片。报告中事件帧从 1 开始，源帧索引从 0 开始。

重新解码成片后再评分。本实验采用以下筛选条件，阈值仅针对这个场景。

- 交会误差不超过一帧，无连续三帧的重复箱子或推车越界标记。
- 箱子和推车各自全片及交会段的四项 IoU 均至少 0.10，任一指标相对原片下降不超过 0.02。
- 通过后按四项最低分排序，以均值打破平局。无人通过时 winner 为 null。

原三个种子为 3103、3105、3107，新增六个为 3111、3113、3115、3117、3119、3121。均使用 V16 的 0.70 / 0 配置。全段变速时新增六条均未通过，随后在同一批视频上试验局部变速。局部模式结果如下，属于本批探索性实测。

| 九条样片 | 原片 | 局部变速 |
|---|---:|---:|
| 交会平均绝对误差（帧） | 4.22 | 0 |
| 箱子交会 IoU | 0.100 | 0.119 |
| 推车交会 IoU | 0.232 | 0.175 |
| 推车异常帧 | 9 | 6 |

时间对齐不能修正道具高度和独立走位。3105 原本已对齐，直接复制视频流后入选。3117 通过筛选，另外七条需复核。输出按种子从小到大排列，review.mp4 为九宫格，selected.mp4 为入选片，local/report.json 记录逐片帧映射与筛选依据。默认生成参数不变。

### V18 双道具共同构图修正

在 V17 局部变速的基础上，可显式启用 `--crop`。以下命令从原始九条视频开始，输出静音审片文件，不修改输入视频。

```bash
python -m examples.finish_bob_crossing data/bob-v9/target data/bob-v18/recheck \
  data/bob-v16/detail-*.mp4 data/bob-v17/detail-*.mp4 --local --crop
```

在第 55 至 70 帧测量预演掩码与调速后画面中的两件道具位置。每件道具取可见像素横纵坐标的中位数，至少八帧能同时定位两件道具才尝试调整。将两件道具各自的典型偏移取平均，用同一个平移和缩放变换调整整个画面。首尾保留原构图，中段保持固定裁切，前后平滑过渡。

比较无裁切、最多放大 1.08 倍和最多放大 1.15 倍的不同候选。解码后执行 V17 的同一套检查。通过者优先选推车异常帧少的版本，再比较四项 IoU 的最低值和均值。无合格候选时保留未裁切的调速片供复核。报告中每条记录的 `options` 保存实测候选，`crop` 记录选用的调整，`zoom` 为放大倍率减 1，`pan` 为相对画面中心的像素位移。省略 `--crop` 不做构图修正。

| 复用同一批九条样片 | V17 局部变速 | V18 局部变速加构图修正 |
|---|---:|---:|
| 通过筛选 | 2 | 4 |
| 平均交会误差（帧） | 0 | 0 |
| 箱子交会 IoU | 0.119 | 0.175 |
| 推车交会 IoU | 0.175 | 0.213 |
| 推车全片 IoU | 0.339 | 0.359 |
| 推车异常帧数合计 | 6 | 6 |

这批结果复用已有视频和相同评分器，未经独立场景验证。裁切可能损失画面边缘和细节，无法分别修正人物、箱子与推车间的相对位置。入选 3105，另有 3107、3113、3117 通过。其余五条保留复核。输出目录中 selected.mp4 为优选片，compare.mp4 依次对照 3107、3113、3105，review.mp4 为九宫格，auto/report.json 是完整逐片记录。summary.json 的 before 为原始生成片，V17 对照数据见 comparison.json。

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

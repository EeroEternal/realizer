# FastH3 镜头实验

## 选择推理服务

每个进程组只装载一种 DiT 和一种采样配置。服务启动后先检查 `/health` 的
`partition`、`quality`、`default_steps`、`default_shift` 和 `capabilities`。
普通文本及首尾帧任务使用 `H3_PARTITION=fl2va`，参考图使用
`H3_PARTITION=ref2va`。同一次请求不能混合首尾帧和参考图。

| H3_QUALITY | 默认步数 | 默认 flow shift | Turbo 权重 |
| --- | ---: | ---: | --- |
| turbo4 | 4 | 6 | 对应任务的 4 步 v1.0 |
| turbo8 | 8 | 6 | 对应任务的 8 步 v1.0 |
| base | 24 | 12 | 不加载 |

使用与现有引擎相同的容器和模型目录。把 `engine/` 作为一个整体同步。
以下命令在各自独立的 GPU 主机或容器运行，端口只开放给可信客户端。

```bash
cd engine
export PYTORCH_ALLOC_CONF=expandable_segments:True H3_COMPILE=0
unset H3_LORA_PATH
H3_PARTITION=fl2va H3_QUALITY=turbo8 torchrun --nproc_per_node=8 server.py
# 在第二个独立环境启动
H3_PARTITION=fl2va H3_QUALITY=base torchrun --nproc_per_node=8 server.py
```

自定义 Turbo 路径需要包含 fl2v 或 ref2v 和对应的步数。
显式设置空的 H3_LORA_PATH 可选择 Base。Base 可使用 24、32 或 50 步。
增加步数不会启用模型接口未声明的 CFG 或负面提示词。

异步网关允许操作员设置 `P2_FL2VA_TURBO4_URL`、`P2_FL2VA_TURBO8_URL`、
`P2_FL2VA_BASE_URL` 及对应的 `P2_REF2VA_*` 地址。请求体的 `quality`
默认是 `turbo4`。旧的 P2_FASTH3_URL 仅作为 FL2VA Turbo 4 的默认值。
缺少目标服务返回 503，健康检查和推理回包都要匹配配置。升级前准备好
Ref2VA 服务，否则现有参考图请求会失败。保持网关与推理服务版本一致。

## 两阶段重拍

安装 Realizer 的 studio、cast 依赖，系统提供 FFmpeg 和 ffprobe。
在已有 Project JSON 中选择一个镜头。最小项目可写成下面的形式，
图片路径相对于 JSON 所在的目录。

```json
{
  "title": "站台",
  "seed": 1947,
  "actors": {"Sam": {"appearance":"A young soldier in an olive uniform."}},
  "shots": [{
    "prompt": "A soldier at an open train window. Steam hisses. No music.",
    "cast": {"Sam": {}},
    "native_dialogue": [{"actor":"Sam","language":"English","text":"See you around, old friend.","start":2}],
    "first_frame": "window.jpg",
    "duration": 5,
    "takes": 4
  }]
}
```

```bash
realizer-passes shot.json --index 1 --out run01 --tier turbo8 \
  --draft-url "$DRAFT_URL" --base-url "$BASE_URL" --base-steps 24
```

native_dialogue 让模型生成英语或普通话原声，不能和配音字段 dialogue 混用。
将 camera.path 设为 track 且省略 movement 时，正 travel_m 自动描述向右横移，负值描述向左横移。

使用两个直连 FastH3 同步服务地址。输出目录必须是新目录。
可额外指定 last_frame，或改用 reference_images 和两个 Ref2VA 服务。
本命令处理显式提供的锚点，角色肖像、预演图及前镜尾帧要先选好。
通过技术检查的候选按现有 film 评分排序。所有候选失败则停止。
只对胜出种子重拍一次，保留原候选及 report.json。Base 从种子重新采样，
可能改变动作、对白和构图。这里没有复用 Turbo 中间潜变量。

- `--flow` 开启光流和闪烁检查。快速跟拍可能触发误报。
- `--vision` 通过配置的视觉模型评审接触表，可能向外部服务发送图像。
- `--dialogue-model face.task` 需要 performance 依赖。单人近景的下颌开合
  与混合音频能量相关性必须可信且偏移在 100 毫秒内。环境声或多张脸会干扰结果。
- `--align-audio` 只在 Base 结果有明确偏移时另存校时版并复测。
  整条混音一起平移，会影响音效。保留原件。检测无法判断台词或音素是否正确。
- `--camera` 需要两个 FL2VA 服务都装载实验轨迹权重。
  相机参数由 Project 的 camera 提供。保持 movement 文案和 path 一致。
  推理对目标视频 token 的投影添加射线条件残差。精确运镜尚未验证。

## 实验适配器

训练脚本依赖引擎所用的 Diffusers MiniMax H3 模块、PyTorch、
OpenCV 和两张有足够显存的 GPU。运行目录下的 manifest.json 为数组。
每条记录有 video、prompt 和可选的起始帧 offset。仅使用获准训练的素材。
每次读取 22 帧，居中裁到 320×192。最后一条必须来自不同视频，
用于选取验证误差最低的迭代。验证误差没有改善时不写权重。

```bash
python engine/train_h3_head.py manifest.json --kind actor --rank 8 --out actor.safetensors
```

actor 和 cinema 使用相同的低秩输出投影训练，区别在训练集。通过
H3_HEAD_ADAPTER 指定单个权重。训练目标是冻结 DiT 的视频速度残差，
没有人脸识别损失或电影美学奖励。验证误差下降不能当作身份一致性或观感提升。
仅支持 transformer 分区，所有适配器默认关闭。

训练 camera 时每条记录还需要 camera.lens_mm 和 camera.poses。
poses 为对应这 22 帧的递增采样，每项是帧号、相机位置 xyz、目标 xyz，
采用 Blender 的 Z 向上坐标和水平 36 mm 传感器。可以用
`[[f,*pos,*aim] for f,pos,aim in trajectory(spec,22)]` 从
realizer.film_previs 导出。保持训练素材与姿态匹配，使用 5:3 图像以免裁剪改变视场。
推理时通过 H3_CAMERA_ADAPTER 指定文件。有限的合成场景只适合测试链路。

## 镜头级超分

```bash
realizer-finish shot.mp4 --weights realesr-general-x4v3.pth --height 1440 --out detail.mp4
realizer-seedvr shot.mp4 --root "$SEEDVR_ROOT" --devices 0,1 --size 17 --out temporal.mp4
```

第一条命令使用 finish 依赖和 [Real-ESRGAN 通用权重](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth)。
通过光流平滑网络增加的细节，在切镜时重置。第二条需要已经能运行
[SeedVR2 3B 推理脚本](https://github.com/ByteDance-Seed/SeedVR/tree/e4de8c24441a67e1b7df56abea10645059bb1185)
的独立环境及权重。使用同一 Python 环境安装 Realizer。
按指定的可用 GPU 编号分配重叠窗口，每卡独立加载一个模型。显存不足时先用
9 帧窗口。两种方法都针对恒定帧率的单镜头，保持原始宽高比和帧数，
保留原音轨，拒绝覆盖已有输出。1344×768 的输入升至 1440 行得到 2520×1440。

## 多层 LoRA 和相机控制实验

在仓库根目录运行。训练使用两张 GPU，第一张放冻结的 BF16 DiT，
第二张放文本编码器和 VAE。训练清单沿用上面的格式，多层脚本相对清单目录解析
视频路径。最后一个视频只用于选择迭代，请另备独立测试镜头。每五步和最后一步
比较三个固定噪声样本的平均速度预测误差。只在优于冻结基线时写入新文件。

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
python engine/train_h3_layers.py actor.json --kind actor --layers 8 24 40 \
  --rank 16 --lr .0001 --steps 15 --out actor-layers.safetensors
python engine/train_h3_layers.py cinema.json --kind cinema --ff \
  --rank 16 --lr .0001 --steps 15 --out cinema-layers.safetensors
# 生成训练片需要 bpy 4.5 和 ffmpeg，输出目录必须是新目录
python -m realizer.film_camera_data streets --scenes 3
python engine/train_h3_layers.py streets/manifest.json --kind camera \
  --rank 32 --lr .001 --steps 40 --out camera-layers.safetensors
```

默认训练第 8、24、40 层的 Q、K、V 和输出投影，`--ff` 额外训练两处前馈投影。
角色可选 `--face-weight 6`，每条训练与验证记录都要提供
`"face_box": [0.32, 0.23, 0.58, 0.65]` 这样的矩形。四项分别表示居中裁剪后
归一化的左、上、右、下边界，应覆盖 22 帧中的同一张脸。框内 token 的损失权重
为框外的 6 倍，再归一化到均值 1。加权误差只能和同样加权的基线比较。

相机采用独立的六维射线投影，在各选定层前注入目标视频 token。
训练画幅为 5:3，不允许改变视场的裁剪。Blender 默认渲染三组街景各六种运动，
另用第四组街景反向横移做验证。几何体街景只适合检查控制信号。

```bash
unset H3_HEAD_ADAPTER H3_CAMERA_ADAPTER H3_LORA_PATH
export H3_PARTITION=fl2va H3_QUALITY=base H3_COMPILE=0
export H3_LAYER_LORA="$PWD/actor-layers.safetensors:$PWD/cinema-layers.safetensors"
export H3_LAYER_CAMERA="$PWD/camera-layers.safetensors"
torchrun --nproc_per_node=8 engine/server.py
```

只设置需要且已生成的权重。LoRA 在启动时合并，切换要重启。相机仅在
`extra_params.camera_rays` 含有效的 lens_mm 与 poses 时启用。
用响应头 X-H3-Layer-Adapters 和 X-H3-Layer-Camera 核对实际配置。
所有新增选项默认关闭。

固定首帧、提示词、种子和 LoRA，分别省略和提供轨迹，运行
`python -m realizer.film_camera_eval off.mp4 on.mp4`。
工具每三帧估计一次全局相似变换，返回中心横纵位移占宽高的百分比、
缩放变化和内点比例。相机向右平移时静态背景应向左移，x_pct 应为负。
纹理不足、近景遮挡、切镜、视差和固定噪点会干扰估计。内点比例低时人工复核。
该测量不能还原三维外参。

## 方向对照训练与特征损失

以下实验参数默认均为 0。每个实验应从冻结基座开始，给输出文件取新名称。
验证集仍是清单最后一条，比较时保持清单、裁剪、噪声和损失定义相同。

```bash
python engine/train_h3_layers.py streets/manifest.json --kind camera --rank 32 \
  --steps 40 --lr .001 --direction-weight .5 --out camera-next.safetensors
python engine/train_h3_layers.py actor.json --kind actor --rank 16 \
  --steps 15 --lr .0001 --face-weight 6 --feature-weight .15 --out actor-next.safetensors
python engine/train_h3_layers.py cinema.json --kind cinema --ff --rank 16 \
  --steps 25 --lr .0001 --feature-weight .25 --out cinema-next.safetensors
```

- 相机训练给同一视频、文本、时间步和噪声配两条相反轨迹。正向误差比反向误差
  低不到 0.0005 时，加上按 direction-weight 加权的差额。静止或反转后完全相同
  的射线不适合这项训练。导出要求正向误差低于冻结基线，同时 reverse_gap
  为正值，即反向误差大于正向误差。仍需实拍确认位移方向。
- 角色训练从预测速度还原干净潜变量，比较脸框内各 token 与目标特征的余弦距离。
  它没有使用专门的人脸识别网络。每条记录都要给 face_box，face-weight 要大于 1。
- 电影风格训练比较归一化潜变量的通道相关矩阵。它对纹理统计敏感，无法评判
  动作表演、历史准确性或电影叙事。三类训练的损失数值不能横向比较。

## 对照镜头验收

```bash
python -m realizer.film_face_eval actor.jpg base.mp4 tuned.mp4 --stride 3
python -m realizer.film_camera_eval off.mp4 on.mp4 --stride 1
```

角色对照要求同帧率、同帧数、单人、固定首帧和种子。需要本地 MediaPipe face.task。
工具只在所有版本均检测到一张可用脸的帧上计算分数。检查每个版本 detected 和
共同帧数 matched，掉检会改变样本分布。appearance_median 为与参考图外观相似度
的中位数。paired_delta_median 先逐帧减去首个视频的相似度再取中位数。
sharpness_median 反映面部局部边缘强度，噪声和锐化同样会推高它。

对静态街景横移可在 realizer-passes 上加 `--verify-track`，独立于 `--camera`。
两个阶段均逐帧测量。默认判据为平均内点比例至少 40%，背景向预期方向移动
至少画宽的 1%，且水平位移百分比不小于纵向位移和缩放的绝对百分比。
若已选镜头未通过，改选通过检查的最高分候选。全部未通过时停止并保留 report.json。
这些阈值是经验值。大面积移动前景、低纹理、切镜或刻意复合运镜请关闭此检查。

## 角色、对白和步态复验

这些选项均默认关闭。使用 performance、voice 和 cast 依赖，所有检测在本地进行。
以下模型由使用者按各项目的授权条款单独安装，仓库不含权重。

- [OpenCV SFace 2021dec](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
  选原版 face_recognition_sface_2021dec.onnx，存为 data/models/sface.onnx。
  它和 MediaPipe face.task 一起放在 REALIZER_MODEL_DIR 指定的目录，默认 data/models。
- [MediaPipe Pose Landmarker Full](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task)
  存为 data/models/pose.task。
- [Silero VAD](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx)
  存为 data/models/silero_vad.onnx。
- [英语 Zipformer Small](https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-small-en-2023-06-26/tree/e8add5377a6cb7b629b5a0e08d6afe7a73442814)
  在 data/models/english 下放 tokens.txt、encoder-epoch-99-avg-1.int8.onnx、
  decoder-epoch-99-avg-1.onnx 和 joiner-epoch-99-avg-1.int8.onnx。

```bash
realizer-identity --sface --appearance 'traveller' --out cast/lead portraits/*.jpg
python -m realizer.film_face_eval --sface lead.jpg old.mp4 new.mp4 --stride 3
python -m realizer.film_gait --model data/models/pose.task walk.mp4
python -m realizer.film_dialogue_eval --model data/models/english --line 'Keep my letters.' talk.mp4
realizer-performance talk.mp4 --model data/models/face.task --dialogue talk.mp4 \
  --vad-model data/models/silero_vad.onnx --out timing.json
```

SFace 只参与角色建档与验收。旧档案沿用 576 维纹理，新档案记录编码器类型。
使用多个角度的清晰单人照片，至少三张不同样本。比较版本时保持编码器一致。
角色档案的子空间分数与成对比较的余弦相似度量纲不同。两者均不能证明个人身份。

realizer-passes 支持三个独立的可选条件。启用后，Turbo 和 Base 阶段分别检查，
全部候选未通过时停止，report.json 保留逐条依据。

- `--gait-model data/models/pose.task` 适用于单人侧向全身走路。用躯干长度归一化
  双踝水平距离，记录交替领先的帧号。可见率低于 60%、连续交替次数少于四次、
  间隔超出 0.18 至 1.25 秒均不通过。步频只描述节奏，不能判定脚底滑动或物理真实性。
- `--english-model data/models/english` 仅用于单句英文 native_dialogue，
  忽略大小写和标点后要求单词完全匹配。语音识别也会出错，失败时请听原声复核。
- `--vad-model data/models/silero_vad.onnx` 配合 `--dialogue-model` 使用。
  将未检测到人声的时段在分析副本中置零，保留原时间轴。它不会重绘嘴型或分离音效。
  校时仍需另选 --align-audio，音频相关性不足时保留待复核状态。

## 静态场景的深度对应训练

```bash
python -m realizer.film_camera_data streets-depth --geometry
python engine/train_h3_layers.py streets-depth/manifest.json --kind camera \
  --rank 32 --steps 40 --lr .001 --direction-weight .5 --track-weight .2 \
  --out camera-depth.safetensors
```

Blender 从首帧 40×24 个采样位置投射射线，将命中的三维点重投影到末帧，
再次检测可见性。清单 tracks 的每项为首帧归一化坐标 x、y，末帧归一化坐标 u、v
和正的首帧距离。训练在这些位置对比首末潜变量的预测残差变化，保持原有速度损失。
距离用于生成对应关系，推理时仍只传相机射线。此方法假设场景静止，无法监督演员步态。

## 保留原声的英文口型试剪

仅适用于单人、嘴部无遮挡的恒定帧率近景。先核对实际台词，按可听见的长停顿加句号，
再用原视频同时作为画面与对白输入。输出容器需要支持原音轨的编码。

```bash
realizer-performance shot.mp4 --dialogue shot.mp4 --model data/models/face.task \
  --transcript "Keep my letters. I will write again when I get home." \
  --preserve-audio --aligned alternate.mp4 --out mouth.json
```

此模式直接复制首条音轨，不平移或重新编码。按录音中的长停顿切分台词，
每句分别对齐音素并还原到镜头时间轴。如果停顿不足或无法完成对齐，停止输出。
在 P、B、M 需要闭唇时，优先检查相邻一帧中是否已有闭合口型。
仅在嘴角位置、大小和角度足够接近时借用局部画面，同时检查提前闭嘴的前一个元音。
报告 aligned.source_frames 记录从零开始的目标帧和来源帧。其余调整沿用原有的局部变形。

对齐只依据给定的台词和音频。噪声、多人说话或错词都可能造成误判。
在副本上逐帧查看接缝与发音，再以正常速度听看。原始 lip_timing 字段描述输入，
不可当成修正后已通过同步检查的证明。

### 句首提前张嘴的局部校时

在上述命令中同时指定 `--preserve-audio --retime-onsets` 可以试验局部校时。
连续停顿至少 0.55 秒后，若开头是开口元音，且双唇间距和下颌峰值都显示嘴型提前，
工具会将峰值推迟约 0.1 秒以内。它用双向光流在相邻整帧间插值，逐步回到原时间轴。
仅处理单人连续特写，镜头中其他运动也会受调整。快速运动、遮挡、切镜需要人工复核。

报告中 aligned.onset_frames 记录零基输出帧到输入帧的映射，小数表示插值。
output_timing.full 是对导出视频的复测，output_timing.phrases 给出每个区间的
下颌与唇间距测量。正值表示声音晚于动作。短句或含糊的相关峰会标记为
inconclusive，分句数据不会覆盖全片结论。

## 单人对白的独立音画复核

用 [SyncNet](https://github.com/joonson/syncnet_python) 检查一段连续、固定帧率、
音视频均从零开始的单人对白。先切出镜头，尽量使用干净的人声。多人对话、
切镜、配乐或长静音可能产生错误的最低点。此命令只输出 JSON，不改动视频或原有验收结果。

在已安装 MediaPipe 和 OpenCV 的独立分析环境里准备 CPU 版 PyTorch、
SciPy 和 `python_speech_features==0.6`。将上游源码目录加入 PYTHONPATH，
无需运行上游的检测器。使用官方 [v2 权重](https://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model)，
本次文件 SHA256 为 `961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442`。
本次使用 PyTorch 2.8.0+cpu 读取旧格式权重，始终使用 `weights_only=True`。

```bash
git clone https://github.com/joonson/syncnet_python.git data/syncnet_python
git -C data/syncnet_python checkout 907c0b579c2e2d83f0eae1b2ac9e720cde4e5623
PYTHONPATH="$PWD/data/syncnet_python:$PYTHONPATH" OMP_NUM_THREADS=4 \
  python -m realizer.film_syncnet dialogue.mp4 --model data/models/face.task \
  --weights data/models/syncnet_v2.model --alignment performance.json --controls > sync.json
```

可省略 `--alignment` 只测全段。分句需要同一时间线的表演报告中有
`aligned.phones`，音素间隔至少 550 ms 时分句。以 25 fps 取连续五帧，
按窗口中心归属句子。在 ±320 ms 范围内以 40 ms 为一步，用同一批有效
画面窗口比较音画特征距离，排除缺脸及多脸窗口。正值表示声音晚于画面。

`candidate_ms` 只在得到候选时提供。窗口少于 10 个或覆盖率低于 80%、
画面特征静止、最低点在边界、距离中位数与最低点差小于 0.5 或相隔至少
120 ms 的竞争点距离差小于 0.2 时不提供候选。这些是实验阈值，未做跨片标定。
`--controls` 从原始 PCM 分别提前和延后 120 ms 并重新计算音频特征。
只有两次候选移动方向正确且误差均不超过 40 ms 才标记 `shift_check=consistent`。
这只能验证相对偏移响应，无法证明口型正确或绝对同步，禁止据此自动平移声音。

## 逐帧比较角色和横移稳定性

多层角色和美学 LoRA 的权重属于 FL2VA 分区。用同一首帧、种子、提示词、
步数和分辨率分别生成基线、角色版、角色加美学版。Ref2VA 双参考图的生成
流程不同，不能作为这组权重的对照。

```bash
python -m realizer.film_face_eval --stride 1 --sface actor.jpg base.mp4 actor.mp4 combined.mp4
python -m realizer.film_camera_eval --stride 1 track.mp4
```

角色报告只比较所有版本都检出可用单人脸的帧。先看 matched 和各版 detected，
再看相似度第十百分位 appearance_p10、相对第一版分数上升和下降的帧数
paired_improved 和 paired_declined。weakest_run 返回约半秒内平均相似度最低
的一段，帧号从零开始，包含末次采样。窗口最少两个采样点，遇到漏检会断开。
转头和遮挡可能同时影响检出率和相似度，需回看原画。逐帧结果彼此相关，
不能将帧数当作独立试验次数。

相机报告的 x_backtrack_pct 是相对最终水平方向的累计反向移动量，
x_linear_max_error_pct 是画面中心的水平位移与起终点之间匀速插值的最大偏差，
单位均为画幅宽度的百分比。两项只辅助检查匀速横移，不能判定绝对轨迹精度。
同时检查内点比例、纵向位移和缩放。主体运动、视差或被遮挡的背景会降低可信度。

有明显前景视差时，使用 `python -m realizer.film_camera_eval --stride 1 --anchor 448 5 367 250 shot.mp4`
独立检查固定建筑。四个参数按首帧原始像素给出左上角 x、y、宽度和高度。
anchor 通过 SIFT 直接比较首尾帧，报告建筑中心位移占画幅的百分比和局部尺度变化。
匹配点过少或分布过窄时返回 inconclusive。重复纹理可能误配，需核对内点和画面。
局部尺度只描述选定区域，不能用来推断焦距或整段运动。

## FastH3 局部角色记忆实验

每个选定的 DiT 块在自注意力前增加一个独立的残差分支。目标视频区域内的
隐藏向量经归一化和低维投影后，查询该层的八对可训练键值向量。所有时间步和
帧共享这些键值。输出投影零初始化，训练时冻结主干。分支仅向框内目标视频
位置直接写入，后续自注意力仍可能把影响传播到其他位置。每个检查点对应一位
演员，暂不支持从一张照片直接生成检查点。

先在安装了 PyTorch 和 safetensors 的单机上运行合成数据检查。该检查在
第一个进程训练小分支，再广播权重，对比 BF16 分片结果和未分片结果。
它不加载 H3 权重，也不衡量视频质量。

```bash
torchrun --standalone --nproc_per_node=8 engine/check_actor_memory.py
```

完整训练使用现有 H3 训练环境和 FL2VA 模型。清单每行包含 video、prompt、
face_box，可选 offset 和 end_face_box。框为中心裁切后归一化的左、上、右、下
坐标。每个样本读取连续 22 帧，起止框沿视频潜空间的时间轴线性插值，未提供
末框时位置固定。选择同一演员的不同角度、光照和动作，留出独立的末条视频验证。
训练只在留出集损失低于基线时导出文件。

```bash
python engine/train_h3_layers.py clips/manifest.json --kind actor_memory \
  --layers 8 24 40 --rank 32 --face-weight 6 --feature-weight 0.05 \
  --steps 40 --out actor-memory.safetensors
H3_ACTOR_MEMORY="$PWD/actor-memory.safetensors" H3_PARTITION=fl2va H3_QUALITY=base \
  torchrun --nproc_per_node=8 engine/server.py
```

直接向引擎的 `/v1/videos/sync` 发送请求，在 extra_params 中传入以下字段。

```json
{"actor_region":{"box":[0.32,0.10,0.55,0.48],"end_box":[0.42,0.12,0.65,0.50],"strength":1.0}}
```

强度范围 0 至 2，省略 actor_region 或设为 0 时关闭。服务健康检查中的
actor_memory 表示权重已加载，响应头 X-H3-Actor-Memory 表示本次是否启用。
此实验只接入独立引擎，尚未接入云端网关。它依赖手工框，转身和遮挡时
需要分镜处理。测试时保持首帧、种子、步数和提示词一致，先分别比较基线、
仅角色 LoRA、仅局部记忆，再评估叠加。检查相似度低分段、清晰度、口型及
框外背景，多种子和未见镜头均通过后再考虑默认开启。

### FL2VA 实验性输出精修

在各卡汇合后的输出投影处，为目标视频的速度预测加一个低秩残差。首尾参考帧和音频保持原样。每个服务可加载一个精修头，按请求启用。

训练清单为 JSON 数组。每项包含 video、prompt、可选起始帧 offset、唯一的 cache 文件路径、split 和 condition。按场景划分 train、validation、test 三组，避免同一原片的不同切段跨组。训练使用从起始帧开始的连续 22 帧，坐标按中心裁剪后的 320×192 画面归一化。首次提取要给两张卡预留模型显存，路径均相对当前工作目录。

```bash
python engine/train_h3_refiner.py face clips.json face.safetensors --extract-root /models/MiniMax-H3
H3_PARTITION=fl2va H3_REFINER=face.safetensors torchrun --nproc_per_node=8 engine/server.py
```

已有特征缓存时省略 --extract-root，并指定新的输出路径。只保存验证误差优于零残差的检查点。测试误差用于观察泛化，仍需生成对照视频检查身份、动作及镜头轨迹。

在独立引擎 /v1/videos/sync 的 extra_params 中，refiner 与训练清单的 condition 使用相同格式。省略 refiner 时关闭。/health 中 refiner 返回已加载的类型或 null。

- face 按帧汇聚面部特征并在时间轴上计算注意力。示例为 `{"refiner":{"box":[0.45,0.01,0.81,0.8],"strength":1}}`，可另传 end_box。
- motion 使用稀疏关节点轨迹。示例为 `{"refiner":{"poses":[[[0.4,0.6,1]],[[0.5,0.6,1]]]}}`。每个等间隔时刻按相同顺序给出所有点的 x、y 和正深度。
- camera 使用较密集的场景轨迹。示例为 `{"refiner":{"tracks":[[0.1,0.2,0.3,0.2,8]]}}`。各行依次为起点 x、y，终点 x、y 和正深度。端点间采用线性插值，曲线路径可改传 poses。

可在 extra_params 中另传非负整数 refiner_skip，指定开头跳过多少次 DiT 调用，默认为 0。例如单分支共 24 次调用时，设为 16 只在最后 8 次使用残差。多分支时按实际调用次数计数。

#### 面部身份保持实验

训练面部精修头时可加 `--face-drift 2`。默认权重为 0。该项惩罚面部框内残差的空间均值及相邻帧间均值变化，降低整体偏移和闪烁。它是潜空间正则项，无法直接衡量角色身份。验证集使用同一正则项选取训练步，测试集只报告未加权的预测误差。

生成后在 Realizer 环境运行下面的命令。第一段视频必须是未启用精修的基线。保持首帧、提示词、模型、种子、时长和帧率相同。需要已安装的 SFace 和人脸检测模型。

```bash
python -m realizer.film_identity_loss --reference actor.jpg --reference first.png base.mkv candidate-a.mkv candidate-b.mkv
```

同帧比较时只检测一次。每份参考图的身份损失取 1 减去相似度加权和，中位数占 50%，低十分位数、最弱连续半秒均值各占 25%。按相对基线退化最多的参考图计算损失差，负值表示对所有参考图均有改善。候选须在检测帧数、配对相似度变化中位数、低十分位数和清晰度上均无退化。匹配不足一半、少于 12 帧或缺少连续半秒时保留基线。以上是实验筛选标准，SFace 分数不参与反向传播。另用未参与选择的种子和场景复核。

#### 直接对解码后的人脸特征求梯度

可选第二阶段直接通过冻结的 H3 VAE 和 SFace 训练 face 精修头。使用同一演员的参考照，所有条目沿用同一份清单、原视频、预处理和缓存。请勿将不同角色混入同一训练清单。视频中需要单张可辨认的脸。对齐网格绑定视频路径及起始帧，修改内容后应重新提取。

在本地配备 PyTorch、OpenCV、ONNX、MediaPipe 和 safetensors 的环境执行前两条命令。转换器只接受与 Realizer 评分器相同的 OpenCV SFace 2021dec 模型，检查特征一致性及输入梯度。训练端使用自己转换的模型文件和已有的 face 头。权重、参考向量和对齐网格留在私有实验目录。

```bash
python engine/export_h3_sface.py data/models/sface.onnx sface.pt
python -m realizer.film_identity_grid clips.json actor.jpg aligned.safetensors
python engine/train_h3_identity.py clips.json sface.pt aligned.safetensors face.safetensors fine.safetensors --identity-weight 0.5 --lr 0.00015 --steps 48
```

训练使用 H3 的 1×2×2 分块和 320×192、22 帧缓存。根据干净潜变量、速度误差以及 t=0.5 或 0.75 重建预测帧。用原片的固定对齐网格采样，避免对检测器求梯度。身份损失由逐帧余弦距离均值的 75% 和最差四分之一帧均值的 25% 组成。总损失另含速度误差和权重 12 的漂移正则项。日志中的三列依次为总损失、身份损失和速度误差。不同身份权重下的总损失不能直接横向比较。

只在验证集总损失和身份损失同时降低时更新检查点。测试集使用缓存特征，不能代替完整的去噪生成。上线前再用上节的双参考评估检查新种子和新镜头，保留未启用精修的对照。

#### 2026-12-28 小样本复验

在两个训练片段上从漂移权重 12 的 rank 16 头继续训练，另用各一个片段验证和测试。两套配置同时改变了学习率和步数，不能单独归因于身份权重。下表是同一火车窗口镜头的角色照 SFace 中位数。对照使用 H3 FL2VA 的 PyTorch 推理路径，插入与服务相同的精修函数，分辨率 384×224，每段 124 帧、24 步。统计只用四版都检测到脸的帧。

| 种子 | 匹配帧 | 基线 | 仅漂移约束 | 身份 0.1、学习率 0.00005、16 步 | 身份 0.5、学习率 0.00015、48 步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1951 | 68 | 0.5220 | 0.5329 | 0.5111 | 0.5160 |
| 1952 | 124 | 0.5172 | 0.4841 | 0.5197 | 0.5058 |

强配置在角色照最弱连续半秒上分别由 0.4602 升至 0.4724、0.3018 升至 0.3060，但两次的清晰度和角色照中位数均下降。两组均保留基线。训练和评分都使用 SFace，后续需要独立识别器或盲评验证。

#### CREMA-D 单演员扩展实验

按 [CREMA-D 官方说明](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc) 保留来源、版本和 ODbL / DbCL 许可信息。以下流程仅用于本地研究，视频、身份向量、对齐网格及权重均不随代码发布。

将单个演员的 VideoFlash 文件转换为 24 fps 静音 FFV1，保留文件名主体，放入演员编号对应的目录。准备脚本单独保留 DFA 中性片段作为参考，其他视频各取正中 22 帧，至少 18 帧人脸对齐成功才保留。按台词将 ITS、IWW 留作验证，TIE、WSI 留作测试。使用新目录准备素材，避免旧特征缓存与更新后的清单混用。

```bash
repo="$PWD"
actor=1005
root="$repo/data/h3lab/roles"
mkdir -p "$root/$actor"
for src in "$root"/VideoFlash/"${actor}"_*.flv; do
    file=$(basename "$src" .flv)
    ffmpeg -n -i "$src" -map 0:v:0 -an -vf fps=24 -c:v ffv1 "$root/$actor/$file.mkv"
done
python -m realizer.film_crema "$root" "$actor"
cd "$root/$actor"
python "$repo/engine/train_h3_refiner.py" face clips.json drift.safetensors --extract-root /models/MiniMax-H3 --face-drift 12 --steps 80
python "$repo/engine/train_h3_identity.py" clips.json ../sface.pt aligned.safetensors drift.safetensors identity.safetensors --identity-weight 0.5 --lr 0.00015 --steps 114 --validate-every 57
```

最后一条命令需要事先用 export_h3_sface.py 转换编码器并保存到上一级目录。每轮按固定种子打乱训练样本，两轮分别使用 t=0.5 和 0.75。1005 号演员的 57 段训练、12 段验证、12 段测试素材共 1782 个有效帧。第一阶段留出集速度预测均方误差从 0.27064 降至 0.23327。第二阶段使用其中两个时间点，通过解码器计算的留出集身份损失从 0.51518 降至 0.45949。同一阶段的速度预测误差从 0.25681 略升至 0.25698。

对照生成采用首帧参考、固定机位、轻微转头与微笑，无对白。种子为 3101 和 3102，分辨率 384×224，24 步，124 帧。分别以参考图和 TIE 中性片段第 34 帧（从 0 起算）复核，三版仅使用共同检测到脸的帧。

六条无声视频均检测到 124 帧人脸。以未用于训练的 TIE 中性帧为参考，SFace 相似度中位数如下。

| 种子 | 基线 | 仅漂移约束 | 身份微调 | 基线 → 身份微调的第 10 百分位数 | 基线 → 身份微调的清晰度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3101 | 0.5078 | 0.5123 | 0.5030 | 0.4454 → 0.4658 | 114.59 → 119.28 |
| 3102 | 0.5750 | 0.5647 | 0.5636 | 0.4796 → 0.4931 | 100.79 → 104.19 |

两条身份微调视频的低十分位数和清晰度均提高，但相似度中位数均下降。3101 的最弱连续半秒相似度由 0.4397 降至 0.4179，3102 由 0.4685 升至 0.4795。按双参考规则保留基线。该实验只覆盖一位演员和一种机位，训练和评分共享 SFace，尚未验证跨场景或口型同步表现。

#### DiT 中间层的角色参考特征

在 FL2VA 的第 24、36、44 个 block（编号从 0 开始）读取人脸参考特征。每种表情只取清单中第一条训练片段，在 t=1 时提取该层的干净视频特征。按人脸框中有效 token 的重心分为四个区域，分别跨帧加权平均。每层有 4 个或 24 个固定向量。目标人脸 token 通过秩 32 的交叉注意力读取这些向量，残差按人脸框内权重写回，参考帧和音频不直接注入。旧版角色权重仍可读。

同一演员目录、两张空闲的 6000D 和上文对齐网格可用于以下训练。训练进程将 DiT 放在第一张卡，VAE 和 SFace 放在第二张卡。缓存按片段、起始帧、提示词和模型路径检查，路径相同但更换模型权重时应另建缓存。缓存和检查点都包含角色特征，请保留在私有实验目录。

```bash
python "$repo/engine/train_h3_reference.py" clips.json aligned.safetensors ../sface.pt mid-cache bank.safetensors
python "$repo/engine/train_h3_reference.py" clips.json aligned.safetensors ../sface.pt mid-cache single.safetensors --single-reference
```

训练时冻结主模型，使用面部加权速度误差与解码后身份损失。两版都训练一轮，采用相同种子和学习率。仅当验证集总损失及身份损失均下降时导出。推理时在独立引擎设置 H3_ACTOR_MEMORY 为对应文件并传入 actor_region，strength 控制残差强度。不要同时启用输出精修头进行这项对照。

1005 号演员的中间层实验采用相同的 57 段训练、12 段验证、12 段测试。单参考版本只取中性表情，六参考版本包含全部六种表情，全部来自训练集。两版在 t=0.5 上的测试身份损失分别为 0.59997 和 0.59891，基线为 0.66326。与前一节测试时间点和噪声采样不同，只在同一实验内部比较。

对照设置沿用 384×224、24 步、124 帧和相同提示词。首帧使用保留的中性表情图，目标框为 [0.33, 0.03, 0.68, 0.68]。输出仍以 TIE 中性片段第 34 帧作独立参考。以下各项依次为相似度中位数、最低连续半秒相似度均值、清晰度中位数。

| 种子 | 原始模型 | 单表情 1.0 | 六表情 1.0 | 六表情 0.25 |
|---|---|---|---|---|
| 3101 | 0.5078 / 0.4397 / 114.59 | 0.5056 / 0.3700 / 146.40 | 0.5032 / 0.3521 / 148.52 | 0.5070 / 0.4591 / 119.25 |
| 3102 | 0.5750 / 0.4685 / 100.79 | 0.5844 / 0.4875 / 118.14 | 0.5755 / 0.4989 / 120.37 | 0.5719 / 0.4857 / 106.73 |

完整强度在 3101 的脸上出现额外粗糙纹理，导致清晰度指标升高。两次四分之一强度均改善了最低连续半秒表现，但相似度中位数略降。双参考筛选在 3101 选择六表情 0.25，在 3102 选择单表情 1.0。

固定六表情 0.25 后换种子复验，保留相同的演员、首帧、提示词及双参考评分标准。两组均有 124 帧可比。以下相似度仍以未参与训练的 TIE 中性帧为参考。

| 种子 | 身份中位数（基线 → 参考注入） | 最弱半秒（基线 → 参考注入） | 清晰度（基线 → 参考注入） | 双参考筛选 |
|---|---|---|---|---|
| 3103 | 0.4563 → 0.4441 | 0.3981 → 0.3692 | 130.22 → 138.31 | 基线 |
| 3104 | 0.4704 → 0.4845 | 0.3981 → 0.4115 | 99.37 → 108.17 | 六表情 0.25 |

新增种子一胜一负，实验权重不默认启用。测试环境使用单卡 PyTorch DiT 注入，分片路径另以小模型做功能测试，尚未验证生产环境多卡 FP8 画质。

### 动态角色注入实验

加载 v2 六表情参考权重后，可在请求的 `extra_params` 中设置以下字段。省略 `adaptive` 仍按固定强度运行。

```json
{"actor_region":{"box":[0.33,0.03,0.68,0.68],"strength":0.25,"adaptive":true}}
```

在第 24、36、44 层（从 0 开始），对框内每个视频 token 计算它和参考向量的最大余弦相似度，将其限制在 [0, 1] 得到 s。用 4s(1−s) 降低无关区域和高度匹配区域的注入量。再乘以 0.25 + 3t(1−t)，其中 t 取生成视频行的时间步，排除音频和条件帧。每个 token 的残差范数在转换精度前限制为原特征范数的 5%。这只使用局部特征相似度，未显式估计头部姿态。SFace 仅用于解码后评估。

使用相同的 1005 首帧、提示词和种子，每条生成 124 帧，384×224，24 fps。三路均从无损视频逐帧评分。表中相似度基于留出的 TIE 中性帧，筛选同时使用输入首帧和 TIE。

| 种子 | 身份中位数（基线 / 固定 / 动态） | 最弱半秒（基线 / 固定 / 动态） | 双参考筛选 |
|---|---|---|---|
| 3101 | 0.5078 / 0.5070 / 0.5026 | 0.4397 / 0.4591 / 0.4412 | 固定 |
| 3102 | 0.5750 / 0.5719 / 0.5804 | 0.4685 / 0.4857 / 0.4862 | 固定 |
| 3103 | 0.4563 / 0.4441 / 0.4758 | 0.3981 / 0.3692 / 0.4188 | 动态 |
| 3104 | 0.4704 / 0.4845 / 0.4698 | 0.3981 / 0.4115 / 0.4103 | 固定 |

每组 124 帧均可比。动态版的最弱半秒均高于基线，但双参考筛选只在 3103 选中动态版。四组复用了此前测试过的种子，仅覆盖一名演员及一个场景。保留为候选，默认关闭。服务健康接口的 `actor_adaptive` 表示已加载支持此模式的权重。

### 单人近景的脸型复查

在启用 MediaPipe 且已有 `face.task` 的环境中运行。使用同一演员清晰、接近正面的照片。命令逐帧读取视频，HTML 通过相对路径播放原片，移动报告时需一并保留视频。

```bash
python -m realizer.film_face_shape front.png take1.mp4 take2.mp4 --limit 0.12 --html review.html > shape.json
```

项目中可在单人镜头上设置 `"max_face_ratio_error": 0.12`。省略时不运行此检查。使用演员的第一张 portrait 作为基准，确保是正脸。每帧用双颊间距除以额头至下巴距离，取相对基准的绝对偏差。按实际帧率找平均偏差最大的连续半秒，跳过侧脸、多人、小脸和缺失帧，窗口不跨越这些帧。帧号从 0 开始，末帧包含在内。播放时间的右端点为下一帧起点，适用于恒定帧率素材。

超限会使该条候选被拒，问题区间写入评审记录。默认重拍规划器会调整身份提示词，按已有预算重拍整个镜头。帧区间用于定位，不做局部替换。没有可用窗口或正脸覆盖不足一半且未发现超限时，标记为证据不足并提示人工复查，不单独触发重拍。默认 CLI 阈值 12% 为实验参数，低头、张嘴、透视变化也会影响结果。该检查不能独立判断人物身份。

1001 号演员测试中，原始样片最差半秒为 112–123 帧，偏差 22.07%。保留原始构图比例并调整起始表情后，3103 为 3.45%。3105 只有 27/124 帧可比，证据不足。

### 单人表演与口型复查

镜头的 `acting_qa` 默认为空。只对单人、未后配音的素材启用。分析需要本地 MediaPipe 和 `face.task`。对白模式另需 PyTorch、SyncNetModel、python_speech_features 和模型目录中的 `syncnet_v2.model`。可用 `REALIZER_MODEL_DIR` 指定模型目录。

```bash
python -m realizer.film_acting_qa --closed-mouth listen.mp4 --dialogue talk.mp4 --html acting.html > acting.json
```

- `closed_mouth` 仅供明确要求闭嘴的镜头。取连续约 0.25 秒的平均上下唇间距与嘴宽之比，最大值超过 12% 时记录问题帧并拒绝该条。默认重拍规划器建议保持双唇轻合并用眼神和面部动作表演。小于 24 像素的嘴部不计入，缺帧断开窗口。可测帧不足 80% 且没有检出超限时保留人工复查。自然张口的笑容也可能超限。
- `dialogue` 适用于单个可见说话人的原声近景。SyncNet 以 40 毫秒为间隔搜索前后 480 毫秒，同时测试将音轨提前和推迟 120 毫秒时能否恢复相对位移。对照稳定才显示估计值，绝对偏移超过 100 毫秒时提示复听。短于 1.6 秒、没有音轨或证据不足时保留人工复查。此项不改音轨，不自动拒绝。估计值无法验证每个音素。
- 页面提供笑容变化最大的约 0.2 秒及前后上下文，半速播放供人判断。表情强度变化本身不触发重拍。HTML 与视频通过相对路径关联。

1001 号演员的 IOM 原声与加 250 毫秒延迟的对照分别估计为 −40 和 +240 毫秒。三句拼接的技术对照为 −80 和 +160 毫秒。拼接素材仅用来检查已知偏移，实际评审使用连续镜头。

### 单人侧面行走复查

在单人镜头上设置 `"profile_walk_qa": true`，或使用以下本地命令。需要 OpenCV、MediaPipe 和模型目录中的 `pose.task`。页面通过相对路径播放原片。

```bash
python -m realizer.film_motion_qa --track right --html motion.html walk.mp4 > motion.json
```

适用范围为恒定帧率、静态背景、单个演员全身可见的连续侧面行走。默认关闭，启用后写入候选的 `profile_walk_qa` 和警告，不自动淘汰或消耗重拍次数。横移方向取自镜头的 track 路径和 travel_m 符号。其他路径只测相对变化。

- 用双脚踝前后交替估算步频。标出短于 0.18 秒、长于 1.25 秒，或偏离该镜头步间隔中位数范围（0.5–1.7 倍）的区间。全画面灰度平均绝对帧差连续约四分之一秒低于 0.65 时，提示可能停帧。
- 排除上一帧演员所在的竖向区域，用稀疏光流估算背景位移。可靠帧间变换覆盖至少 80% 才判断方向与突跳。单步归一化位移与中位位移的差值超过 0.035 时提示突跳。帧差明显升高且跟踪中断时单列为失去跟踪，不能据此认定相机移动。
- 脚跟或脚尖到下边界的估计距离连续约四分之一秒低于画高 2% 时提示贴边。不可见时不补值。机位透视、遮挡、切镜或刻意的步态变化均可能影响判断。未检出异常不代表已经验证了脚底接触、道具年代或整体表演质量。

### Gemini 电影镜头复查

独立命令会将所选短片的静音预览和场景说明发送到 Google Gemini，可能产生 API 费用。先在本地环境设置 `GEMINI_API_KEY`，默认模型为 `gemini-4-neon`，可通过 `GEMINI_MODEL` 覆盖。每个文件须为不超过 30 秒的本地镜头。预览使用 8 fps，最长边不超过 960 像素，单个预览最多 12 MB。

```bash
python -m realizer.film_gemini original.mp4 cut.mp4 \
  --brief '1949年北京，单人侧面全身跟拍' --html review.html > review.json
```

在 `python -m realizer.film` 制作命令中显式加入 `--gemini-movie-check` 可逐条评审通过技术检查的新候选。默认关闭。已完成且直接复用的镜头可用独立命令补查。每条候选的 `gemini_movie` 字段记录模型、时段、证据与建议。模型意见只供复核，不执行返回的指令，不自动拒片、重拍或修改提示词。接口错误与无效回复记录为 `unverified`。复查具体道具的历史年代仍需查证。

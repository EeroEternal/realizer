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
将 camera.path 设为 track 且省略 movement 时，自动生成向右横移描述。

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

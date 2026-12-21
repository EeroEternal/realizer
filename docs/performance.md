# 表演分析与对白混音

## 逐帧查看单人镜头

用固定帧率的单人近景，尽量避开剪辑点。先下载 MediaPipe Face Landmarker 模型，核对文件后即可在本机 CPU 上分析。模型与视频放在 data 目录，不随项目代码发布。

```bash
mkdir -p data/models
curl -fLsS https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task -o data/models/face.task
echo '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  data/models/face.task' | sha256sum -c -
uv run --extra performance realizer-performance data/shot.mp4 --model data/models/face.task --out data/motion.json
```

输出文件须为新文件。samples 数组从第 0 帧开始，秒数等于帧号除以 fps。只统计检测到一张脸的帧，缺失帧保留空对象。single_face_frames 记录有效帧数。遇到镜头切换或人物轮换时，请分镜运行，工具不会判断演员身份。

| 字段 | 含义 |
| --- | --- |
| blink | 双眼闭合信号的平均值 |
| smile | 两侧嘴角微笑信号的平均值 |
| gaze_x | 双眼水平转动信号的相对差。闭眼信号较强时留空 |
| brow | 内眉抬起信号 |
| jaw | 下颌张开信号 |

motion 汇总各信号的极值、峰值时间和约 0.2 秒窗口内绝对变化最大的一段。delta 保留变化方向。数据适合定位回看片段，受光照、面部遮挡和头部姿态影响，不能直接推断情绪、视线落点或演员的真实意图。

## 对白混音

项目顶层可按需启用以下字段。音轨路径相对于项目文件解析。

```json
{
  "duck_music": true,
  "export_dialogue": true,
  "tracks": [
    {"kind": "music", "file": "score.wav", "gain_db": -10},
    {"kind": "dialogue", "file": "line.wav", "start_s": 1.0, "pan": -0.25}
  ]
}
```

- pan 范围为 −1 至 1，负值衰减右声道，正值衰减左声道，默认 0 保留原声像。这是双声道平衡控制。
- duck_music 默认关闭。开启后，外部 dialogue 音轨与角色台词共同控制 music 和 ambience 的压缩。起效时间 15 毫秒，释放时间 350 毫秒。原片声音、拟音和效果声保持独立。timeline.duck_music_applied 记录是否满足启用条件。
- export_dialogue 默认关闭。开启并提供了对白音轨时，会在成片旁生成 48 kHz 双声道浮点 dialogue.wav，保留混音中的增益、声道位置、起始静音和结尾补齐。timeline.dialogue_stem 记录文件名。原视频自带的人声不会自动分离。

## 估算口型偏移

单镜头项目可直接使用成片和对白分轨。多镜头项目先按 timeline.cuts 同时裁切视频和对白，确保二者起点一致。不要使用含配乐和音效的混合音轨。多人同时说话、画外音、唱歌和含有大量停顿的片段需要人工复核。

```bash
uv run --extra performance realizer-performance data/run/master.mp4 --model data/models/face.task --dialogue data/run/dialogue.wav --out data/run/performance.json
```

工具在前后各半秒内搜索下颌张开程度与对白响度变化的相关峰。audio_lag_ms 为正表示声音较晚，负值表示声音较早，分辨率约为一帧。绝对偏差超过 100 毫秒时返回 check_offset，否则为 near_zero。没有传入对白时返回 no_dialogue。对白过短、嘴部动作不足、缺失太多或相关峰不明确时返回 inconclusive。即使相关性很高，也不能证明每个音素匹配。程序不会自动移动音轨或淘汰候选。

《末班渡轮》第二镜实测覆盖 124 帧，嘴角信号在第 4.333 秒达到峰值。该镜头没有明确说话动作，配入无关对白后返回 inconclusive。用已知延迟的模拟嘴部动作验证了提前、同步和滞后三种情形，尚未用带人工同步标注的真人对白评估误差。

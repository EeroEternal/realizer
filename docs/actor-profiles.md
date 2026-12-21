# 跨项目复用数字演员

`realizer-cast` 在 CPU 上从已剪好的影片中挑选角色参考图。导出依赖 OpenCV 和 YuNet 模型。已有档案可以直接用 Film Studio 读取，无需再次安装检测器。

## 导出

将同一次制作的 `report.json` 与 `master.mp4` 放在同一目录。从服务器下载的成片也可以使用，原始候选路径可以失效。以下命令假定影片目录是 `data/closeup`，角色名为 Lin。

```bash
mkdir -p data/models
curl -fLsS https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -o data/models/yunet.onnx
echo '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  data/models/yunet.onnx' | sha256sum -c -
uv run --extra cast realizer-cast data/closeup/report.json --actor Lin --model data/models/yunet.onnx --out data/cast/lin
```

命令检查影片尺寸、帧率、总帧数与剪辑时间线。请自行确保成片和报告来自同一次制作，同规格的另一部影片也可能通过这些检查。输出目录须为新目录。模型已下载且依赖已安装后可用 `uv run --offline --extra cast` 离线运行。

每个入选的单人镜头最多抽取六帧。工具排除检测不到人脸、多张脸、人脸太小、明显越界、过暗、过亮或细节不足的画面。它将鼻尖相对双眼中心的位置用于粗略估算面部朝向，为每种朝向保留一张细节较清楚的全幅图。这个步骤不会核实角色身份，也不测量眼神方向。请先查看导出的图片，尤其是可能有路人、遮挡或镜中倒影的镜头。

- `actor.json` 保存外观、服装描述和相对图片路径。复制整个目录即可迁移档案。
- `samples.json` 记录每张图来自哪个镜头和候选。镜头号从 1 开始，成片帧号从 0 开始。detection 是人脸检测置信度，detail 是人脸区域缩放后拉普拉斯响应的方差。
- `front.jpg`、`screen_left.jpg`、`screen_right.jpg` 分别对应正面、朝画面左侧和朝画面右侧。只有实际检测到的角度才会输出。没有可用参考图时命令会报错。

## 新项目

将以下内容保存为 `data/next.json`。项目里的 profile 路径相对项目 JSON 解析，档案里的图片相对档案本身解析。

```json
{
  "title": "Ferry return",
  "actors": {
    "Lin": {"profile": "cast/lin/actor.json", "primary_view": "front"}
  },
  "shots": [
    {
      "prompt": "Lin notices a familiar face and smiles.",
      "cast": {"Lin": {}},
      "portrait_of": "Lin",
      "min_identity": 80,
      "takes": 2,
      "retakes": 1
    }
  ]
}
```

配置好 FastH3 和[本地视觉评审](local-vision.md)后，可运行以下命令生成新镜头。

```bash
uv run --extra studio realizer-film data/next.json --provider omni --local-vision --out data/next-run
```

`primary_view` 决定首选参考图。省略时优先选正面，其次选档案中的第一张。显式指定缺失角度会报错。项目可以重写 appearance 或 costume，台词另行指定。profile 与 portraits 只能选一种。

`portrait_of` 将首选图片作为生成首帧，画面会包含原镜头的布景和衣服。切换场景或换装时可省略该字段，保留多角度视觉评审。启用视觉评审会把档案中的所有参考图发送到所选视觉服务。关闭视觉评审时也要省略 min_identity。

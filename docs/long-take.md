# 用同一张风格母版规划连续长镜头

输入一份普通 Film Studio 项目，每个 shot 描述一段动作、相机和时长。先在同一场景里排好走位，再让规划器把 N 段编译成 N+1 张共享锚点。示例中三段各 5 秒，锚点位于第 0、5、10、15 秒。第 5 秒的图只生成一次，同时作为第一段的尾帧、第二段的首帧。

## 离线走通流程

安装项目的 studio 依赖，准备 Bob 和一张自己选定的风格母版。下面的命令均从仓库根目录运行，每次使用新的输出目录。

```bash
python -m pip install -e '.[studio]'
python -m realizer.film examples/long-take.json --bob --previs-only --out data/previs
python -m realizer.film_long_take examples/long-take.json \
  --previs data/previs --style path/to/style.jpg --preview --out data/proof
python -m realizer.film data/proof/project.json --provider omni --dry-run --out data/check
python -m realizer.film data/proof/project.json --provider mock --out data/mock
```

安装后也可用 `realizer-long-take` 调用规划器。`--preview` 只应用母版的平均色偏，便于检查构图、时长和文件衔接。mock 只验证合片流程。两者都不能评价写实度。

- `--previs` 读取 Bob 或 Blender 预演目录的 `shot-001/start.png` 和各段 `end.png`。相邻预演尾、首帧必须同尺寸。缩至 64×36 后任一 RGB 通道平均绝对差超过 3（满分 255）会中止。该检查可能受曝光变化影响，也可能漏掉小物体错位。
- 也可改用 `--frames k0.png k1.png k2.png k3.png`，按顺序提供已确认的边界构图。所有构图必须同尺寸。此模式无需 Bob，不检查相邻段的预演接缝。
- 规划器替换 `continue_previous` 和 `use_previs`。输入不能已有首尾帧、导入视频、肖像起帧、场景续接或 Ref2VA 参考图。保留演员、台词、后期、候选数等原项目配置。其他原项目媒体仍引用本机文件。

## 双图重绘

先配置能接受两张图片的编辑服务。如需鉴权，通过环境变量 `REALIZER_STYLE_API_KEY` 提供 Bearer 令牌。仅向可信端点发送图片和剧本文字。下面的命令会向指定服务提交四次编辑请求，可能计费。

```bash
python -m realizer.film_long_take examples/long-take.json \
  --previs data/previs --style path/to/style.jpg \
  --edit-url "$EDIT_URL" --model "$EDIT_MODEL" --out data/painted
python -m realizer.film data/painted/project.json --provider omni --dry-run --out data/painted-check
```

接口使用 multipart POST，字段为 `model`、`prompt` 和两个同名的 `image[]`。第一张 PNG 定构图，第二张 PNG 定光照材质。内部锚点的提示词包含前段结束和后段开始的动作。响应须在 `data[0].b64_json` 返回图像。服务端需按构图比例输出，同宽高比会缩放到预演尺寸，不同比例会报错。失败不会自动重发，已生成的图片保留，重新运行会重新提交所有帧。

检查 `timeline.json` 的秒数、构图来源和提示词，逐张确认 `anchor-*.png` 后再将 `project.json` 交给已配置的 FastH3 FL2VA 服务。规划器消除了段间对实拍末帧的等待依赖，现有 Film 执行器仍按顺序拍摄。共享条件图不能保证模型输出逐像素相同或接缝速度一致。时间表使用剧本时长，实际编码帧数和后期变速可能改变成片时间。

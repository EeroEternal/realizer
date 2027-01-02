# 用同一张风格母版规划连续长镜头

输入一份普通 Film Studio 项目，每个 shot 描述一段动作、相机和时长。先在同一场景里排好走位，再让规划器把 N 段编译成 N+1 张共享锚点。示例中三段各 5 秒，锚点位于第 0、5、10、15 秒。第 5 秒的图只生成一次，同时作为第一段的尾帧、第二段的首帧。

## 离线走通流程

安装项目的 studio 依赖，准备 Bob 和一张自己选定的风格母版。下面的命令均从仓库根目录运行，每次使用新的输出目录。

```bash
python -m pip install -e '.[studio,cast]'
python -m realizer.film examples/long-take.json --bob --previs-only --out data/previs
python -m realizer.film_long_take examples/long-take.json \
  --previs data/previs --style path/to/style.jpg --preview --out data/proof
python -m realizer.film data/proof/project.json --provider omni --dry-run --out data/check
python -m realizer.film data/proof/project.json --provider mock --out data/mock
```

安装后也可用 `realizer-long-take` 调用规划器。`--preview` 只应用母版的平均色偏，便于检查构图、时长和文件衔接。mock 只验证合片流程。两者都不能评价写实度。

- `--previs` 读取 Bob 或 Blender 预演目录的 `shot-001/start.png` 和各段 `end.png`。相邻预演尾、首帧必须同尺寸。缩至 64×36 后任一 RGB 通道平均绝对差超过 3（满分 255）会中止。该检查可能受曝光变化影响，也可能漏掉小物体错位。
- 也可改用 `--frames k0.png k1.png k2.png k3.png`，按顺序提供已确认的边界构图。所有构图必须同尺寸。此模式无需 Bob，不检查相邻段的预演接缝。
- `--actor-sheet actor_turnaround.png` 可将角色多视角人像/服装设定图与风格母版等高拼合为统一参考板，避免仅凭无五官白模重绘时产生跨段人脸与服装漂移。
- `--chain-first` 先由 `[K0, style]` 生成首张写实锚点 `anchor-000.png`，再将 `anchor-000.png` 作为后续锚点 `1..N` 的现场光照与角色身份参考，在标准双图接口上锁死整条长镜头的材质与五官。
- 规划器替换 `continue_previous` 和 `use_previs`，为每段自动补齐 `Picture 1 / Picture 2` 首尾时间对齐说明，并对第 `2..N` 段默认开启 `check_color_continuity`。输入不能已有首尾帧、导入视频、肖像起帧、场景续接或 Ref2VA 参考图。保留演员、台词、后期、候选数等原项目配置。

## 双图重绘

先配置能接受两张图片的编辑服务。如需鉴权，通过环境变量 `REALIZER_STYLE_API_KEY` 提供 Bearer 令牌。仅向可信端点发送图片和剧本文字。下面的命令会向指定服务提交四次编辑请求，可能计费。

```bash
python -m realizer.film_long_take examples/long-take.json \
  --previs data/previs --style path/to/style.jpg \
  --actor-sheet path/to/actor_sheet.png --chain-first \
  --edit-url "$EDIT_URL" --model "$EDIT_MODEL" --out data/painted
python -m realizer.film data/painted/project.json --provider omni --dry-run --out data/painted-check
```

接口使用 multipart POST，字段为 `model`、`prompt` 和两个同名的 `image[]`。第一张 PNG 定构图，第二张 PNG 定光照材质（或拼合角色参考板）。内部锚点的提示词提取该边界时刻的相机焦段、三维机位与角色瞬时坐标，避免把前后两段全量位移拼入单帧导致重影。响应须在 `data[0].b64_json` 返回图像。服务端需按构图比例输出，同宽高比会缩放到预演尺寸，不同比例会报错。失败不会自动重发，已生成的图片保留，重新运行会重新提交所有帧。

## 长镜头自动筛片、事件时间对齐与共享锚点去重拼接

实拍得到各段视频后，使用 `realizer-long-take-qa`（`realizer.film_long_take_qa`）检查段内隐藏跳切（HSV Bhattacharyya 距离）、静止顿挫（Freeze Spans）、光流突变（Optical-Flow Jump）、色彩漂移以及段间像素接缝（Seam PSNR）和边界速度连续性（Boundary Velocity Jump），并在不插帧的前提下裁除第 `2..N` 段重复的首帧共享锚点：

```bash
realizer-long-take-qa seg1.mp4 seg2.mp4 seg3.mp4 \
  --out stitched_15s.mp4 --report long_take_qa.json
```

若某段内部事件（如与推车交会、到达落点）相对三维预演提前或滞后，可通过 `--events-json` 传入各段单调时间锚点（如 `[[{"target_frame": 115, "observed_frame": 106}], [{"target_frame": 63, "observed_frame": 61}], []]`），在不产生插帧重影的前提下对齐事件时刻并消除尾帧提前到达引起的末端驻留。

## 15 秒（3×5s, `1344×768`）FastH3 FL2VA Base 三组真机对照实测

在同一 15 秒战壕运送双道具交会场景（`1344×768`，`24 fps`，`24 steps`，`8×RTX 6000D` + `5090` 预演节点）对比三组方案：

| 方案 | 3 Worker 关键路径耗时 | 累计色彩漂移 (Lab ↓) | 人脸检出率 / 中位拉普拉斯锐度 (↑) | SFace P10 身份下限 (↑) | 第 2 段提箱交会 IoU (↑) | 交会帧时刻误差 (`target=63`, ↓) |
|---|---:|---:|---:|---:|---:|---:|
| **A. 串行末帧续拍 (`I2VA`)** | `398.2 s` | `84.22` | `99.2%` / `178.5` | `0.0217` | `0.0000` (漂移丢失) | 未发生交会 (`null`) |
| **B. 风格母版 + 4 共享锚点 (`PR #69`)** | **`139.9 s`** | `13.12` (`-84.4%`) | **`100%`** / `767.4` (`4.30×`) | `0.1059` (`4.88×`) | `0.1245` | `-10 帧` (`-417 ms`) |
| **C. B + `1344×768` `Bob` 纯道具几何引导 (`actor_scale=0`)** | **`139.9 s`** | **`12.98` (`-84.6%`)** | **`100%`** / **`781.7` (`4.38×`)** | **`0.1086` (`5.00×`)** | **`0.2825` (`+127%`)** | **`-2 帧` (`-83 ms`)** |

实测结论：
1. **共享风格锚点（B/C vs A）**：将 15 秒累计色彩/环境漂移降低 **`84.6%`**，避免串行解码重编码导致的人脸锐度衰减（锐度提升 **`4.38×`**、`SFace` P10 下限提升 **`5.0×`**），并将多机并行关键路径耗时缩短 **`2.85×`**。
2. **融合 `1344×768` `actor_scale=0.0` `Bob` 几何引导（C vs B）**：在完全不损失人脸清晰度（`781.7` vs `767.4`）的前提下，将段内双道具交会空间重叠度（`case.crossing_iou`）提升 **`127%`**，并将交会时刻误差从 `-10` 帧收敛至 **`-2` 帧（`83 ms`）**。

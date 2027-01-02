# 从实拍测量到 FastH3 几何引导

[Issue #70](https://github.com/EeroEternal/realizer/issues/70) · [DroneToBlender](https://github.com/pradeepxkapoor/DroneToBlender/tree/e1d6280) · [测量格式](https://github.com/pradeepxkapoor/DroneToBlender/blob/e1d6280/docs/reconstruction.md)

输入已有的相机解和点云。CPU 可以生成可复用的场景目录、建筑体块、去畸变参考片、投影轨迹、深度和几何引导片。FastH3 的 VAE 编码及视频生成另需 GPU。场景目录独立于交互会话的 WorldState。

## 赤柱复现

在上游仓库按其说明准备 Python 环境，执行 `python work/solve/run.py check`、`python pipeline.py restore`。若要提取实拍参考片，再执行 `python work/solve/run.py fetch --only video`。下列命令在 Realizer 根目录运行，要求有带 libx264 的 FFmpeg。为避免覆盖，请为每次导出使用新目录。

```bash
python -m pip install -e '.[cast]'
D=/path/to/DroneToBlender
realizer-capture import "$D" data/stanley --dense "$D/work/solve/mvs_cloud.npz"
realizer-capture layout data/stanley data/stanley/buildings.obj
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley data/guide --start 360
realizer-capture reference data/stanley "$D/work/source/stanley.webm" data/ref --start 360
python -m realizer.film_camera_eval data/ref/reference.mp4 --projection-manifest data/guide/manifest.json
```

其他地点先在上游用 `python work/solve/run.py clip myshot.mp4 --out my_survey --stride 12` 求解，再运行 `realizer-capture import /path/to/my_survey data/my-world`。需要 clip.json、poses.json 和 cloud.npz。保留任意尺度，不会假设单位是米。可直接对原片运行 reference。一般 clip 输出只有稀疏点，guide 还需要导入同一坐标系的稠密 NPZ，含 xyz[N,3]、rgb[N,3]（uint8）、confidence[N]（0 到 1）、support[N]（正整数）。导入器不执行 COLMAP，也不读取原始 COLMAP 二进制文件或推断点云是否对齐。

## 数据约定

- world.json 记录固定 SIMPLE_RADIAL 内参、原始帧号、相机中心 C、旋转 R、尺度和来源。相机朝前为正 Z，世界点投影前变换为 R(X−C)。赤柱尺度来自假设长 40 米的球场。cloud.npz 保留误差与观测数，mvs_cloud.npz 保留融合质量和样本数。support 与独立相机数可能不同。
- 赤柱的 126 个建筑体块来自上游 footprints.json。修改 world.json 中某个对象的 corner、size 或 yaw_rad 后再导出 layout 可得到独立命名的 Z 向上 OBJ。保留拟合残差，不把它解释为概率。体块编辑不会修改点云，guide 仍表达原场景。
- --start 是从 0 开始的源帧号，默认取首个标定位姿。输出 640×384、24 fps、124 帧。按真实采样间隔线性插值位置，用相对旋转向量沿最短弧插值方向。超出标定区间即拒绝。实拍像素取最近源帧，保留原始时标并校正径向畸变。2048×1080 的标定画幅居中裁成 1800×1080 再缩放。geometry.json 中的 K 和 world_to_camera 保留完整横滚和主点。旧接口仅用 poses 的朝向与 lens_mm 时会丢失横滚。
- guide.mp4 用最近深度决定每像素可见点。仅预览 RGB 允许向外填补 4 像素，更大孔洞显示灰色。37 个 sample-*.npz 保存光轴深度、点 ID、置信度，缺测值分别为 0、−1、0。首帧与目标帧须看见相同点 ID，每个 8×8 首帧区域最多选一个纹理清晰、置信度高的点。清单包含 36 组轨迹和 37×12×20 的置信度网格，每个单元为 32×32 像素的均值，包含缺测零值。对应点坐标按像素中心归一化。
- 使用 **reference 输出**的 frame001.png、frame124.png 作为 FL2VA 或 [长镜头规划器](https://github.com/EeroEternal/realizer/pull/69) 的参考素材。guide 同名文件用于诊断几何孔洞。相邻片段的开始帧按上一段末时刻计算，勿逐段累加取整误差。赤柱从 360 开始，结束时刻为 488.125，最近源帧为 488。

## 连续镜头

三段连续 124 帧镜头共享两个边界，实际取 370 帧。实测与 #69 的 `--preview` 和 Omni dry-run 联调通过，未拍摄这组三段长镜头。以下第二步需要包含 #69 的版本。

```bash
realizer-capture reference data/stanley "$D/work/source/stanley.webm" data/continuous --start 300 --segments 3
python -m realizer.film_long_take examples/stanley-long-take.json \
  --frames data/continuous/frame*.png --style data/continuous/frame124.png --preview --out data/planned
python -m realizer.film data/planned/project.json --provider omni --dry-run --out data/check-plan
```

reference.json 记录四个边界 300、428.125、556.25、684.375。需要多个 guide 时用前三个值分别传给 --start。规划器使用的剧本时长为 15 秒，实际输出需按 24 fps 校正时长和重叠帧。

## 生成与对照

在已配置 MiniMax H3 的环境中执行。普通 Blender 清单不含 geometry_confidence，权重行为保持原样。

```bash
python engine/h3_geometry_guide.py data/guide/manifest.json data/guide/base.safetensors --ignore-confidence
python engine/h3_geometry_guide.py data/guide/manifest.json data/guide/weighted.safetensors
python engine/h3_geometry_guide.py data/guide/manifest.json data/guide/uniform.safetensors --uniform-confidence
```

按 [FastH3 引导流程](FastH3-cinema.md) 为 B、C、D 分别加载对应的 H3_GEOMETRY_GUIDE。每次请求 640×384、24 fps、5 秒、8 步，FL2VA、FP8、Turbo4 LoRA、4 张 RTX 6000D。A 不传 geometry_guide。B、C、D 都使用 `{"strength":0.55,"release":0.58}`。C 将每格原权重乘以测量置信度，包含首个时间格。D 将普通权重整体乘 0.38460544，使总权重等于 C。实验共用同一份 VAE 编码，在进程内切换权重。D 在另一批次加载相同模型运行。固定提示词如下。

> A single continuous aerial drone shot moving smoothly toward the Stanley waterfront in Hong Kong, green hills and apartment buildings above a sandy beach and anchored boats. Clear daylight, realistic scale, no cuts. Silent, no music.

```bash
for seed in 3103 3105 3107; do
  python examples/eval_capture.py data/guide/manifest.json data/ref/reference.mp4 \
    "A$seed.mp4" "B$seed.mp4" "C$seed.mp4" "D$seed.mp4"
done
```

### 2027-01-02 赤柱实测

相机解有 56 个位姿、25,949 个稀疏点、200,471 次观测和 3,300,976 个稠密点。每帧有测量的像素比例为 40.5% 到 59.2%，中位数 48.8%。首版按扫描顺序选点，独立跟踪仅通过 35/36 个时刻。改用首帧角点响应乘测量质量后，引导片自检独立及连续跟踪均通过 36/36，平均中位误差分别为 0.83 和 0.82 px。独立末帧仅 273/2652 点通过，接近 10% 门槛。实拍参考片独立跟踪通过 34/36 个时刻。自检数值不能当作生成质量。

|条件|3103 共同点 px|3105|3107|平均 px|匹配率|有测量区 MAE|缺测区 MAE|
|---|---:|---:|---:|---:|---:|---:|---:|
|A 仅首尾帧|4.65|4.59|6.77|5.33|41.5%|30.52|7.75|
|B 普通几何|2.25|2.07|3.37|2.56|34.1%|22.49|12.24|
|C 置信度加权|3.79|3.22|5.46|4.16|40.7%|26.99|6.65|
|D 等总权重|4.15|4.12|6.23|4.83|40.7%|28.51|7.74|

每个种子单独取四组都成功双向跟踪的点。去除首尾后，35 个内部时刻中分别有 18、19、19 个满足至少 12 点且占可见点 10% 的要求。平均各有效时刻的中位误差。匹配率单独计算每组 35 个时刻的平均比例。像素 MAE 在 35 个时刻逐帧按深度掩码分区，与对齐实拍逐通道比较，范围 0–255。缺测区也包含点云采样空隙，不能直接等同新露区域。

在这个镜头上，B 对共同点的位置控制较好，但可跟踪比例降低，海面出现点云斑块。C 减少了缺测区偏差，仍有几何误差。C 比等总权重的 D 在三个种子上的共同点误差都低。这是单镜头结果，仍需用新机位单独检查遮挡和新露区。尚未做独立语义分割、动态物体建模和盲评。

### 来源

[Stanley Hong Kong Drone 2020](https://commons.wikimedia.org/wiki/File:Stanley_Hong_Kong_Drone_2020.webm)，Bert Brothers，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。DroneToBlender 提供测量、裁剪、分割与重建，Realizer 做去畸变、重采样、体块导出、点云重投影和视频生成对比。分享相关衍生素材时附上以上署名、许可和修改说明。见[上游声明](https://github.com/pradeepxkapoor/DroneToBlender/blob/e1d6280/NOTICE.md)。

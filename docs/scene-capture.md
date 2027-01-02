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

## V5 编辑机位与场景

沿用上文的 data/stanley 和 data/ref，源帧起点均为 360。每条命令在原始测量上应用一个 JSON 文件，输出到新目录。直接修改导出的 OBJ 不会改变点云。用下列编辑文件可同步改变导出的 OBJ、逐帧颜色、深度、可见点和 FastH3 引导清单。

```bash
for name in lower orbit sunset edited; do
  OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "data/v5-$name" \
    --start 360 --edit "examples/capture/$name.json" --background data/ref
done
python -m realizer.film_camera_eval data/v5-orbit/guide.mp4 \
  --projection-manifest data/v5-orbit/manifest.json --temporal
```

### 编辑约定

- 世界坐标以 Z 为上，赤柱示例的距离单位为估计米。对任意尺度的新场景，请先确认尺度和方向。编辑在每次导出时独立应用。输入目录不变。
- `camera.offset` 和可选 `end_offset` 给出世界坐标位移，段内线性插值。`orbit_deg` 绕过 `pivot` 的 Z 轴旋转，支点可为三维坐标或编辑后的建筑名。相机中心与整个朝向基底一起旋转，最后叠加位移。`fixed_source` 锁定起始相机和背景源帧，允许独立环绕。默认为叠加在实拍轨迹上。
- `move` 映射建筑名到位移，`remove` 指定删除列表。两者仅选取原有有向包围盒内的测量点，`margin` 是每侧的额外选区宽度。空选区和多个操作选中同一测量点会报错。选区没有语义分割，可能带走附近树木或留下屋檐，也不会重建原来被挡住的街道。
- `add` 用角点、三个边长、绕 Z 轴的弧度、RGB 颜色和采样间距生成四面墙和屋顶。新体块参与遮挡，具有稳定的点编号。`confidence` 是人为指定的引导权重先验，默认 0.5。比例统计请分开看合成物体和实测点。
- `gain` 是三个颜色通道的倍率。`sun` 按世界坐标投射方向光阴影，方位角自 +X 向 +Y，仰角从水平向上，均用度。正交光空间每个 `cell` 中离光源最近的点遮挡后方超过 `bias` 的点，阴影区乘以 `shadow`。原片已有光照会保留，这个近似没有材质分解、反射或间接光照。
- `--background` 读取时间匹配的 reference 输出目录。原相机下已有几何的轮廓会被排除，减少移动建筑后的残影。缺测像素默认按无限远背景投影。指定 `water_z` 后，向下的视线改与水平水面相交。视野外部分用镜像延拓，剩余空隙在低分辨率补色。该近似可能重复边缘纹理，水面附近仍会有稀疏点斑块。背景和补色均不增加深度、点 ID 或几何置信度。省略此选项可检查灰色空洞。

### 验证与来源追踪

`edit.json` 保留参数。对 sample 文件内非负的 point_id，可在 `provenance.npz` 查原始 source_id 和本次 object_id。合成点的 source_id 为 −1，未编辑的实测点 object_id 为 0。manifest 的 object_ids 给出名字，changed_points 记录被操作的点数。配有背景时，sample 文件的 background 为实拍背景投影掩码，point_id 为 −1 且 background 为假的像素来自补色。visibility 每帧记录原样保留的点、各编辑对象、缺测像素、实拍背景和补色的像素数。背景与补色之和等于缺测数。

赤柱 640×384、124 帧、24 fps 的 CPU 几何预演自检如下。三个覆盖比例按全画幅、全部帧平均。几何包含移动及新增物体。跟踪对比点云自身的投影轨迹，不能据此判断实拍新视角或生成视频的质量。

|变体|几何覆盖|实拍背景|推算补色|连续跟踪有效时刻|平均中位误差|
|---|---:|---:|---:|---:|---:|
|降低 10 米|47.34%|39.01%|13.65%|35/36|未通过|
|绕会所 15°|59.16%|26.77%|14.07%|36/36|0.86 px|
|低角度太阳|49.40%|41.82%|8.78%|36/36|0.81 px|
|移动会所并新增塔楼|49.37%|41.82%|8.81%|36/36|0.81 px|

降低机位的末帧只有 260/2631 个点通过双向跟踪，低于 10% 阈值。环绕支点的理论投影漂移小于 1e-9 px。编辑组移动 14,021 个原始点并新增 79,000 个体块采样点，未改动的原始点覆盖全画幅 48.18%。会所与塔楼各帧可见像素分别至少为 641 和 1,186。四条预演的 148 个采样文件均验证过缺测像素的深度和置信度为零。

V5 变更实拍视角、建筑位置和光照。分享时沿用上文的原片、测量数据署名和修改说明。用于 FL2VA 时需使用与新机位和编辑结果相符的首尾图，直接沿用原实拍首尾帧会与新构图冲突。

## V5 实机对照与近岸水面处理

第一轮使用上述四个变体的预演首尾帧，分别做仅首尾帧和置信度加权几何引导。首尾帧中存在的海面色块在两种模式下都能看到。第二轮用 `examples/capture/*-plate.json` 重新生成引导片及首尾帧。以下选项默认关闭。

- `min_density` 在 13×13 像素邻域计算有效投影占比。示例阈值为 0.25。低于阈值的零散点不参与填色、深度、置信度或轨迹计算。目标画面的移动物体和新增体块受保护。小船、细杆等真实细节也可能被误删。visibility 的 rejected_sparse 记录每帧剔除数量。
- `plate_box` 给出世界坐标下的下界和上界。示例手工选择赤柱近岸范围，从 (−50, −100, −10) 到 (75, 55, 3.5)，将 37,138 个未编辑点交给背景投影处理，需提供时间匹配的 `--background`。该范围只适用于此场景。被选中的船只可能随水面投影运动，不能独立控制。plate_points 记录本次排除的三维点数。
- `add.<name>.floors` 取正值时按物体局部坐标给墙体增加窗格、楼层线及屋顶边缘。点坐标、编号和外轮廓不变。示例为 10 层橙色塔楼，仍是简化体块。OBJ 导出只含体块几何。

### 复现单个镜头

```bash
shot=edited
out=data/plate-$shot
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --edit "examples/capture/$shot-plate.json" --background data/ref
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/weighted.safetensors"
```

将本次导出的 weighted.safetensors 配置为本机 FL2VA 服务的 H3_GEOMETRY_GUIDE 并启动服务。每次换镜头都需加载相应引导文件。健康检查只能确认尺寸，无法确认加载的镜头。下述第一条命令会向显式指定的服务发送两次生成请求。已有同名输出会拒绝运行，失败不自动重发。

```bash
python examples/render_capture_pair.py "$out" "$shot" --url http://127.0.0.1:8003 --seed 3103
python examples/eval_capture_edit.py "$out" "$out/baseline.mp4" "$out/generated.mp4" \
  --orange-object Pier_tower
```

其他镜头可选 lower、orbit 或 sunset，评测时省略 --orange-object。实验使用四张 RTX 6000D、FP8、Turbo4 LoRA、8 步、640×384、24 fps、124 帧。实测用进程内客户端加载各镜头引导，提示词和请求参数与示例脚本一致。每对视频使用同一对首尾帧、同一提示词和种子 3103。引导 strength=0.55，release=0.58。每轮仅一个种子。两轮边界参考也有变化，不能把轮间差异全部归因于段内引导。

独立双向跟踪排除首尾帧，在 35 个内部时刻逐一取两版都能追踪的点。每个时刻至少要有 12 个共同点且达到可见点的 10%。表中误差为有效时刻投影误差中位数的平均值，单位为像素。不同轮次的点集和有效时刻会改变，应在同一行内比较。background_rgb_mae_vs_guide 测量实拍背景投影区和预演的逐通道像素差，不表示真实新机位的准确率。橙色检测用 OpenCV HSV 色相 3–23、饱和度至少 100、亮度至少 90 的最佳重叠连通域，和点 ID 标注的完整塔楼可见轮廓计算 IoU。窗格会改变橙色面积，颜色检测不能验证建筑身份。

### 单种子结果

表中 A 为仅首尾帧，B 为首尾帧加几何引导。匹配率分母为当时可见的引导点数，按 35 个内部时刻平均。后两列仅统计实拍背景投影区，数值越小表示与预演越接近。

|镜头|共同有效时刻|A 误差 px|B 误差 px|A 匹配率|B 匹配率|A 背景 MAE|B 背景 MAE|
|---|---:|---:|---:|---:|---:|---:|---:|
|原版 降低机位|26/35|4.46|3.19|41.2%|40.4%|6.49|5.69|
|原版 环绕|35/35|5.14|3.55|73.0%|73.5%|6.97|6.21|
|原版 夕阳|29/35|5.23|3.96|44.0%|43.3%|6.87|6.14|
|原版 移动与新增建筑|28/35|4.60|3.78|42.4%|41.7%|6.37|5.91|
|修订 降低机位|28/35|3.76|3.00|41.5%|41.3%|6.68|6.11|
|修订 环绕|35/35|5.43|3.66|73.6%|73.3%|8.24|6.92|
|修订 夕阳|29/35|6.06|4.76|45.9%|45.0%|8.66|7.76|
|修订 移动与新增建筑|29/35|5.62|4.39|44.5%|43.6%|8.69|7.67|

两轮中各镜头的 B 均降低了共同点误差。修订版环绕的 35 个内部时刻全部有效，投影误差由 5.43 降至 3.66 px，匹配率由 73.6% 变为 73.3%。降低机位及环绕镜头中段的远海彩色斑块明显减少，近岸船只仍有拖影。修订版没有在所有镜头上降低投影误差，以上参数仅作为可选示例。

修订版塔楼在 35 个采样时刻均检出有重叠的橙色分量。A 与 B 的颜色 IoU 分别为 0.394、0.431，达到 0.5 的时刻只有 3 个和 5 个。最佳连通域外接框和预演物体外接框的平均 IoU 为 0.525、0.558，中心距离中位数为 11.10、8.56 px。窗口和楼层线会割裂色块，不能把颜色外接框直接当作真实建筑轮廓。原版纯色体块的 B 颜色 IoU 为 0.835，中心距离中位数为 4.72 px。此处没有独立标注的实拍新视角真值，不能据此断言建筑细节已正确重建。

本轮保留了原始几何预演及实拍背景的既有署名。生成对照另包含 FastH3 转绘、近岸掩码和程序化建筑立面。分享视频时请附上本页来源和修改说明。

### 写实首尾帧对照

`--anchors` 按时间顺序接收两个已渲染的 Style Anchor。可直接使用 Long Take Planner 的相邻输出。每个文件须为单帧 640×384 PNG。服务仍需预先加载对应镜头的 weighted.safetensors。脚本记录输入文件的 SHA-256，使用独立的 `--out` 保存结果。尺寸校验无法发现视角、建筑位置或楼层数变化。

```bash
python examples/render_capture_pair.py data/plate-edited edited \
  --anchors data/style/anchor-000.png data/style/anchor-001.png \
  --out data/real-edited --url http://127.0.0.1:8003 --seed 3103
PYTHONPATH=. python examples/eval_capture_edit.py data/plate-edited \
  data/{plate,real}-edited/{baseline,generated}.mp4 --orange-object Pier_tower
```

本次用图像生成工具分别重绘两张边界图。每张提供同一时刻的编辑预演作为塔楼位置参考、实拍作为背景与材质参考，要求保留海湾构图，添加橙色公寓楼、混凝土平台和倒影。缩放至 640×384 后用进程内客户端生成视频。原始首尾图与视频保留在本地。该镜头沿用实拍相机，重绘可能恢复被移动的会所，未验证会所位置。新机位需另行准备视角匹配的参考图。

沿用上一节种子、提示词和引导文件。四版同时评测有 22/35 个共同有效时刻。塔楼中心偏差取全部 35 个内部时刻的中位数。

|首尾图|段内几何引导|共同点误差 px|塔楼中心偏差 px|橙色 IoU|
|---|---|---:|---:|---:|
|预演|关|5.45|11.10|0.394|
|预演|开|4.25|8.56|0.431|
|写实|关|6.22|12.21|0.367|
|写实|开|4.68|10.12|0.392|

只比较写实两版时，共同有效时刻为 26/35，误差从 6.33 降至 4.79 px。重绘首尾图的橙色区域中心偏差分别为 2.24 和 3.50 px。中间帧仍有漂移。写实版减少了近海色块，增加了平台倒影，但窗格数在两端不一致。该单种子实验无法证明楼层细节或几何精度得到改善。

### Object Anchor 实验

对移动或新增的单个物体可选用 `--anchor-object`。下例使用上文的赤柱数据和机位。先生成一次 guide，再分别以不同权重编码。两个服务运行时都要加载各自的 safetensors，保持首尾图、种子和请求参数相同。将两次生成的 guided 视频分别存为 control.mp4 和 s75.mp4。

```bash
out=data/anchor-v2
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --edit examples/capture/edited-plate.json --background data/ref --anchor-object Pier_tower
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/control.safetensors"
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/s75.safetensors" --anchor-strength 0.75
PYTHONPATH=. python examples/eval_capture_edit.py "$out" control.mp4 s75.mp4 \
  --orange-object Pier_tower --anchor-reference data/real-edited/frame001.png
```

- `object-anchor.npz` 的 visible 是按视频顺序排列的 uint8 掩码，1 表示深度测试和稀疏点过滤后仍可见的目标点。manifest 中 object_anchor.boxes_xywh 记录左上角和宽高，以像素为单位，不可见帧为 null。掩码与原先的 124 帧可见像素计数逐帧吻合。开启导出前后 guide.mp4 的 SHA-256 相同。
- 对 37 个采样时刻，coverage 计算每个 32×32 区块中物体的可见面积占比 c。以 `w + (1 - w) * c * strength` 更新几何权重，保持其他区块不变。strength 取 0 到 1，默认 0。区块内的邻近背景也可能受影响。实测复用已编码的 guide 张量，只更新 weights，改变了 8880 个区块中的 214 个。
- `--anchor-reference` 使用共享的 640×384 首帧，取三维首帧可见框内的图像作模板。按各帧可见框大小缩放，在预期位置水平及垂直各 ±42 px 内找归一化互相关最高的位置。报告 122 个内部帧的位移和相关系数。低相关时也会返回最佳匹配，遮挡、转面和重复窗格都可能产生误差。此指标适合本次平移拉远测试，无法验证建筑身份或窗格数。另保留橙色连通域统计，沙滩可能与楼体连通，产生过大的检测框。

固定上节写实首尾帧、种子 3103，五档共同有效时刻为 22/35。控制组复现了上节加几何引导视频的文件哈希。

|局部强度|共同点误差 px|模板偏差中位数 px|模板偏差 P90 px|相关系数中位数|
|---:|---:|---:|---:|---:|
|0|4.68|5.83|11.18|0.428|
|0.25|4.95|5.00|11.40|0.405|
|0.50|4.57|4.47|10.96|0.430|
|0.75|4.35|3.92|10.20|0.407|
|1|4.73|4.47|10.20|0.387|

另一次对照固定首帧，把它和原写实尾帧一起交给图像模型，要求按末帧投影框重绘同一栋塔楼。只通过提示词传入框坐标，未对背景做像素锁定。以下四版同测有 23/35 个共同有效时刻。

|尾帧方案|局部强度|共同点误差 px|模板偏差中位数 px|相关系数中位数|
|---|---:|---:|---:|---:|
|原写实尾帧|0|4.72|5.83|0.428|
|原写实尾帧|0.75|4.37|3.92|0.407|
|共享首帧参考|0|4.95|5.00|0.330|
|共享首帧参考|0.75|4.72|5.00|0.318|

本镜头保留原写实尾帧和 0.75 局部强度作为位置控制候选。其橙色检测框中心偏差中位数从 10.31 变成 10.51 px，和模板跟踪趋势不同。共享参考未稳定窗格行数，也未提高相关系数。上述强度在同一种子上选择并评估，尚无跨场景结论，默认不加权。

### 在三维点上绑定首帧纹理

`--texture` 与 `--anchor-object` 配合使用，当前只支持 `add` 的建筑。首次烘焙时传入与当前第一帧对齐的 640×384 图像。换机位时传入已烘焙的 texture.npz，即使新相机从不同位置开始也可以复用。以下示例第二条镜头将起始相机沿世界 X 轴偏移 −15 个场景单位，再环绕塔楼 −30°。

```bash
export OPENBLAS_NUM_THREADS=1
realizer-capture guide data/stanley data/texture-final --start 360 \
  --edit examples/capture/edited-plate.json --background data/ref \
  --anchor-object Pier_tower --texture data/real-edited/frame001.png
realizer-capture guide data/stanley data/texture-reuse --start 360 \
  --edit examples/capture/texture-orbit.json --background data/ref \
  --anchor-object Pier_tower --texture data/texture-final/texture.npz
```

首帧投影只接纳面向相机、投影像素由同一建筑同一面占据的表面点。多个点可以共享一个源像素。之后相机移动时，各点携带固定 RGB，未见区域沿用程序材质。输出包含物体内采样偏移 offsets、当前点 ID、原图像素坐标、RGB、原图 SHA-256 和建筑采样坐标摘要。复用时通过 offsets 重新查找点，允许其他物体改变全局编号。采样坐标或顺序改变时拒绝复用。manifest 的 object_anchor.texture.visible_pixels 按帧记录使用参考色的可见像素数。

纹理由参考图直接取色，包含当时的光照，覆盖该点原有的增益与阴影。对齐偏差可能把背景烘焙进边缘，远处窗格存在走样。此功能作用于点云引导，OBJ 仍只导出建筑体块。脚本不会为新机位生成写实的首尾图。

赤柱实验中，79,000 个塔楼采样点有 38,708 个绑定了颜色。原航线拉远时，末帧覆盖可见塔楼像素的 97.65%。从相同位置开始环绕 −30° 时，末帧覆盖 77.87%。两条镜头各 37 个采样时刻的深度、点 ID、置信度和背景掩码全部与对应的程序材质对照一致。首帧角点分数使用 RGB，因此更换材质可能改变轨迹和引导权重。

偏移起点后直接复用 texture.npz，所有绑定数组与源文件一致，新轨迹首末帧纹理覆盖率为 98.75% 和 74.84%。本次环绕仅测试几何预演，视野边缘有缺测和背景填充伪影。

原航线使用相同的写实首尾图、种子 3103 和局部强度 0.75 做三版 FastH3 实测。固定权重组用原版 weights 和新编码的 guide；重新计算组使用新 guide 自带权重，8880 个值中有 1144 个变化。使用原始轨迹评测，三版共 25/35 个有效时刻。控制组与上一轮 0.75 档视频哈希一致。

|引导|共同点误差 px|模板偏差中位数 px|相关系数中位数|
|---|---:|---:|---:|
|程序窗格|4.41|3.92|0.407|
|绑定纹理，固定权重|4.83|4.47|0.417|
|绑定纹理，重新计算权重|4.68|4.47|0.420|

单种子下相关系数略有提高，几何误差增大。首帧绑定只约束引导片，不能保证生成视频保持相同的窗格数。默认仍使用程序窗格。

### 多视角补纹理与抗锯齿

`--texture-view FRAME IMAGE` 可重复指定，FRAME 是当前相机路径从 0 开始的帧号，附加视图可取 1 至 123。每张图须与该帧的投影对齐。先保留主纹理，再按传参顺序只补未绑定的表面点。额外视图同样经过全场景深度测试、稀疏点过滤和朝向检查。重叠处不混合窗格。texture.npz 中 sources 保存各源图的 SHA-256，source_id 标识每个点使用哪张图，source_xy 为该源图内的像素坐标。旧版单源绑定可直接载入。

`--texture-filter` 在每个输出像素内平均属于同一可见面的已绑定采样点颜色。深度测试胜出的点未绑定时保留默认材质。该选项只改变输出颜色，不改写绑定。它会柔化细节，不能消除所有轮廓锯齿。两个选项均默认关闭。

```bash
export OPENBLAS_NUM_THREADS=1
realizer-capture guide data/stanley data/mv-filtered --start 360 \
  --edit examples/capture/texture-multiview.json --background data/ref \
  --anchor-object Pier_tower --texture data/multi-ref/frame001.png \
  --texture-view 123 data/multi-ref/frame124.png --texture-filter
realizer-capture guide data/stanley data/mv-reuse --start 360 \
  --edit examples/capture/texture-orbit.json --background data/ref \
  --anchor-object Pier_tower --texture data/mv-filtered/texture.npz --texture-filter
PYTHONPATH=. python examples/eval_capture_texture.py data/mv-filtered \
  data/texture-spin/guide.mp4 data/mv-raw/guide.mp4 data/mv-filtered/guide.mp4
```

对照的 texture-spin 只用主纹理，mv-raw 增加末帧，mv-filtered 再开启过滤。两张 640×384 参考图均为本地合成图，末帧按 −30° 预演和首帧外观重绘。原片中没有塔楼。保留全部 38,708 个首帧点，补入 15,267 个点。环绕末帧绑定覆盖率从 77.87% 提高到 99.85%，全片平均从 90.66% 提高到 98.93%。更换起点后直接复用，末帧覆盖率从 74.84% 提高到 98.85%。覆盖率只说明可见像素有参考色，无法验证源图对齐或楼层身份。

评测按三维表面点编号每七个取一个，去掉可见轮廓边缘，在投影位置双线性采样灰度。统计连续三帧可见的 581,512 组样本，计算亮度二阶差分绝对值的均值。数值越小通常表示帧间变化越平缓。同期记录各帧采样亮度标准差的均值，检查平滑是否伴随反差损失。生成视频可能偏离预演，投影误差、运动模糊和压缩也会改变数值。

三版 FastH3 环绕镜头使用相同首尾图、提示词和种子 3103，局部强度 0.75。为隔离纹理影响，用单视角的 weights 替换另两版编码后有差异的 8 个权重值，保留各自的 guide 张量。采用单视角轨迹评测，三版共有 23/35 个有效时刻。

|方案|预演亮度二阶差分|预演亮度标准差|成片亮度二阶差分|成片亮度标准差|成片共同点误差 px|
|---|---:|---:|---:|---:|---:|
|单视角|5.55|42.10|7.12|45.81|3.04|
|双视角|5.29|43.78|7.06|46.42|2.97|
|双视角加抗锯齿|1.76|41.93|6.95|45.68|2.87|

双视角加抗锯齿对预演的改善较大，成片中的变化较小。与单视角相比，橙色框中心偏差中位数从 5.32 降至 5.05 px，P90 从 7.16 升至 13.00 px，颜色检测仍会受沙滩等邻近区域影响。只测了一个镜头和种子，未验证所有建筑或光照条件。

### 动态船只与建筑遮挡

编辑文件的 `boats` 可以配置多艘船，每艘船取独立名称。必须设置 `water_z`。每条 route 依次指定世界 XY 平面上的起点、控制点和终点。全片用均匀时间参数采样二次贝塞尔曲线，船头沿切线旋转。控制点在起终点连线上的投影必须严格位于两端之间。size 表示全长、宽度和水面以上高度，color 控制顶棚 RGB。船体按刚体运动，未模拟流体、尾流、碰撞、动态阴影或浮力。示例将塔楼移到近海，给船只留出航道，使用固定相机和预演首尾图。

每艘船用独立的三维点集表示。每帧从原始局部坐标计算世界坐标，保留跨帧点 ID。静态物体和船只分别做深度测试，然后保留较近的表面，等深时优先静态物体。先完成静态背景补洞，再覆盖可见船体，防止船体颜色扩散到水面。采样文件中的可见船体有深度和点编号，背景标记为假。manifest 的 boat_poses_xyz_yaw_rad 按帧记录中心坐标和航向弧度。OBJ 只含静态建筑。

```bash
out=data/boat1
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --edit examples/capture/boat.json --background data/ref --anchor-object Launch
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/visible.safetensors" --anchor-strength 1
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/sweep.safetensors" \
  --anchor-strength 1 --anchor-sweep
```

默认只在可见区域按覆盖比例加权。`--anchor-sweep` 把所有采样时刻中船体出现过的区块取并集，在全部时刻对这片区域施加同样的局部强度。这样也会引导船离开后的水面和遮挡物，不能保证模型严格遵守遮挡。本例共选中 6 个 32×32 区块。分别加载 visible 和 sweep 文件后运行相应命令，第三次仍使用 sweep。

```bash
python examples/render_capture_pair.py "$out" boat --url http://127.0.0.1:8003 --out data/boat-visible
python examples/render_capture_pair.py "$out" boat --url http://127.0.0.1:8003 --out data/boat-sweep
python examples/render_capture_pair.py "$out" boat --url http://127.0.0.1:8003 --out data/boat-strong \
  --strength 0.95 --release 0.88
PYTHONPATH=. python examples/eval_capture_boat.py "$out" "$out/guide.mp4" \
  data/boat-visible/{baseline,generated}.mp4 data/boat-{sweep,strong}/generated.mp4
```

实测为单种子 3103，640×384、24 fps、124 帧、8 步。首尾帧和提示词一致。常规引导为 strength 0.55、release 0.58，强引导为 0.95、0.88。三维点 ID 表明，0 起算的第 53–62 帧船体完全不可见，排除首尾后仍有 112 帧可见部分船体。

评测在全片船体包围框外扩 15 像素的固定区域内检测亮青色顶棚。初始检测误把两艘停泊的蓝船当作目标。检查样片后对所有版本统一采用 OpenCV HSV 色相 80–98、饱和度至少 100、亮度至少 180，取至少 6 像素的最大连通域。其中心距当帧可见船体像素重心不超过 8 像素算匹配。颜色检测只覆盖顶棚，船头刚露出时仍可能无法匹配。中位数只统计有检测结果且船体可见的时刻。

|版本|匹配帧数 / 112|检测偏差中位数 px|完全遮挡时检出顶棚 / 10|遮挡后首次匹配帧号|
|---|---:|---:|---:|---:|
|三维预演|95|4.28|0|73|
|仅首尾帧|89|3.30|0|74|
|可见面积加权|89|3.44|0|76|
|航线加权|91|3.60|0|74|
|航线加权并增强和延长引导|89|3.87|0|76|

航线加权多匹配两帧，检测偏差中位数略增。仅首尾帧也实现了遮挡，本例无法证明航线加权普遍改善运动。示例使用的点云预演仍有背景缺测和简化材质。

### 船尾泡沫与平面倒影

`examples/capture/boat-water.json` 沿用上一节的船体、航线和固定相机。可选的 `water` 需要设置 boats、water_z 并传入匹配的背景。bounds 是世界 XY 平面上水域的两个对角点，按下界和上界排列。示例中人为限定为 (−7, 20) 至 (68, 48)。切换场景时应重新选择水域，背景投影本身不能区分水和岸，也无法识别所有贴在背景上的停泊船只。

每帧将背景像素射线与水面求交，排除范围外、前景占据和无法投影的像素。按历史船尾位置和瞬时航向生成向两侧扩散的波峰和中央泡沫，随船速改变强度，在 lifetime 秒内衰减。船被遮挡后，先前经过的水面仍可保留泡沫。将三维船体关于水面镜像，重新做深度投影，按水面位置和时间扰动倒影采样。foam 和 reflection 分别控制泡沫和倒影强度，范围 0 至 1。该近似用于预演，不包含流体求解、浮力反馈或建筑反射。默认不启用。

```bash
out=data/water1
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --edit examples/capture/boat-water.json --background data/ref --anchor-object Launch
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/sweep.safetensors" \
  --anchor-strength 1 --anchor-sweep
```

加载新的 sweep 引导后，用上一节相同的种子、提示和参数生成对照。第一组仍使用原版首尾帧，第二组同步更新首尾帧，第三组再增强并延长引导。

```bash
python examples/render_capture_pair.py "$out" boat --url http://127.0.0.1:8003 \
  --anchors data/boat1/frame001.png data/boat1/frame124.png --out data/water-guide
python examples/render_capture_pair.py "$out" boat --url http://127.0.0.1:8003 --out data/water-sweep
python examples/render_capture_pair.py "$out" boat --url http://127.0.0.1:8003 \
  --strength 0.95 --release 0.88 --out data/water-strong
PYTHONPATH=. python examples/eval_capture_water.py data/boat1 "$out" \
  --pair data/boat-sweep/generated.mp4 data/water-guide/generated.mp4 \
  --pair data/boat-sweep/generated.mp4 data/water-sweep/generated.mp4 \
  --pair data/boat-strong/generated.mp4 data/water-strong/generated.mp4
```

water.npz 的 alpha 形状为 124×384×640×2，uint8 两通道依次为倒影和泡沫的不透明度。只在 RGB 层应用，先倒影后泡沫。实测 37 个采样时刻的点 ID、深度、置信度和背景掩码与原版逐项相同，轨迹与权重输入也相同。完全遮挡的第 53–62 帧倒影像素数为零。该遮挡检查针对预演。

排除首尾两帧，只统计目标通道 alpha 至少 32、另一通道小于 32 的位置。将预演开关效果后的亮度差记作 x，同位置的成片亮度差记作 y。表中增益按 Σxy / Σx² 计算。它测量成片对预演变化的响应，可能受船体偏移和压缩影响，不能解读为物理准确率。泡沫和倒影分别有 13,050 和 10,052 个像素样本。

|成片方案|泡沫增益|倒影增益|顶棚匹配帧数 / 112|匹配偏差中位数 px|
|---|---:|---:|---:|---:|
|只更新引导|0.149|−0.002|90|3.73|
|同步更新引导和首尾帧|0.689|0.024|92|3.42|
|同步更新并增强和延长引导|0.723|0.073|92|3.58|

前两组与常规航线加权原版比较，第三组与强引导原版比较。三版完全遮挡期间均未检出亮青色顶棚。本例选择同步首尾帧的常规引导，顶棚偏差较小且可见尾流。强引导下泡沫增益略高。三版的船体倒影响应都较弱。数据来自单个机位和种子 3103。

### 在 realizer-finish 中补回水面细节

用上一节命令导出带 `water` 配置的 guide。较早的 water.npz 只含 alpha，需要从原世界、轨迹和背景重新导出到新目录。赤柱样例更新前后 guide.mp4 的 SHA-256 相同，直接复用了上次生成的视频。

```bash
realizer-finish data/water-sweep/generated.mp4 --water data/water1 \
  --water-reflection 1 --water-foam 0.85 --out data/finished.mp4
```

`--water` 指向与源视频逐帧对齐的 guide 目录。先合成，再做超分、剪辑、裁切和变速。输入分辨率、帧率和帧数必须与 guide 一致。尺寸检查无法发现同尺寸的错镜头或时间偏移。省略 weights 时按原分辨率在 CPU 上处理，不加载超分模型。若另行提供超分权重，合成在神经细节处理之前执行。沿用原有音轨复制和拒绝覆盖逻辑。

两个强度取 0 到 1，默认 1。设为 0 会关闭对应补偿，源视频中已有的效果会保留。water.npz 额外保存 samples 和 foam_rgb。samples 按帧和像素行优先顺序存储非零 alpha 处的原水面色与镜像色。后期先计算目标 RGB 变化，再将当前像素相对原水面色的差向量投影到目标变化方向，只补缺失的分量。偏离该方向太多的像素会减弱或跳过补偿，以减少船体漂移造成的重影。这种颜色判断不能精确识别生成后移动的物体。编码前只写入引导遮罩内的像素，视频重编码可能改变其他像素。

实测同一常规引导成片，所有对照均经相同 H.264 编码，包括不补偿的对照和无水面效果的参照。指标沿用上节的亮度增益。后期直接使用预演数据，数值反映与预演的接近程度，不能作为模型生成能力或真实水面质量的测量。

|倒影强度|泡沫强度|倒影增益|泡沫增益|顶棚匹配帧数 / 112|
|---:|---:|---:|---:|---:|
|0|0|0.021|0.693|91|
|1|0|0.874|0.693|91|
|0|1|0.023|1.041|91|
|1|1|0.876|1.040|92|
|1|0.85|0.874|0.940|91|

本例采用倒影 1、泡沫 0.85，避免将泡沫推到高于预演的响应。124 帧共修改 28,964 个像素样本，编码前均在水面遮罩内，与三维船体可见像素没有重叠。遮挡期间 10 帧均未检出亮青色顶棚。该实验只验证了原分辨率水面合成。

### 双船交会与多物体引导

`examples/capture/boat-crossing.json` 使用固定相机。青色顶棚的 Launch 从左向右，粉色顶棚的 Ferry 从右向左，两艘船分别经过塔楼后方。每艘船沿自己的曲线运动，独立计算历史尾流，重叠水域取较强的泡沫。倒影共享镜像深度测试。船体尺寸和航线为演示手工设置，系统未做自动避碰。

```bash
out=data/cross1
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --edit examples/capture/boat-crossing.json --background data/ref \
  --anchor-object Launch --anchor-object Ferry
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/visible.safetensors" --anchor-strength 1
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/sweep.safetensors" --anchor-strength 1 --anchor-sweep
```

可多次传入不同的 `--anchor-object`，适用于船只、已移动或新增的建筑。第一个是主物体，沿用 object_anchor、object-anchor.npz 以及原有纹理接口。其余物体的可见掩码路径、ID 和逐帧包围框写入 additional_anchors。anchor_union_coverage 计算所有选中物体可见轮廓的并集，作为 H3 区块加权的输入。只传一个物体时沿用原先的覆盖率。更换物体时需重新编码对应的权重。

分别加载 visible 和 sweep 文件后执行对应的生成命令。强引导也使用 sweep。单物体加权组使用同一场景，只将 Launch 设为锚点。所有组都保留两艘船和相同的首尾图。

```bash
python examples/render_capture_pair.py "$out" crossing --url http://127.0.0.1:8003 --out data/cross-visible
python examples/render_capture_pair.py "$out" crossing --url http://127.0.0.1:8003 --out data/cross-sweep
python examples/render_capture_pair.py "$out" crossing --url http://127.0.0.1:8003 --out data/cross-strong \
  --strength 0.95 --release 0.88
PYTHONPATH=. python examples/eval_capture_boat.py --crossing "$out" "$out/guide.mp4" \
  data/cross-visible/{baseline,generated}.mp4 data/cross-{sweep,strong}/generated.mp4
```

预演中两个船体采样点集沿 Y 轴最小间距为 2.58 个场景单位。分别投影两艘船，结果在第 55–74 帧交叠，最多交叠 86 个像素。所有交叠像素在合成后均属于近处的 Ferry。塔楼完全遮挡 Launch 的帧号为 27–33，遮挡 Ferry 的帧号为 96–97。37 个采样时刻两个掩码都与点 ID 一致，124 帧的水面效果与两艘船的可见轮廓均无交叠。

评测按颜色分别检测两艘船的顶棚。粉色用 OpenCV HSV 色相 145–169，青色沿用单船范围，其他阈值与单船相同。排除首尾后两船同时可见 113 帧。双船匹配要求两顶棚的检测中心同时距各自可见船体重心不超过 8 像素。交会列只统计船体投影交叠且双方均可见的 20 帧。局部遮挡时顶棚可能先消失或晚出现，预演本身也无法全部匹配。该方法不能判断颜色相近的船只身份。

实测采用 640×384、24 fps、124 帧、8 步和种子 3103。双船航线覆盖 11 个区块。常规引导采用 0.55 / 0.58，增强组采用 0.95 / 0.88。最后一行在增强组上运行 realizer-finish，倒影 1，泡沫 0.85。

|方案|青色船 / 115|粉色船 / 120|同时匹配 / 113|交会时同时匹配 / 20|完全遮挡时顶棚检出帧数|
|---|---:|---:|---:|---:|---:|
|预演|100|102|80|20|0|
|仅首尾帧|92|96|66|18|0|
|只给青色船加权|94|103|75|19|2|
|双船可见区域加权|90|101|69|20|2|
|双船航线加权|90|105|73|20|0|
|双船航线增强引导|96|102|76|20|0|
|增强引导加水面后期|96|101|75|20|0|

这一组样片中，增强引导的同时匹配帧数最多，粉色船单独匹配帧数以常规航线加权为高。水面后期后少匹配一帧，交会期间结果不变。颜色和中心距离只能粗略反映位置，不能证明船体轮廓、细节和尾流都准确。结果只覆盖一个机位和种子。

### 跟拍运动中的船队

`camera.follow` 接受一艘或多艘船的名称，按每帧水面位置的算术平均值确定环绕中心。船只被挡住时仍沿规划航线跟随。目标必须在 `boats` 中定义，不能重复，也不能同时指定静态 `pivot`。省略或传空数组沿用原有镜头。

设船队中心为 P(t)，原机位为 C(t)，绕世界 Z 轴旋转的矩阵为 S(t)。新机位为 P(t) + S(t)·(C(t) − P(0)) + offset(t)，同时旋转相机基向量。`fixed_source: true` 锁定原机位和原朝向。此时若偏移为零，船队中心在相机坐标系中的位置保持不变。关闭该选项则叠加原航拍运动。目标的单独可见性和画面边界没有自动约束。

`examples/capture/boat-chase.json` 让双船中点向 X 正方向移动 12 个场景单位，相机环绕 −12°。124 帧中相机累计移动 25.42 个场景单位，中点投影始终在 (295.13, 345.98) 像素附近。三维预演中两船沿 Y 轴最小间距为 2.43，投影在第 57–76 帧交叠（从 1 开始），最多交叠 93 像素。交叠部分全部由近船遮挡，水面特效没有覆盖可见船体。

```bash
out=data/chase1
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --edit examples/capture/boat-chase.json --background data/ref \
  --anchor-object Launch --anchor-object Ferry
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/sweep.safetensors" --anchor-strength 1 --anchor-sweep
# 在 FastH3 载入 sweep.safetensors 后执行
python examples/render_capture_pair.py "$out" chase --url http://127.0.0.1:8003 \
  --strength 0.95 --release 0.88 --out data/chase-strong
PYTHONPATH=. python examples/eval_capture_boat.py --crossing "$out" data/chase-strong/{baseline,generated}.mp4
PYTHONPATH=. python examples/eval_capture_edit.py "$out" data/chase-strong/{baseline,generated}.mp4
```

摄影机评测用首帧点 ID 和 provenance.npz 排除运动船体，保留静止的新增建筑。每个采样时刻只比较各组都跟踪到的地标，取投影误差中位数后跨时刻平均。改变参与比较的视频集合会改变共享地标集合。

同一组首尾帧、种子 3103、8 步、640×384、24 fps。四种引导设置与双船交会实验一致。静态地标误差覆盖五组生成视频的 35 个内部采样时刻。双船同时匹配排除首尾帧和青色船被完全挡住的 5 帧。

|方案|静态地标误差（像素）|双船同时匹配 / 117|交会时同时匹配 / 20|
|---|---:|---:|---:|
|仅首尾帧|2.77|78|20|
|只给青色船加权|2.12|79|20|
|双船可见区域加权|2.22|78|20|
|双船航线加权|2.19|80|20|
|双船航线增强引导|1.56|79|20|

预演自身的双船同时匹配为 86/117。五个生成版本在完全遮挡期间均无青色顶棚误检。成片选择静态地标误差最低的增强组，加倒影 1、泡沫 0.85 后仍匹配 79/117 帧。静态地标可跟踪比例从仅首尾帧的 82.9% 降至增强组的 81.6%。本例只测了一条航线和一个种子，结果不足以判断船位控制是否稳定改善。

### 自动选择跟拍机位

在编辑文件顶层设置 `"auto_frame": true` 并用 `camera.follow` 指定要跟随的船。默认关闭。输入的机位作为第一个候选。规划器再尝试原方向和反方向环绕、保持位置、向前移动初始距离的 12% 或向左右移动 6%。平移同时作用于起止偏移量。每个新候选按首帧目标中点调整俯仰，目标高度为画面从上往下的 85%，最多调整 15°。`camera.tilt_deg` 为相机局部 X 轴俯仰角，正值朝下。

每条候选轨迹在 25 个时刻调用与预演相同的点云深度测试。整段只选一条轨迹，拒绝任意一帧机位在水面或以下的候选。其余候选依次比较以下条件，平分时保留较早的候选。

1. 船体越过画面边界的次数越少越好。
2. 船体完全不可见的次数越少越好。前两项按每个时刻的每艘跟拍船分别计数。
3. 船体距画面边界的最小距离越大越好，达到 32 像素后同分。
4. 最大化平均可见比例减去背景缺失比例。前者按深度合成后的船体像素数除以单独投影时的像素数计算。后者在 8 像素间隔的网格上统计既无点云又超出参考图的画面占比，无参考图时此项为零。

`manifest.json` 的 `camera_plan` 包含采样帧号、候选机位与评分、选中序号以及 `verification` 逐帧复核。每艘船记录边界距离、可见比例、完全不可见和出画的帧号，序号从 0 开始。输出目录的 `edit.json` 已固化选定机位并关闭自动规划，可直接回放。规划器不会修改航线，也不保证全程无遮挡或摄影机避障。

```bash
out=data/auto
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --edit examples/capture/boat-auto.json --background data/ref \
  --anchor-object Launch --anchor-object Ferry
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/sweep.safetensors" --anchor-strength 1 --anchor-sweep
# 在 FastH3 载入本次 sweep.safetensors 后执行
python examples/render_capture_pair.py "$out" chase --url http://127.0.0.1:8003 \
  --strength 0.95 --release 0.88 --out data/auto-strong
PYTHONPATH=. python examples/eval_capture_boat.py --crossing "$out" data/auto-strong/{baseline,generated}.mp4
PYTHONPATH=. python examples/eval_capture_edit.py "$out" data/auto-strong/{baseline,generated}.mp4
```

赤柱双船示例沿用手工跟拍的航线、镜头参数和塔楼。9 条候选中选中序号 2，平移 (0.20, 26.00, 0)，下俯 6.84°，保留 −12° 环绕。下表按 124 帧预演复核。两版都没有船体出画。自动版有更大的构图余量，完全遮挡多了 1 帧，且需要补全更多背景。25 个采样时刻里这两个机位各有 1 次完全遮挡，采样未能区分实际持续时间。

|机位|最小边距（像素）|平均可见比例|完全遮挡帧数|推断 RGB 占比|
|---|---:|---:|---:|---:|
|手工跟拍|17.94|77.97%|5|10.55%|
|自动规划|35.17|77.99%|6|12.72%|

自动机位的 FastH3 对照沿用种子 3103、8 步和上一节的引导设置。静态地标只统计这五个生成版本共同跟踪的点，覆盖 35 个中间采样时刻。不同机位对应的地标集合不同。双船匹配排除首尾和完全遮挡的 6 帧。

|方案|静态地标误差（像素）|双船同时匹配 / 116|交会时同时匹配 / 20|
|---|---:|---:|---:|
|仅首尾帧|2.85|87|19|
|只给青色船加权|1.82|85|20|
|双船可见区域加权|2.09|83|20|
|双船航线加权|1.87|86|20|
|双船航线增强引导|1.36|84|20|

选择增强组用于对照手工跟拍成片，保持相同的倒影和泡沫参数。后期后同时匹配 85/116，交会时 20/20。仅首尾帧组的全片同时匹配次数最高。该指标使用颜色阈值和 8 像素距离，预演自身也只匹配 85/116。一次实验无法判断自动规划对不同场景的普遍收益。

### 固定首尾机位的轨迹微调

在编辑文件顶层启用 `"refine_orbit": true` 并指定 `camera.follow`。可独立用于已选定的跟拍镜头，也可与 `auto_frame` 一起使用，先选择机位，再微调轨迹。两项都默认关闭。

微调以船队水面中点为轴心，在世界坐标中同步旋转相机位置和朝向，保留中点在原构图中的位置。归一化时间 t 从 0 到 1，额外旋转角度为 `camera.orbit_bend_deg * 16 * t² * (1 - t)²`。首尾的额外角度与一阶导数均为零，镜头中间达到指定角度。它保持首尾位姿和瞬时速度，不能保证与相邻镜头的加速度连续。

规划器在原角度上尝试 0、−1、+1、−2、+2 度的调整，跳过超出 ±15° 范围的结果。每条候选都完整投影 124 帧，最多增加 620 次深度合成。优先减少出画次数，然后补足 32 像素边距。其余条件相同时，最大化有效可见比例均值减去参考图缺失比例和运动惩罚。船体可见比例 v 对应的有效值为 `max(0, v - 0.05) / 0.95`。露出不到 5% 的船体不计收益，避免一两个像素改变整个镜头的评分。运动惩罚为调整角度平方乘以 0.001，对应固定时长下额外角加速度平方积分的相对大小。此项不限制实际航速或加速度。

`camera_plan.refinement` 保存逐帧评分汇总与选中序号。可见性次数按每艘跟拍船分别计数，低于一半的次数包含完全遮挡。最终逐帧数据仍在 `camera_plan.verification`。输出的 `edit.json` 已写入选定角度并关闭两项搜索，回放无需重新评分。

```bash
out=data/smooth
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --edit examples/capture/boat-smooth.json --background data/ref \
  --anchor-object Launch --anchor-object Ferry
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/sweep.safetensors" --anchor-strength 1 --anchor-sweep
# 加载本次 sweep.safetensors，保持与自动机位相同的生成参数
python examples/render_capture_pair.py "$out" chase --url http://127.0.0.1:8003 \
  --strength 0.95 --release 0.88 --out data/smooth-strong
PYTHONPATH=. python examples/eval_capture_boat.py --crossing "$out" data/smooth-strong/{baseline,generated}.mp4
```

赤柱样例中，首尾 PNG 字节完全一致。五条轨迹都没有船体出画，最小边距都是 35.17 像素。下表汇总 124 帧 × 2 艘船。−2° 在第 24 帧（从 1 开始）只剩 1 个船体像素。只按完全遮挡次数会选中它，按有效可见比例、背景缺失和运动惩罚综合评分则选中 +2°。

|中段偏移|完全不可见|可见不足一半|平均可见比例|超出参考图且无点云|
|---|---:|---:|---:|---:|
|0°|6|52|77.99%|3.69%|
|−1°|6|53|77.85%|3.89%|
|+1°|6|52|78.11%|3.50%|
|−2°|5|53|77.65%|4.09%|
|+2°|6|51|78.30%|3.33%|

选中轨迹的相机位置与原轨迹最多相差 5.24 个场景单位。按 24 fps 对相机中心做有限差分，峰值速度从 5.40 增至 8.35 个场景单位/秒，峰值加速度从 0.38 增至 5.99 个场景单位/秒²。中段运动更快，完全遮挡时间未缩短。此例仅验证有限候选中的构图权衡，不代表真实飞行器能执行该轨迹。

用相同首尾帧和同一场景渲染两条路径后，可交叉比较两个视频对两条预演轨迹的误差。脚本按首帧像素位置和深度对齐两组静态地标，只统计两个视频均跟踪到的点，排除首尾帧。每个视频的结果数组依次对应原轨迹、微调轨迹。

```bash
PYTHONPATH=. python examples/eval_capture_orbit.py data/auto data/smooth \
  data/auto-strong/generated.mp4 data/smooth-strong/generated.mp4
```

赤柱 0° 与 +2° 的 FastH3 增强组使用相同的首尾图、提示词、种子 3103 和 8 步参数。在 35 个共同采样时刻，原视频对两条路径的误差分别为 1.37 和 4.50 像素，微调视频分别为 2.78 和 2.02 像素。两组生成结果均更接近各自的引导，但微调组自身误差较大。按 +2° 预演评测，增强组双船匹配 83/116，加相同水面后期后为 86/116，交会时均匹配 19/19。交会帧数随视角变化。颜色阈值会受后期影响，单次结果不能证明船体控制精度提高。

### 限制摄影机的平移速度、加速度与加加速度

在 `camera.motion_limits` 中设置 `max_speed`、`max_acceleration` 和 `max_jerk`，可以只指定其中一项。每项必须是有限正数，省略整个对象时不设上限。样例 `examples/capture/boat-limited.json` 使用 7、3、4，分别以场景单位/秒、场景单位/秒² 和场景单位/秒³ 计。这些数值只用于赤柱镜头对照，换场景时需要考虑坐标尺度。

规划器以输出帧率 24 fps 对世界坐标系下的摄影机中心连续做三次一阶差分，每次差分乘以帧率。各阶向量的欧氏长度在整段中的最大值分别为速度、加速度和加加速度峰值。判断覆盖每一帧，不受 25 个构图采样时刻的限制。这里只检查离散位置序列，不限制旋转速度、帧间连续极值或实际飞行器的运动。

自动选机位和轨迹微调都排除不合格的候选。启用微调时，若超限的初始机位可以通过调整中段角度达到要求，可保留它参与构图排序，但最终轨迹必须满足全部上限。手工镜头和 `edit.json` 回放也会在创建输出目录前检查。无可行候选时会报错，不会自动放宽上限或修改镜头时长。

启用上限后，`manifest.json` 的 `camera_motion` 记录最终峰值。`camera_plan` 中各候选的 `motion` 记录相同指标，`rejected` 列出排除原因，`requires_refinement` 标记需要微调才能使用的初始机位。

```bash
out=data/limited
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --edit examples/capture/boat-limited.json --background data/ref \
  --anchor-object Launch --anchor-object Ferry
python engine/h3_geometry_guide.py "$out/manifest.json" "$out/sweep.safetensors" --anchor-strength 1 --anchor-sweep
# 在 FastH3 载入新引导后，沿用上一节的生成参数
python examples/render_capture_pair.py "$out" chase --url http://127.0.0.1:8003 \
  --strength 0.95 --release 0.88 --out data/limited-strong
PYTHONPATH=. python examples/eval_capture_orbit.py data/smooth "$out" \
  data/smooth-strong/generated.mp4 data/limited-strong/generated.mp4
```

赤柱双船的 −1° 候选超过加速度上限，±2° 三项均超限，0° 和 +1° 合格。规划器从合格轨迹中选中 +1°。以下数据来自三维预演。

|轨迹|峰值速度|峰值加速度|峰值加加速度|平均可见比例|
|---|---:|---:|---:|---:|
|原自动机位 0°|5.40|0.38|0.01|77.99%|
|无上限微调 +2°|8.35|5.99|7.38|78.30%|
|有上限微调 +1°|6.78|2.96|3.70|78.11%|

三组首尾 PNG 字节一致，最小边距都是 35.17 像素，青色船均被完全遮挡 6 帧。+1° 相对 +2° 降低了运动峰值，但原自动机位 0° 的三个峰值仍最低。

两版 FastH3 增强组沿用种子 3103、相同首尾图及提示词。按 35 个共同采样时刻交叉评测，+2° 视频对 +2°、+1° 轨迹的地标误差为 2.03、1.64 像素，+1° 视频对应为 3.32、1.73 像素。两组视频都更接近 +1° 轨迹，无法据此证明模型严格遵循 1° 的轨迹差异。+1° 版本双船同时匹配 83/116，加水面后期后为 84/116，交会时均为 19/19。上述运动上限只约束预演相机。

### 多段连续跟拍

`guide --segments N` 先在同一条时间线上计算相机和船只，再导出 N 段 124 帧的 FastH3 引导。相邻两段共享一帧，合并后为 `123 * N + 1` 帧。默认 N 为 1，仍直接输出原有单段目录。整条路线按总时长走完一次，增加段数会放慢同一路线上的运动。起始帧和总时长必须在相机标定区间内。

自动选机位时整条轨迹采样 `24 * N + 1` 个时刻。微调与运动上限检查覆盖完整时间线，包含跨段差分。所有段共用静态点 ID、首帧纹理绑定、船只位姿历史和水面时间，`--texture-view` 的帧号相对整条时间线。非固定背景在接缝处复用同一帧。每段单独计算相对于本段首帧的地标轨迹、37 组几何采样和锚点掩码，方便直接使用现有的生成、评测与水面后期工具。

根目录的 `sequence.json` 记录各段清单路径、从零开始且含两端的帧号、总帧数及整条轨迹的运动峰值。如启用自动规划，完整评分与逐帧复核也在这里。每段的 `manifest.json` 使用段内帧号，`sequence.start` 是全局偏移。回放时请用根目录的 `edit.json`，并保持相同的 `--start` 和 `--segments`。

```bash
out=data/take
realizer-capture reference data/stanley "$D/work/source/stanley.webm" data/take-ref --start 360 --segments 2
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 --segments 2 \
  --edit examples/capture/boat-take.json --background data/take-ref \
  --anchor-object Launch --anchor-object Ferry
realizer-capture join "$out/sequence.json" data/take-guide.mp4
for part in "$out"/segment-*; do
  python engine/h3_geometry_guide.py "$part/manifest.json" "$part/sweep.safetensors" --anchor-strength 1 --anchor-sweep
done
```

分别让 FastH3 加载对应段的 `sweep.safetensors`，为每段执行以下命令。第二段将 `part` 改为 `data/take/segment-002`。

```bash
part=data/take/segment-001
python examples/render_capture_pair.py "$part" chase --url http://127.0.0.1:8003 --strength 0.95 --release 0.88
python -m realizer.film_finish "$part/generated.mp4" --water "$part" --water-reflection 1 --water-foam 0.85 --out "$part/finished.mp4"
```

```bash
realizer-capture join data/take/sequence.json data/take-cut.mp4 --clip finished.mp4
realizer-capture join data/take/sequence.json data/take-final.mp4 --clip finished.mp4 --blend 8
```

`join` 检查段序、帧率、分辨率和片长，输出无声 MP4。默认保留前段末帧，去掉后段重复的首帧。可选的 `--blend` 指定接缝单侧过渡半径，范围为 0–62 帧。非零时取两段共享帧的平均值，用本段光流对齐另一段的边界图像，再按时间距离和亮度匹配程度衰减混合权重。此操作不改变总帧数。在大遮挡和快速运动下仍可能出现重影。

赤柱样例复用上节选中的 +1° 机位，按 24 fps 输出 247 帧，约 10.29 秒。第 124 帧正处于双船交会。两个引导段的边界 PNG、位姿、深度、点 ID、锚点、水面透明度和水面颜色样本完全一致。整段相机速度、加速度和加加速度峰值分别为 3.39、0.76、0.47。FastH3 两次独立生成，均采用种子 3103 和 8 步，未共享模型内部状态。

在带水面后期的合并文件中，按 8 位 RGB 各通道绝对差取平均，第 124 到 125 帧的变化从直接拼接的 9.59 降至光流过渡的 2.93。接缝前后各 12 组相邻帧的中位数分别为 1.77 和 1.81。该指标只反映像素变化，不能证明生成视频的运动速度或外观完全连续。

### FastH3 跨段参考

从上节生成的分段引导开始，在首次编码前改用以下命令。已有的 `sweep.safetensors` 不会被覆盖。如果之前采用了单段编码，请将原文件另存，或在新目录重新生成引导。

```bash
out=data/take
for part in "$out"/segment-*; do
  python engine/h3_geometry_guide.py "$part/manifest.json" "$part/sweep.safetensors" \
    --anchor-strength 1 --anchor-sweep --with-transport
done
unset H3_GEOMETRY_GUIDE
export H3_GEOMETRY_SEQUENCE="$PWD/$out/sequence.json"
```

在该环境中启动 FastH3 FL2VA。服务启动时加载全部段，检查网格、段序和相邻边界 PNG。客户端按顺序向同一服务进程提交请求，每段 124 帧、640×384、24 fps。以下命令加入末帧参考，再对各段做水面后期和光流过渡。

```bash
out=data/take
PYTHONPATH=. python examples/render_capture_sequence.py "$out/sequence.json" \
  --url http://127.0.0.1:8003 --mix 0.65 --name continued
for part in "$out"/segment-*; do
  python -m realizer.film_finish "$part/continued.mp4" --water "$part" \
    --water-reflection 1 --water-foam 0.85 --out "$part/carry-finished.mp4"
done
realizer-capture join "$out/sequence.json" data/take-continued.mp4 --clip carry-finished.mp4 --blend 8
```

客户端在 `extra_params.geometry_guide` 中按 1 起始的 `segment` 选择引导。需要衔接时，除最后一段外均请求 `capture_tail=true`，再将响应头 `X-H3-Continuation` 作为下一段的 `continuation`。同一标识可用于紧邻的下一段做多次对照。服务进程只保留最近四份记录，重启后失效。

- `--mix` 对应 `boundary_mix`。服务校验原始首尾参考图后，将上段编码为 MP4 前的末帧 RGB 按指定比例混入本段首帧参考。
- 实验参数 `--carry` 对应 `carry_strength`。取上段末尾视频潜变量与几何引导之差，沿本段可见点轨迹传播，在最后一步去噪时加入前四个潜帧，权重依次为 1、0.75、0.5、0.25。无对应点的区域不注入。
- 两项范围均为 0–1，默认均为 0，此时各段独立生成。对照时用不同的 `--name`，避免覆盖已有视频。

赤柱双船样例固定种子 3103 和 8 步。直接解码两段 FastH3 输出，比较上段末帧和下段第二帧的 8 位 RGB 平均绝对差，数值越小表示像素跳变越小。

| 末帧参考比例 | 潜变量差值强度 | 接缝变化 |
| ---: | ---: | ---: |
| 0 | 0 | 9.72 |
| 0 | 0.35 | 9.89 |
| 0 | 0.80 | 10.68 |
| 0.65 | 0 | 8.97 |
| 1 | 0 | 9.29 |
| 0.65 | 0.35 | 9.16 |

对带水面后期、重新编码的成片单独测量，65% 末帧参考使直接拼接的接缝变化从 9.59 降至 8.84，叠加相同的 `--blend 8` 后从 2.93 降至 2.62。附近帧的变化中位数约为 1.83，接缝仍有残余跳变。该结果只覆盖一个机位的一处交会，不能据此推断其他镜头的最佳比例。

### 在接缝两侧生成重叠片段

给上文的 `guide --segments 2` 加上 `--bridges`，在新目录中生成引导。原分段帧号、总时长和相机轨迹保持不变。每处接缝多生成一段 124 帧的引导，写到 `bridge-NNN`。例如前两段覆盖全局帧 0–123、123–246，重叠片段覆盖 62–185。三个窗口共用同一条时间线，逐帧复核和船只历史只在走到新帧时更新。

先按上节生成各段的 `continued.mp4` 和 `carry-finished.mp4`。以下以两段为例，从未经水面后期的前后两段各取局部第 63 帧，作为重叠片段的首尾参考。每个 `anchors` 目录只创建一次。

```bash
out=data/take
part="$out/bridge-001"
realizer-capture bridge-anchors "$out/sequence.json" --clip continued.mp4
python engine/h3_geometry_guide.py "$part/manifest.json" "$part/sweep.safetensors" \
  --anchor-strength 1 --anchor-sweep
unset H3_GEOMETRY_SEQUENCE
export H3_GEOMETRY_GUIDE="$PWD/$part/sweep.safetensors"
```

在该环境中重新启动单引导 FastH3 FL2VA 服务。配对示例还会生成一份关闭几何引导的基线。只需使用其中的 `generated.mp4`。多处接缝时依次加载对应的 `sweep.safetensors`，分别完成生成和水面后期，最后统一拼接。

```bash
python examples/render_capture_pair.py "$part" chase --url http://127.0.0.1:8003 \
  --strength 0.95 --release 0.88 --out "$part/render" \
  --anchors "$part/anchors/frame001.png" "$part/anchors/frame124.png"
python -m realizer.film_finish "$part/render/generated.mp4" --water "$part" \
  --water-reflection 1 --water-foam 0.85 --out "$part/finished.mp4"
realizer-capture join "$out/sequence.json" data/take-overlap.mp4 \
  --clip carry-finished.mp4 --bridge-clip finished.mp4 --fade 24
```

`--bridge-clip` 启用重叠拼接，与非零 `--blend` 互斥。每侧 `--fade` 为 1–61 帧，默认 24。两端按相同全局帧号用 smoothstep 渐变，中间完全采用重叠片段。实际使用需要每个接缝额外生成一个窗口，没有跨请求共享注意力缓存。外观差异较大时，渐变区域可能出现重影或细节变软。

赤柱双船样例沿用 65% 末帧参考的两个原段，所有成片都带相同水面后期。比较第 124 到 125 帧的 RGB 平均绝对差，并统计重叠窗口内部 122 帧里两艘船的彩色船顶同时落在投影中心 8 像素以内的帧数。

| 方案 | 接缝变化 | 双船命中帧数 |
| --- | ---: | ---: |
| 原分段，光流过渡 8 帧 | 2.62 | 108 |
| 重叠片段，三维引导图首尾参考，渐变 24 帧 | 1.65 | 111 |
| 重叠片段，原段生成画面首尾参考，渐变 24 帧 | 1.48 | 109 |

最后一组在重叠窗口内的相邻帧变化峰值从 4.49 降到 4.02，两端各 24 帧的灰度拉普拉斯方差均值从 1285 降到 1068。该清晰度指标也受噪声影响。结果仅覆盖这一个交会镜头。

### 保留渐变区细节

已有分段和重叠片段时，只需重新拼接。以下命令沿用上节的目录和水面后期结果。

```bash
realizer-capture join data/take/sequence.json data/take-detail.mp4 \
  --clip carry-finished.mp4 --bridge-clip finished.mp4 --fade 24 --bridge-mode detail
```

`--bridge-mode` 只影响两段同时参与混合的帧。默认 `fade` 保留原来的渐变。其他两种模式需要 `--bridge-clip`。

- `detail` 在 9×9 邻域内比较混合前后的亮度高频能量，向两份输入按时间加权的能量水平补偿。增益上限为 45%，随渐变权重在两端降至零。每通道修正最多 12 个灰度级。细纹和压缩噪声都有可能被增强。
- `align` 适合两份画面的同一物体有小幅位置偏差时试用。先在同一时刻的两份画面间计算双向光流，按混合权重移动两侧像素。往返误差大、位移过大或局部亮度差没有减小的区域回退到普通渐变，最后执行相同的细节补偿。额外的重采样也可能让纹理变软。

赤柱双船样例使用同一批输入和每侧 24 帧渐变。解码成片后，取从零开始的第 62–85 和 162–185 帧，用 OpenCV 将 BGR 转成灰度，对每帧计算 `cv2.Laplacian(gray, cv2.CV_32F).var()`，再对 48 个值取平均。双船命中和接缝变化的定义同上。

| 模式 | 渐变区拉普拉斯方差 | 双船命中帧数 | 接缝变化 |
| --- | ---: | ---: | ---: |
| fade | 1068 | 109/122 | 1.48 |
| detail | 1234 | 110/122 | 1.46 |
| align | 1201 | 110/122 | 1.49 |

本例选用 `detail`。方差增加约 15.5%，只能说明局部高频对比度增加。原接缝位于重叠片段中间，混合前后的该处像素不受渐变算法影响。表中接缝数值的微小差别来自整段重新编码。

### 四段连续跟拍与整片评测

赤柱样例将同一条双船路线和相机环绕延长到四段。四段共 493 帧，24 fps 下约 20.54 秒。三条接缝分别在第 124、247、370 帧之后。样例的 `camera.fixed_source=true` 只使用第 360 帧的原机位和背景，虚拟相机按跟拍计划移动。此时可复用从同一帧开始的较短参考，清单中的 `source_frames` 全部指向起始帧。起始帧仍须在标定区间内。跟随实拍轨迹时仍需完整的标定与背景时间线。

```bash
out=data/long4
# 可直接复用上文的 data/take-ref
OPENBLAS_NUM_THREADS=1 realizer-capture guide data/stanley "$out" --start 360 \
  --segments 4 --bridges --background data/take-ref --edit examples/capture/boat-take.json \
  --anchor-object Launch --anchor-object Ferry
for part in "$out"/segment-* "$out"/bridge-*; do
  python engine/h3_geometry_guide.py "$part/manifest.json" "$part/sweep.safetensors" \
    --anchor-strength 1 --anchor-sweep --with-transport
done
unset H3_GEOMETRY_GUIDE
export H3_GEOMETRY_SEQUENCE="$PWD/$out/sequence.json"
export H3_GEOMETRY_BRIDGES=1
```

在该环境中启动一次 FastH3 FL2VA 服务。`/health` 应返回 `geometry_segments=4` 和 `geometry_bridges=3`。服务按清单核对重叠段位置和网格，加载额外的三个引导。未显式启用时无需这些文件。主段仍校验原始首尾图。请求中的 `geometry_guide.bridge` 从 1 起始，使用客户端提供的两张同尺寸参考图，不接受主段编号或续接参数。

```bash
out=data/long4
PYTHONPATH=. python examples/render_capture_sequence.py "$out/sequence.json" \
  --url http://127.0.0.1:8003 --mix 0.65 --bridges
for part in "$out"/segment-* "$out"/bridge-*; do
  python -m realizer.film_finish "$part/continued.mp4" --water "$part" \
    --water-reflection 1 --water-foam 0.85 --out "$part/finished.mp4"
done
realizer-capture join "$out/sequence.json" data/long-guide.mp4
realizer-capture join "$out/sequence.json" data/long-cut.mp4 --clip finished.mp4
realizer-capture join "$out/sequence.json" data/long-flow.mp4 --clip finished.mp4 --blend 8
realizer-capture join "$out/sequence.json" data/long-detail.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail
realizer-capture join "$out/sequence.json" data/long-align.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode align
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" \
  data/long-{guide,cut,flow,detail,align}.mp4 > data/long-eval.json
```

客户端先渲染四个主段，再取每段解码后的第 63 帧，按相邻顺序两两配对，作为三个重叠段的首尾参考。无需再次运行 `bridge-anchors`。四段主片和三段重叠片均只生成一次，各拼接方案复用相同输入。

评测脚本针对 `boat-take.json` 的物体和颜色，检查成片帧率、长度、分辨率和段序。帧号从 1 开始，船只检测列表中的索引相对于段首从 0 开始。

- `seams` 报告接缝的 RGB 平均绝对差、前后各 12 对相邻帧的中位数，以及包含接缝的 25 对帧中的最大值。
- `static` 只保留四个主段中点都能看到的未编辑世界点 ID。计算各点 5×5 邻域的平均颜色，再与第一段中点比较，按点和通道取平均绝对差。机位、投影、光照和编码均会影响结果，需同时查看引导片。
- `tower` 用每段内部 35 个三维采样时刻的塔楼投影框截取引导片模板，在成片同一时刻附近 42 像素内搜索。位移需配合相关系数解读。
- 双船评测排除各主段的首尾帧。`both_visible` 表示两船都有投影，船顶颜色可能被遮挡。`guide_hits` 统计引导片中两船的彩色船顶均命中 8 像素阈值的帧数，`retained_guide_hits` 统计其中成片也命中的帧数。颜色检测失败不能单独证明物体丢失。

本次固定种子 3103、8 步、65% 末帧参考，重叠段每侧渐变 24 帧。以下均测量重新编码的 640×384 无声成片。“邻域峰值均值”先在每个接缝的 25 对帧内取最大值，再对三个最大值求平均。

| 拼接方案 | 三处接缝变化均值 | 邻域峰值均值 | 塔楼最大模板位移 | 双船保留命中 |
| --- | ---: | ---: | ---: | ---: |
| 直接拼接 | 8.80 | 8.80 | 2.24 px | 326/336 |
| 光流过渡 8 帧 | 1.99 | 2.83 | 2.24 px | 326/336 |
| 重叠生成 + detail | 0.84 | 3.16 | 6.32 px | 325/336 |
| 重叠生成 + align | 0.84 | 3.16 | 6.32 px | 325/336 |

重叠生成将原接缝置于单个生成窗口内部。原接缝变化减小，但附近仍有较快变化。光流版在本例的邻域峰值和塔楼最大位移上表现更好。两个重叠方案的塔楼最大位移相同，局部对齐没有解决这一问题。未重新编码的各段引导片中共有 336 帧双船同时命中。将引导片拼接重新编码后，颜色检测只能保留其中 327 帧，因此不宜过度解读 1 帧的命中差异。

四个中点共同可见的未编辑点共 36,802 个。以首个中点为基准，后三个中点的颜色平均绝对差在引导片中为 2.76、2.85、3.18，在重叠生成加 `detail` 的成片中为 7.47、7.77、6.77。该镜头存在额外外观变化，四次采样没有呈现逐段增大的趋势。这个结论只适用于当前镜头和所采样的静态点。

### 锁定新增建筑的首帧外观

为上节的四段 `guide` 命令增加 `--lock-object Pier_tower`。该选项记录每帧深度测试后可见的建筑像素和对应的建筑表面采样点，写入各段的 `static-lock.npz`。可以重复传入 `--lock-object`，每栋建筑都必须在 `edit.add` 中且至少在一个关键帧可见（默认只有首帧）。第一栋沿用原文件名，后续依次写入 `static-lock-1.npz`、`static-lock-2.npz`。跨段保持名单、顺序和几何一致，各栋独立检查纹理来源。锁定对象与 `--anchor-object` 独立，不改变 FastH3 引导权重。已有生成视频可以复用，前提是补算引导时世界、镜头、编辑、帧序和分辨率都保持一致。

```bash
# out 指向使用 --lock-object 生成引导并完成水面后期的序列目录
realizer-capture join "$out/sequence.json" data/long-locked.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail --lock-strength 1
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" \
  data/long-detail.mp4 data/long-locked.mp4
```

`--lock-strength` 范围为 0–1，默认 0 关闭。非零时，拼接器在过渡和细节处理之后、编码之前，保留整条成片的第一帧作为纹理来源。通过相机投影和建筑各表面的平面变换，把当前可见像素中心映射回首帧。双线性采样涉及的四个像素必须全部属于首帧的同一可见建筑面。当前帧被遮挡的像素、首帧未见过的立面和没有充分采样支持的边缘保留当前生成结果。

赤柱样例复用原有七段生成视频。带有 `Pier_tower` 锁定数据时，评测新增 `tower_full`，按全部 493 帧的投影框评估，跨段共享帧只计一次。旧的 `tower` 指标仍按每段 35 个内部时刻计算。

| 锁定强度 | 全片最大模板位移 | 三处接缝平均变化 | 双船保留命中 |
| ---: | ---: | ---: | ---: |
| 0 | 6.32 px | 0.838 | 325/336 |
| 0.35 | 7.28 px | 0.824 | 325/336 |
| 0.65 | 8.06 px | 0.809 | 325/336 |
| 1 | 0.00 px | 0.804 | 325/336 |

本镜头选用强度 1。中间强度混合了两套有错位的窗格，最大模板位移反而增大。模板匹配只测量整像素平移，零位移仍可能伴随模糊、局部形变或边缘闪烁。首帧中的错误也会沿用到后续帧。光照变化明显或需要动态反射的表面应先对照关闭锁定的结果。

### 实拍静态区域重投影

给四段引导命令追加 `--lock-object Pier_tower --lock-static`。只锁定实拍部分时可以省略建筑参数。每个 124 帧窗口额外写入约 116 MiB 的 `static-depth.npy`，按帧读取。只有深度测试和稀疏点剔除后可见、未经编辑的实测点才记录相机深度。缺测、底图补洞、移动或新增对象以及水面效果掩码内的深度均记为零。

```bash
realizer-capture join "$out/sequence.json" data/long-world.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail --lock-strength 1 --static-strength 0.5
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" \
  data/long-locked.mp4 data/long-world.mp4
```

`--static-strength` 取值 0–1，默认关闭，与建筑强度独立。对当前帧有实测深度的像素中心反投影，再映射到整条成片首帧。首帧双线性采样的四个深度都要与预计深度相差不超过 2%，否则保留当前帧。这个阈值是近似遮挡判定，不能区分深度接近的不同表面，也不能识别点云里未标记的动态物体。只在首帧和当前帧均有支持的位置复用纹理。

赤柱固定底图镜头复用四个主段、三个重叠段及 `detail` 过渡，建筑强度固定为 1。静态色差为四个中点共同可见的 36,802 个点在后三个中点相对第一中点的颜色平均绝对差，再对三个时刻求均值。街区帧差为解码后 492 对相邻帧在固定区域 `image[130:240, 70:510]` 的通道平均绝对差，包含相机运动。

| 实拍强度 | 静态色差 | 街区帧差 | 接缝平均变化 | 全片塔楼最大模板位移 | 双船保留命中 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.35 | 2.111 | 0.804 | 0 px | 325/336 |
| 0.5 | 4.82 | 1.510 | 0.885 | 0 px | 325/336 |
| 1 | 3.31 | 1.582 | 1.231 | 0 px | 325/336 |

本镜头选 0.5。强度 1 的静态色差更低，但接缝变化较大，局部纹理变软。将全白首帧和全黑后续帧送入双强度均为 1 的锁定器，编码前逐帧检查输出。后续 492 帧的 75,731,161 个实测静态像素中有 59,488,537 个通过重投影检查。双船可见掩码与反射、泡沫非零掩码的并集共 712,869 个像素采样，写入数为零。该检查只覆盖显式掩码，不保证有损编码后逐像素相等。赤柱只有一栋新增建筑，两栋建筑的独立采样、遮挡和跨段顺序另用合成测试验证。

### 用额外关键帧补齐首帧不可见的区域

可直接复用上一节的引导和生成视频。下面选择第 0 帧和第 492 帧，即 493 帧成片的首尾帧。

```bash
realizer-capture join "$out/sequence.json" data/stanley-multikey.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail --lock-strength 1 --static-strength 0.5 \
  --lock-keyframe 492 --static-fallback-scale 0.5
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" \
  data/long-world.mp4 data/stanley-multikey.mp4
```

- `--lock-keyframe` 使用从 0 开始的全片索引。首帧自动加入，后续索引须严格递增，跨段共享帧只计一次。三帧方案使用 `--lock-keyframe 246 --lock-keyframe 492`。必须开启建筑或实拍锁定。
- 指定额外关键帧时先遍历拼接结果，缓存选定时刻的过渡后、锁定前画面和可见性数据。第二遍执行重投影和编码。不指定时仍单遍处理。首帧保持原样，其余时刻按关键帧顺序逐像素取第一个通过检查的来源，每个像素只混合一次。未来帧可补足先前画面，适用于离线制作。
- 建筑仍要求同栋同面，使用完整建筑锁定强度。实测点在每个来源独立检查深度，补充来源的混合强度为 `--static-strength` 乘以 `--static-fallback-scale`（大于 0 且不超过 1，默认 0.5）。上例首帧权重为 0.5，末帧补充权重为 0.25。全部来源都失败时保留当前像素。

赤柱实测沿用上节指标。覆盖率分母为首帧之后的实测静态像素采样总数，不包含缺测和新增建筑。用不同纯色标记各关键帧来源，记录通过检查的像素数。各方案的塔楼全片最大模板偏移均为 0 px，双船保留命中均为 325/336。

| 关键帧索引 | 实拍补充倍率 | 实测覆盖率 | 静态色差 | 街区帧差 | 接缝变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | — | 78.55% | 4.824 | 1.510 | 0.885 |
| 0、492 | 1 | 89.06% | 4.612 | 1.489 | 1.003 |
| 0、246、492 | 1 | 91.08% | 4.555 | 1.528 | 1.045 |
| 0、492 | 0.5 | 89.06% | 4.717 | 1.478 | 0.879 |
| 0、246、492 | 0.5 | 91.08% | 4.676 | 1.494 | 0.905 |

本镜头选首尾帧、补充倍率 0.5。末帧补充 7,954,200 个实测像素采样和 22,723 个建筑像素采样。双船与水面效果掩码内仍无写入。首帧能覆盖的区域不会被后续高质量视角替换。街区灰度图逐帧 Laplacian 绝对值均值从 20.36 降到 19.98，这个值也受噪声和压缩影响，不能据此认定清晰度提升。接缝变化差距很小，结果只适用于这次取景和编码。

### 按视角质量选择实测纹理并增强亮度细节

在双关键帧拼接命令中加入 `--static-detail 0.4` 可复现本镜头的轻度增强版。下例同时打开视角选择和最大强度增强，便于对照。两项默认均关闭，只影响实测静态区域。新增建筑仍使用原始关键帧和同面检查。

```bash
realizer-capture join "$out/sequence.json" data/stanley-qboth.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail --lock-strength 1 --static-strength 0.5 \
  --lock-keyframe 492 --static-fallback-scale 0.5 --static-select --static-detail 1
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" \
  data/stanley-multikey.mp4 data/stanley-qboth.mp4
```

- `--static-select` 需要额外关键帧。先检查四个插值点的可见性与深度，再比较来源。以原始灰度图的 Sobel 梯度幅值估计局部对比度，截断到 32，排除深度不连续的样本，再用 11×11 高斯核平滑。在固定焦距下，用当前相机深度与来源深度之比近似相对采样密度。评分为（局部对比度 + 2）乘以限制在 0.5–2 的深度比。后来的来源得分须超过已选来源的 1.5 倍才能替换。替换时仍按补充倍率与原始当前帧混合，不叠加前一次混合结果。
- `--static-detail` 取值 0–1。在关键帧重投影之前，对灰度与 3×3 高斯平滑结果的差值限幅至 ±12，乘以强度后等量加到三个通道。增强和梯度计算都要求 3×3 邻域深度全部有效，最大深度跨度不超过中心深度的 2%。此操作能加强已有边缘，也可能放大噪声，无法还原源图缺失的纹理。
- 评测新增 `street`，在前述固定街区裁剪范围内统计彩色帧差、灰度 Laplacian 绝对值均值和 Sobel 梯度幅值均值（缩放系数 1/8）。后两项反映局部对比度，也受压缩和噪声影响。帧差包含相机运动，不能直接当作闪烁量。

| 自动选择 | 细节强度 | 梯度均值 | Laplacian 均值 | 街区帧差 | 静态色差 | 接缝变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 关 | 0 | 9.041 | 19.981 | 1.478 | 4.717 | 0.879 |
| 开 | 0 | 9.104 | 20.256 | 1.515 | 4.765 | 0.898 |
| 关 | 0.4 | 9.204 | 20.725 | 1.509 | 4.716 | 0.920 |
| 开 | 0.4 | 9.267 | 20.983 | 1.546 | 4.773 | 0.930 |
| 关 | 1 | 9.461 | 21.950 | 1.559 | 4.734 | 0.949 |
| 开 | 1 | 9.524 | 22.212 | 1.595 | 4.790 | 0.971 |

赤柱 493 帧的各方案塔楼最大模板位移均为 0 px，双船命中 325 或 326 帧（引导片 336 帧）。双开最高强度时，首帧与末帧分别提供 57,272,930 和 10,169,807 个实测采样，总覆盖率保持 89.06%。编码前检查双船及水面效果掩码中的 712,869 个像素采样，变化数为零。本例优先用强度 0.4 并关闭自动选择，保留接近原版的静态色差。若最看重接缝连续性，可沿用未增强版。

### 用相邻视角稳定实测区域的高频细节

在完成双关键帧引导的目录中复用已有视频。下例使用首尾两帧、固定来源优先级和默认实拍补充倍率 0.5。可用相同命令省略 `--temporal-detail` 并更改输出文件名，生成无时序处理的对照版。

```bash
realizer-capture join "$out/sequence.json" data/stanley-t65.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail --lock-strength 1 --static-strength 0.5 \
  --lock-keyframe 492 --static-detail 1 --temporal-detail 0.65
PYTHONPATH=. python examples/eval_capture_temporal.py "$out/sequence.json" data/stanley-t65.mp4
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" data/stanley-t65.mp4
```

`--temporal-detail` 取值 0–1，默认 0，开启时需要正的 `--static-strength`。关键帧混合后，用灰度减去 3×3 高斯平滑结果得到高频分量。按当前相机与实测深度映射到上一帧。只处理有关键帧支持、深度连续且前帧四个插值点均通过深度检查的像素。将重投影后的前帧高频与当前高频之差限制在 ±8，再乘以时序权重，等量加到三个通道。缓存的是本次校正前的高频，避免递归积累。段间共享帧只处理一次，索引中断时丢弃历史。首帧原样输出。

评测脚本可同时传入多个视频。对解码图计算灰度 Laplacian，再将前帧结果重投影到当前视角；误差为相邻帧响应之差的绝对值均值。幅值为当前响应的绝对值均值，相对误差为误差除以幅值。统一按深度连续、相邻帧共同可见的实测区域取样，不按某一方案实际修改的像素取样。赤柱 492 对相邻帧共 38,754,729 个采样。编码、插值和深度误差也会影响指标，不能直接等同于主观闪烁程度。

| 细节强度 | 时序权重 | 对齐误差 ↓ | 幅值 | 相对误差 ↓ | 街区帧差 | 接缝变化 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 4.864 | 18.843 | 25.82% | 1.478 | 0.879 |
| 0.4 | 0 | 5.061 | 19.889 | 25.45% | 1.509 | 0.920 |
| 0.4 | 0.35 | 4.675 | 19.292 | 24.23% | 1.474 | 0.892 |
| 1 | 0 | 5.391 | 21.635 | 24.92% | 1.559 | 0.949 |
| 1 | 0.35 | 5.004 | 20.982 | 23.85% | 1.530 | 0.940 |
| 1 | 0.65 | 4.773 | 20.428 | 23.36% | 1.512 | 0.940 |

本镜头兼顾细节与稳定性时选 1 / 0.65，优先降低绝对误差时选 0.4 / 0.35。两版的塔楼最大模板位移均为 0 px，双船保留命中 325/336。均用实际拼接帧在编码前逐帧核验，双船和水面效果掩码的 712,869 个采样未被改写，核验版与对应成片逐字节一致。远景纹理仍受原始分辨率限制。

### 双向时序融合

在启用 `--temporal-detail` 的拼接命令中追加 `--bidirectional`。沿用上节的主段、重叠段和首尾关键帧，无需重算引导或重新推理。

```bash
realizer-capture join "$out/sequence.json" data/stanley-b65.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail --lock-strength 1 --static-strength 0.5 \
  --lock-keyframe 492 --static-detail 1 --temporal-detail 0.65 --bidirectional
PYTHONPATH=. python examples/eval_capture_temporal.py "$out/sequence.json" \
  data/stanley-t65.mp4 data/stanley-b65.mp4
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" data/stanley-b65.mp4
```

拼接器延迟一帧输出，保留当前帧与相邻帧的未校正高频数据。对前后两帧分别重投影并检查深度，各自将高频差限制在 ±8。两侧通过时取平均，只有一侧通过时只用该侧，两侧都失败时不校正。首帧保持原样，最后一帧只用前帧。跨段的共享帧仍只输出一次。省略该开关时沿用原单向模式。

时间评测保留前帧映射到后帧的指标，另报告反向映射误差、两方向总绝对误差除以总采样数的 `symmetric_mae` 和两方向总绝对误差除以总幅值的 `symmetric_relative_error`。下表对应赤柱全片正向 38,754,729 个、反向 38,847,896 个有效采样。幅值列沿用正向采样，便于与上节比较。

| 模式 | 细节 / 时序权重 | 正向误差 | 反向误差 | 综合误差 | 综合相对误差 | 幅值 | 接缝变化 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 关闭 | 1 / 0 | 5.391 | 5.434 | 5.413 | 25.03% | 21.635 | 0.949 |
| 单向 | 0.4 / 0.35 | 4.675 | 4.762 | 4.718 | 24.43% | 19.292 | 0.892 |
| 双向 | 0.4 / 0.35 | 4.675 | 4.730 | 4.703 | 24.36% | 19.306 | 0.886 |
| 单向 | 1 / 0.65 | 4.773 | 4.896 | 4.834 | 23.60% | 20.428 | 0.940 |
| 双向 | 1 / 0.45 | 4.866 | 4.922 | 4.894 | 23.59% | 20.752 | 0.930 |
| 双向 | 1 / 0.65 | 4.668 | 4.727 | 4.698 | 23.12% | 20.320 | 0.934 |

本镜头推荐双向 1 / 0.65。与同权重单向版相比，综合误差下降约 2.8%，高频幅值降低约 0.5%。若优先减小接缝变化，可用双向 0.4 / 0.35。两版分别有 17,562,624 和 8,222,204 个像素采样受到时序校正，全部在有效实测区域内。编码前检查 712,869 个船只与水面效果掩码采样，全部保持原值，核验视频与对应成片逐字节一致。两版塔楼最大模板位移均为 0 px，双船命中均为 325/336。此对照无法排除未标注运动或近深度遮挡带来的局部拖影。

### 真实移动相机验证

使用原始赤柱航拍视频和同一坐标系的位姿、稠密点云。这个实验直接处理去畸变的实拍画面，不生成 FastH3 视频，也不从关键帧替换纹理。对照组只重编码，单向和双向组分别对相同输入执行相邻帧高频校正，三组都使用相同编码参数。许可及来源见上文「来源」。

```bash
world=data/stanley
realizer-capture reference "$world" "$D/work/source/stanley.webm" data/drone-ref \
  --start 200 --segments 4
OPENBLAS_NUM_THREADS=1 realizer-capture guide "$world" data/drone4 \
  --start 200 --segments 4 --match-reference --lock-static
for w in 0.15 0.35 0.65; do
  OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python examples/eval_capture_flight.py \
    "$world" data/drone4/sequence.json data/drone-ref "data/flight$w" --weight "$w"
done
```

原片为 25 fps，输出为 24 fps。默认引导使用连续采样时刻。`--match-reference` 使用与参考片解码一致的最近整数帧号，再在标定位姿间插值。四段共享边界，实际取样的五个边界为 200、328、456、584 和 712。第 493 帧的连续时刻为 712.5，按最近偶数取 712。按上游尺度，标定中心累计移动约 508.44 米。脚本核对全部分段的时序、相机内外参和深度数据，拒绝带编辑或未对齐的引导。

实拍画面用双向光流独立跟踪每段首帧上的测量点。每个时刻至少 12 个匹配且匹配比例达到 10% 才有效。四段分别有 30、33、36、36 个有效时刻（每段 36 个），有效时刻投影误差中位数的段内均值为 0.940、0.900、0.944、0.836 px。未达到门槛的 9 个时刻未计入均值。

493 帧中有实测深度的像素占 43.88%，通过 3×3 深度连续性检查的占全片 26.68%。按正向 24,401,888 和反向 24,574,283 个共同可见采样计算下表。综合误差、综合相对误差和幅值定义沿用上节。输入色差是编码前相对去畸变参考片的全画面逐通道绝对差均值。

| 处理 | 综合误差 | 综合相对误差 | 高频幅值 | 输入色差 |
| --- | ---: | ---: | ---: | ---: |
| 重编码对照 | 34.387 | 71.97% | 47.722 | 0 |
| 单向 0.15 | 33.159 | 71.21% | 46.479 | 0.097 |
| 双向 0.15 | 33.058 | 71.13% | 46.416 | 0.100 |
| 单向 0.35 | 30.139 | 68.72% | 43.687 | 0.280 |
| 双向 0.35 | 29.906 | 68.51% | 43.594 | 0.282 |
| 单向 0.65 | 26.962 | 65.71% | 40.765 | 0.500 |
| 双向 0.65 | 26.318 | 65.01% | 40.433 | 0.511 |

本段建议以双向 0.35 为起点。相对重编码对照，综合误差降低 13.0%，幅值降低 8.7%；相对同权重单向处理，综合误差仅降低 0.8%。0.65 的误差更低，同时损失约 15.3% 的高频幅值。优先保留原片纹理可用 0.15。

各组的 `audit.json` 统计编码前的逐像素变化，`report.json` 另含重编码后的评测。六组处理均无写入深度连续区域之外的像素。这里没有合成船只或水面效果掩码，实测点中仍可能存在运动物体。误差还受遮挡、光照、压缩、插值和标定精度影响，不能把全部下降归为消除闪烁，也不宜与固定底图实验的绝对值直接比较。

### 在真实航拍轨迹上生成塔楼和双船

赤柱原片前段尚未拍到码头，改从源帧 343 开始，使用三个主段和两个重叠段。源帧边界为 343、471、599、727，累计航程约 379.49 米，成片共 370 帧。复用原片标定和上一节的环境变量。

```bash
out=data/fly3
realizer-capture reference "$world" "$D/work/source/stanley.webm" data/fly-ref \
  --start 343 --segments 3
OPENBLAS_NUM_THREADS=1 realizer-capture guide "$world" "$out" --start 343 \
  --segments 3 --bridges --background data/fly-ref --match-reference --reference-overlay \
  --edit examples/capture/boat-flight.json --anchor-object Launch --anchor-object Ferry \
  --lock-object Pier_tower --lock-static
for part in "$out"/segment-* "$out"/bridge-*; do
  python engine/h3_geometry_guide.py "$part/manifest.json" "$part/sweep.safetensors" \
    --anchor-strength 1 --anchor-sweep --with-transport
done
unset H3_GEOMETRY_GUIDE
export H3_GEOMETRY_SEQUENCE="$PWD/$out/sequence.json"
export H3_GEOMETRY_BRIDGES=1
```

`--reference-overlay` 要求背景参考片、`--match-reference`、原始移动相机和仅新增物体的编辑。原有可见测量点以及缺测区域直接取校正后的当帧实拍颜色，保留原有深度和质量。新增建筑、移动船体仍按深度测试决定可见性，水面效果只写入允许的缺测背景。该模式不支持移动或删除原有建筑、太阳重打光或改变相机。实拍底图只约束引导与参考帧，FastH3 仍可重新绘制画面。

启动上文的 FastH3 FL2VA 服务，检查三个主段和两个重叠段均已加载。使用 8 步、种子 3103、末帧参考混合 0.65。如下提示词和命令用于连续生成、水面处理及拼接。

```bash
prompt='Photorealistic single continuous aerial shot at Stanley, Hong Kong. A drone flies steadily backwards away from the beach and out over the bay, widening the view. A stationary orange waterfront tower recedes with the shoreline. A white motorboat with a cyan roof travels left to right while a white ferry with a pink roof travels right to left. The boats pass one another and leave narrow wakes. Stable hillside buildings, detailed green trees, daylight, realistic water. No cuts. Silent, no music.'
PYTHONPATH=. python examples/render_capture_sequence.py "$out/sequence.json" \
  --url http://127.0.0.1:8003 --mix 0.65 --bridges --prompt "$prompt"
for part in "$out"/segment-* "$out"/bridge-*; do
  python -m realizer.film_finish "$part/continued.mp4" --water "$part" \
    --water-reflection 1 --water-foam 0.85 --out "$part/finished.mp4"
done
realizer-capture join "$out/sequence.json" data/stanley-fly-guide.mp4
realizer-capture join "$out/sequence.json" data/stanley-fly-cut.mp4 --clip finished.mp4
realizer-capture join "$out/sequence.json" data/stanley-fly-detail.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail
realizer-capture join "$out/sequence.json" data/stanley-fly-facade.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail \
  --lock-strength 1 --lock-keyframe 185 --lock-keyframe 369
realizer-capture join "$out/sequence.json" data/stanley-fly-stable.mp4 --clip finished.mp4 \
  --bridge-clip finished.mp4 --bridge-mode detail \
  --lock-strength 1 --lock-keyframe 185 --lock-keyframe 369 \
  --static-strength 0.35 --static-detail 0.4 --temporal-detail 0.35 --bidirectional
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" \
  data/fly-ref/reference.mp4 data/stanley-fly-{guide,cut,detail,facade,stable}.mp4
```

#### 远景双船与合成对照

最后一个主段的船体投影最小只有数十个像素，船顶色块检测在该段的引导片上也没有双船同时命中。补充 `both_template_samples` 和 `both_template_hits`。每段排除首尾帧，两船可见掩码各至少 12 像素且模板有纹理时才计入。分别截取当帧引导中的船体外接框，在预期位置周围 12 像素内搜索，要求两船各自的匹配相关系数至少 0.6 且偏移不超过 3 像素。这是局部外观一致性指标，利用已知位置，也可能匹配到背景或邻船。三段分别有 95、121、79 个可评测时刻。

额外合成实验在稳定版上按深度测试后的船体可见掩码，以 85% 权重混入对应引导片像素。它无法消除掩码外的残影。强度 0 为相同编码次数的对照。合成版得分只反映后期贴合程度，不能作为生成模型的独立跟踪成绩。

```bash
PYTHONPATH=. python examples/finish_capture_boats.py "$out/sequence.json" \
  data/stanley-fly-stable.mp4 data/stanley-fly-control.mp4 --strength 0
PYTHONPATH=. python examples/finish_capture_boats.py "$out/sequence.json" \
  data/stanley-fly-stable.mp4 data/stanley-fly-composite.mp4 --strength 0.85
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" \
  data/stanley-fly-{control,composite}.mp4
```

| 版本 | 两处接缝变化均值 | 接缝邻域峰值均值 | 分段双船模板命中 | 双船合计 |
| --- | ---: | ---: | --- | ---: |
| 未编辑实拍 | 3.71 | 5.54 | 0 / 0 / 0 | 0 |
| 三维引导 | 4.20 | 5.72 | 95 / 121 / 79 | 295 |
| FastH3 直接拼接 | 6.81 | 6.81 | 54 / 1 / 2 | 57 |
| 重叠段 detail | 2.71 | 5.12 | 51 / 1 / 2 | 54 |
| 重叠段与塔楼锁定 | 2.71 | 5.10 | 51 / 1 / 2 | 54 |
| 稳定版（再加实测纹理和双向时序） | 2.52 | 4.37 | 53 / 1 / 2 | 56 |
| 稳定版重编码 | 2.54 | 4.38 | 51 / 1 / 2 | 54 |
| 稳定版加船体合成 | 2.55 | 4.40 | 94 / 121 / 78 | 293 |

三个主段中点共有 9,375 个未编辑点，后两个中点相对首个中点的局部颜色平均绝对差从直接拼接的 12.16、19.57 降到稳定版的 9.74、15.69，实拍参考为 7.63、11.39。稳定版的塔楼模板相关系数中位数逐段为 0.628、0.500、0.369。最大模板偏移 52.8 px，远景相关性低，无法将其直接解释为实际位移。第一段青色船有 14 帧完全不可见，第三段粉色船有 1 帧完全不可见。稳定版在不可见时刻仍有 4 帧检测到对应色块。双船合成在 78,099 个可见像素采样中改变了 78,092 个，掩码外未直接混入引导像素。远处建筑仍可能变形，画面中也可能新增无关船只。

### 在 FastH3 去噪结束前保留局部引导

沿用上一节的航线、参考帧、提示词和种子。编码时加 `--late-anchors`，从各船的可见掩码和塔楼的稀疏像素索引生成权重。每个 32×32 图块内单独标记四个 16×16 单元，合并前后各一个潜帧的覆盖范围，外围一圈权重为核心的 35%。`--late-strength` 指定整个去噪过程中的局部权重下限，其他区域照常在 0.88 释放。取 1 时核心单元在最后一步直接采用引导视频的 VAE 潜变量，仍会受到解码和压缩影响。默认值 0 保持原有行为，旧引导文件也可以使用。非零值要求开启几何引导，不能与 `structure_mix` 或 `transport_mix` 同用。

复现时在新目录执行上节的引导生成，在启动服务前将编码循环改为以下命令。保留每段的 NPZ 文件。本次实验复用了原先编码的潜变量，向独立副本添加同一函数生成的 `late_anchors` 张量。

```bash
for part in "$out"/segment-* "$out"/bridge-*; do
  python engine/h3_geometry_guide.py "$part/manifest.json" "$part/sweep.safetensors" \
    --anchor-strength 1 --anchor-sweep --with-transport --late-anchors
done
```

按上节设置序列和过渡段环境变量并启动服务。三组均只用 `detail` 拼接，跳过水面处理、静态纹理、塔楼锁定和船体像素合成。

```bash
for pair in continued:0 late55:0.55 late100:1; do
  name=${pair%:*}
  PYTHONPATH=. python examples/render_capture_sequence.py "$out/sequence.json" \
    --url http://127.0.0.1:8003 --mix 0.65 --bridges --prompt "$prompt" \
    --name "$name" --late-strength "${pair#*:}"
  python -m realizer.film_capture join "$out/sequence.json" "data/stanley-$name.mp4" \
    --clip "$name.mp4" --bridge-clip "$name.mp4" --bridge-mode detail
  PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" "data/stanley-$name.mp4"
done
PYTHONPATH=. python examples/eval_capture_temporal.py "$out/sequence.json" \
  data/stanley-{continued,late55,late100}.mp4
```

三个主段的核心单元分别占时空网格的 2.33%、1.22%、0.90%，含外围一圈分别为 5.76%、3.38%、2.94%。这些比例只描述直接施加权重的范围，模型可通过注意力和解码影响周围区域。双船模板评测排除每段首尾帧，要求两船各有至少 12 个可见像素，模板相关系数均达到 0.6，且各自偏移不超过 3 px。结果衡量的是局部外观与引导的吻合度。

| 局部强度 | 分段双船命中 | 合计 / 295 | 遮挡时颜色误检 | 塔楼橙色框中心偏移中位数 | 两处接缝变化均值 | 实测表面双向时序 MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 51 / 1 / 3 | 55 | 5 | 4.53 px | 2.86 | 20.74 |
| 0.55 | 66 / 16 / 18 | 100 | 0 | 2.37 px | 2.97 | 20.69 |
| 1 | 77 / 44 / 45 | 166 | 4 | 1.80 px | 2.81 | 20.65 |

这条航线上，强度 1 对中远景模板的改善最大。但在引导片能按颜色同时定位双船的 90 帧中，三组分别保留 52、52、51 帧。船顶颜色和遮挡仍需单独检查，不能由模板命中推断两船身份始终一致。强度 1 时塔楼模板相关系数中位数逐段为 0.723、0.496、0.390，远景仍可能丢失立面细节。仅测了一个种子，默认保持关闭。

### 小船颜色与遮挡复核

在上节的 `--late-strength 1` 条件下，尝试在 VAE 编码前增强小船颜色。新选项 `--boat-color-strength` 默认为 0。设一艘船当帧的可见像素数为 A，A ≤ 8 时跳过，否则按 `strength × min(1, (A-8)/16, 100/A)` 将可见轮廓内的 RGB 向该船在编辑文件中的颜色混合。像素很少时减弱增强，大船则保留更多原有明暗。强度 1 会将 24 至 100 像素的小船在编码输入中涂成单色，可能牺牲白色船壳和纹理。首尾参考图、评测用的 `guide.mp4` 和生成后的画面都不执行这一步。

在上节相同的引导目录副本中重新编码，使用新的输出路径。将服务的 `H3_GEOMETRY_SEQUENCE` 指向该副本的 `sequence.json`，启用重叠段并重启服务。保留上节的提示词和生成参数。

```bash
for part in "$out"/segment-* "$out"/bridge-*; do
  python engine/h3_geometry_guide.py "$part/manifest.json" "$part/sweep.safetensors" \
    --anchor-strength 1 --anchor-sweep --with-transport --late-anchors --boat-color-strength 1
done
# 服务加载上述五份引导后再运行以下命令
PYTHONPATH=. python examples/render_capture_sequence.py "$out/sequence.json" \
  --url http://127.0.0.1:8003 --mix 0.65 --bridges --prompt "$prompt" \
  --name color100 --late-strength 1
python -m realizer.film_capture join "$out/sequence.json" data/stanley-color100.mp4 \
  --clip color100.mp4 --bridge-clip color100.mp4 --bridge-mode detail
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" \
  data/stanley-{continued,late100,color100}.mp4
```

`both_colors_in_mask` 在双船模板评测的有效帧中分别检查两艘船的可见轮廓。各船至少有 6 个像素符合原有 HSV 范围，且多于另一艘船的颜色像素，才记为同时命中。两船均以对方颜色占优且达到同样门槛时计入 `both_colors_swapped`。两者都未命中的帧可能缺少足够的颜色信息。`both_colors_and_templates` 要求颜色和模板在同一帧均匹配。上述像素计数不要求连通，原来的 `both_within_8px` 仍按固定搜索区域中最大连通色块的中心计分。

完全不可见时，原有 `leaks` 统计整个搜索区域中至少 6 个连通像素的同色色块。新增 `projected_leaks` 按当帧位姿单独投影未受遮挡的船体，向外扩展 8 px，仅统计这个范围内达到相同连通面积的色块。上节局部引导的 4 帧青色报警均在投影范围以外。两项均为颜色检测，不能排除灰白残影。

全强度着色让船壳趋于单色。为保留原有明暗，另做一组后期对照。使用两次生成的同轨迹、同帧率成片，只在可见船体掩码内混合 YCrCb 的 Cr、Cb，保留局部引导版的 Y。转换回 RGB 时可能发生截断，视频重编码仍会改变部分像素。指定 `--chroma-source` 后不读取引导片 RGB。须自行保证两次生成的相机和时间线一致，脚本检查帧数、尺寸和帧率。强度 0 单独衡量重编码的影响。

```bash
for pair in 0:0 55:0.55 100:1; do
  PYTHONPATH=. python examples/finish_capture_boats.py "$out/sequence.json" \
    data/stanley-late100.mp4 "data/stanley-chroma${pair%:*}.mp4" \
    --chroma-source data/stanley-color100.mp4 --strength "${pair#*:}"
done
PYTHONPATH=. python examples/eval_capture_sequence.py "$out/sequence.json" \
  data/stanley-chroma{0,55,100}.mp4
```

| 版本 | 双船轮廓内颜色命中 | 双船模板命中 | 同帧均命中 | 分段同帧均命中 | 全区报警 / 投影附近报警 |
| --- | ---: | ---: | ---: | --- | --- |
| 未编辑实拍 | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 |
| 局部引导 100% | 51 | 166 | 51 | 51 / 0 / 0 | 4 / 0 |
| 编码前着色 100% | 259 | 25 | 24 | 24 / 0 / 0 | 0 / 0 |
| 仅重编码 | 52 | 165 | 52 | 52 / 0 / 0 | 4 / 0 |
| 色度混合 55% | 155 | 134 | 94 | 60 / 30 / 4 | 4 / 0 |
| 色度混合 100% | 225 | 86 | 75 | 58 / 14 / 3 | 4 / 0 |

在 295 个有效帧中，55% 色度混合的联合命中最多，但比仅重编码少了 31 帧模板命中。第三段仅 4/79 帧通过联合检查。各版均未检出两船同时交换颜色，颜色缺失时无法确认身份。接缝均值从仅重编码的 2.82 变为 2.83，双向时序 MAE 均约 20.39。以上只覆盖一条航线和一个种子，未改变默认流程。

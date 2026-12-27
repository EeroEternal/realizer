# 从 Higgsfield 到 Realizer 的镜头控制

[用户提供的分析](https://docs.google.com/document/d/1h8BslO3hHhBpXGQwRA9O5MSbQG23MTO-GVAVP15BgWc/edit?usp=sharing) 包含 Gemini 对内部架构的推演。[Higgsfield Cinema Studio 官方说明](https://higgsfield.ai/creator-hub/help-center/tools/how-do-i-use-cinema-studio) 可以核实镜头设置、运镜、角色与场景复用等产品能力。公开说明不足以确认具体的轨迹注入算法、身份训练方案、路由权重或推理成本。

## 导演如何使用

在首页的「创建视频」中展开「镜头与参考」。不选择镜头或图片时，原提示词直接提交。连续生成时，摘要显示上次的选择。切换影片前点击「清除镜头与参考」。刷新页面会清除临时选择和密钥。点击「保存参考图」后，人物和场景原图存放在本浏览器的 IndexedDB，后续从「本机素材库」选择或删除。清除网站数据也会移除素材。

| 拍摄意图 | 建议设置 | 检查结果 |
| --- | --- | --- |
| 交代老北京街巷 | 24mm，后拉揭景，上传街景图 | 城门、店铺与街道纵深是否保持，边缘人物是否拉伸 |
| 跟随士兵穿过人群 | 35mm，侧向跟拍，复用人物和街景 | 脸、衣领和装备是否一致，步态是否自然，遮挡后是否换脸 |
| 英文对白近景 | 85mm，固定机位，重复使用人物图 | 唇部是否清楚，逐句检查口型与声音同步 |
| 接续上一镜 | 在播放器点击「接拍下一镜」，片尾过暗时最多回退 2 秒。也可以暂停后点击「从当前画面接拍」 | 检查切点前后主体位置、运动方向和速度 |

## 实现边界

- 本地的 realizer/context_ir/shot_control.py 定义镜头参数，condition_compiler.py 编译下游条件，film_router.py 提供镜头路由。云端单镜头页面复用 movement 和 lens_mm 的概念，直接走 H3，未启用多供应商自动切换。
- cloud/shot.mjs 将镜头和焦距转换成文字指令。模型可能偏离选择。需要精确几何和轨迹时，先在 Blender 设定机位并渲染首尾帧。两端画面不能锁定中间路径。
- 按 [MiniMax H3 V2 文档](https://platform.minimax.io/docs/api-reference/video-generation-v2-create)，人物与场景按顺序使用 reference_image，保留用户画幅。首尾帧使用 first_frame 和 last_frame，画幅随图。两种模式互斥。图片发送给所选区域的 MiniMax，页面不把图片写入本地任务历史。参考图有助于保持外观，无法保证身份一致或修正口型。
- 对比验证时，固定提示词、模型、时长、画幅和分辨率，分别测试原始输入、仅运镜、仅人物与场景、两者组合。每组多次采样，盲评角色一致性、镜头执行、步态和口型，记录每条可用素材的实际花费。接口测试只验证请求构造。

## 云端单镜头与 AI 导演

- 「创建视频 → 镜头与参考」上传人物主图，再填写名字、造型和最多两张补充照。「保存参考图」写入本机素材库。「导出角色」生成包含原始照片的 JSON，可在另一浏览器用「导入角色」恢复。该文件不含密钥。照片是多图参考条件，角色外观仍要人工核对。
- 「创建视频 → AI 导演」可选 3、4 或 6 镜。点击生成分镜，单独调用一次 MiniMax 文本模型。点击其中一镜可编辑，视频每镜单独确认。分镜草稿仅在当前页，关闭前请下载预演计划。选择「生成设置 → 按镜头自动选」后，面部参考、对白、长镜头及复杂运动倾向 H3 标准版，其余倾向快速版。页面在提交前显示选定模型。无自动重拍。
- 播放器「画面检查」在浏览器内等距抽样 7 帧，检查亮度和近似静帧。画面检查可能漏过短暂闪烁，也可能把长静镜误判为异常。另行确认「AI 评审」才会将拼图发送给 MiniMax，按账户计费。评审看不到声音和未采样帧，不能证明唇音同步。
- [MiniMax 多模态接口](https://platform.minimax.io/docs/api-reference/text-openai-api) 用于分镜和可选的拼图评审。密钥只留在当前页面，刷新后需重新输入。

## 本机预演和后期

网页下载的 JSON 内含替身和相机参数，适合检查运动、焦距和构图。安装 Realizer 后可运行以下命令，输出目录需为新目录。

```bash
realizer-film realizer-previs.json --previs-only --blender /path/to/blender --out ./preview
```

每镜会生成 stage.blend、trajectory.json 和首中尾三张预览。camera.path 支持 locked、push、pull、track、orbit、crane，默认 manual 沿用已有 start 和 end。travel_m 指位移米数，arc_deg 指环绕角度。轨迹按 24 fps 写入 Blender。导出时不会附带原始参考照片或 API 密钥，文字提示可能包含角色描述。H3 只接收所选图片和文字，无法逐帧保证遵守 Blender 轨迹。

在本机 Film 项目的 JSON 中按需设置以下字段，默认关闭。

```json
{
  "color_grade": {"scene_match": 0.7},
  "sound": {"auto_align": true}
}
```

同场景参考第一条具有足够中间调的片段，对每镜抽样 7 次，按 YUV 通道中位数进行有限偏移。无场景编号的镜头作为一组处理。明暗风格有意不同的段落应设置不同场景编号。调整记录在时间线 cuts 的 color_match 中。

auto_align 对单人对白执行已有的口型时间分析，证据不足时保留原时间。对单独录制的英语或其他语言对白，可使用下面的命令。需要安装 performance 可选依赖并提供 MediaPipe 人脸模型。输入应为固定帧率、单人说话的短镜头，独立对白从视频零时刻起算。

```bash
realizer-performance shot.mp4 --dialogue isolated.wav --model face.task --out timing.json --aligned aligned.mp4
```

新文件保留原视频画面，只带调整后的独立对白，环境音须在混音时另加。原文件保持不变。分析置信度不足时拒绝输出校正版。该操作用于整段音轨对齐，不能重建嘴形或修复随时间变化的语速偏差。

## 本地角色档案与英语对白

按[表演分析指南](performance.md)安装并验证 face.task。角色工具需要 performance 和 studio 可选依赖。每份档案只能使用同一位演员的授权素材，至少提供三个不同的清晰单人样本。优先使用不同角度、光照下的短片。默认在 data/models 查找模型，也可设置 REALIZER_MODEL_DIR。

```bash
uv run --extra performance --extra studio realizer-identity data/front.mp4 data/side.mp4 \
  --name 米勒 --appearance '年轻士兵，短棕发，方下巴' --costume '橄榄绿衬衫' --out data/miller
```

在网页的「创建视频 → 镜头与参考 · 自定义人物 → 导入角色」选择 web-actor.json，再从本机素材库选择。此文件包含人像和文字，请按个人素材保管。网页只读取参考照和描述。本地项目可以直接引用档案，路径相对于项目文件。

```json
{
  "title": "道别",
  "actors": {"米勒": {"profile": "miller/actor.json"}},
  "shots": [{"prompt":"米勒从车窗探头道别", "cast":{"米勒":{}}, "takes":1}]
}
```

档案包含按视角选择的照片和局部外观 PCA 模型，生成时使用参考照，H3 权重保持不变。单人镜头会记录 local_identity。该分数受角度和光照影响，不能解释为身份概率。至少两帧可用时取中位数。先检查 samples，再决定是否为单镜设置 min_local_identity（0 至 100）。显式设置门槛后，证据不足也会淘汰该条。

已知准确英文台词时，可以对单人固定帧率近景进行音素对齐。仅在有足够嘴部细节时微调开合和收圆。输入应为独立对白。输出只有对白音轨，环境音需后期混入。

```bash
realizer-performance shot.mp4 --model data/models/face.task --dialogue isolated.wav \
  --transcript "See you around, old friend!" --aligned corrected.mp4 --out alignment.json
```

## 逐镜选路

```bash
realizer-film data/project.json --route omni h3 sand --dry-run --out data/preview
```

检查 report.json 内每镜的 backend、plan 与参考素材。去掉 --dry-run 并使用新输出目录后会实际提交。h3 和 sand 使用外部服务，可能收费并传输素材。仅使用本地服务可指定 --provider omni。未指定供应商时默认模拟。

选路按镜头特征和允许列表执行。对白特写优先 h3，运动镜头优先 omni，长镜头和环境镜头优先 sand。显式时间调度优先使用兼容的 omni。续拍使用原配置和 --resume，待确认任务不能切换供应商重发。外部任务不保证应用随机种子，检查 seed_applied 字段。

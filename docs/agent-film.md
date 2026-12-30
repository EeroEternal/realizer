# Agent Film：从剧本到验收成片

`realizer-agent-film` 是 Agent 导演驱动的电影流水线。输入只有一个剧本文件；Agent 负责拆解角色、场景和分镜，再规划人物/场景参考图与每镜首尾帧，图片模型生成后由 Agent 逐张审核；通过后 Agent 再结合首尾帧写视频提示词；生成后由 Agent 直接拿到视频路径，用 shell/ffmpeg 自行抽帧验收，必要时重拍。所有镜头都带首帧 + 尾帧调用支持 `fl2va` 的视频后端；任一图片 3 次尝试仍不被接受时整次运行暂停并写入报告。

## 共享工作流引擎与控制策略

自动命令行和 Studio 使用 `realizer/workflow/` 中的同一套阶段与状态：`WorkflowState` 保存分镜、参考图、逐镜关键帧、提示词、视频 attempts、接受状态以及 gate/pause；外部 Agent、Seedream、视频生成、技术检查和合成都通过 ports 接入。宿主持有凭据、任务和持久化，引擎不启动 HTTP 服务或浏览器。

共同阶段为 `plan_scene → references → 每镜 keyframes → plan_shot → generate/review video → accept → mix`。各阶段是独立命令；`AgentFilmRunner` 负责自动推进，`ProjectService` 把命令映射为 Studio API/job。两种策略的差别如下：

| 策略 | 自动推进与验收 | 关键帧 | 停止点 |
| --- | --- | --- | --- |
| `AutoPolicy` | 自动运行全部阶段；技术与 Agent 评审通过时自动接受，按既有规则重拍 | 每镜固定 `first_last`，视频始终发送首帧和尾帧 | 图片 3 次尝试失败、连续来源缺失或视频最终失败时暂停/失败，保留报告 |
| `StudioPolicy` | 分镜后只自动执行已配置的参考图阶段；提示词、视频、接受与合成都由用户显式触发 | 每镜单独选择 `first_last` 或 `first_only` | 参考图和关键帧成功后分别停在 `references_reviewed`、`keyframes_reviewed`，视频评审后停在 `video_acceptance` |

Studio 的图片阶段 job 可以以 `succeeded` 结束，同时项目状态为 `awaiting_user`（或图片重试耗尽时为 `paused`）。**到达参考图/关键帧 gate 不会创建视频 attempt、启动视频 job 或生成 master。** 编辑提示词与重试也是两个显式操作；单张参考图或单个首/尾帧的重试保留其他无关素材，被替换素材的下游关键帧/视频按依赖关系失效，也不会自动串联后续阶段。

## Studio：手动控制的工作区

Web 服务提供 **`/studio`**，也可从 `/` 顶部导航进入。它通过 `ProjectService` 使用上述共享引擎，把自动运行器拆成由人逐步确认的项目工作区：

1. 在“剧本”页创建项目并保存剧本，手动点击“生成分镜”。已有分镜/生成结果的替换需要确认，旧项目与镜头会先归档。配置图片模型后，参考图阶段接着运行并停在参考图 gate；此时不会生成关键帧或视频。
2. 在“演员与参考”页检查每张参考图及审核结果。可以编辑单张提示词、保存后重试，或继续到镜头选择；继续只切换工作区，不启动新 job。
3. 在“镜头设计”页直接编辑，或使用右侧 Agent 聊天。Agent 只返回修改提案和 diff；点击“应用修改”后才通过当前 `base_revision` 提交，绝不会自动应用。
4. 在“视频制作”页对当前镜头显式选择“生成首帧+尾帧”或“仅生成首帧”。关键帧成功后停在逐镜 gate，可查看审核、编辑/重试单帧；点击继续后，分别手动点击“生成提示词”和“生成视频”。每次生成保留一个 attempt，展示视频、联系表、技术检查和 Agent 评审；选择当前版本手动接受，或点击“重拍”生成新版本。
5. 在“成片”页检查已接受镜头摘要，确认每镜都有与当前 `state_revision` 匹配的已接受 attempt、当前提示词且未过期，再手动点击“合成成片”。任务完成后可播放 `master.mp4`、查看 `master.jpg` 海报，并打开该项目的 `/tasks/<project_id>` 报告。

### 首帧-only 与连续镜头

`first_only` 只生成/复用首帧，不生成当前镜头尾帧，视频请求使用 `fl2va` 但只发送 `first_frame`。硬切镜头直接生成首帧；`continue_previous`/`from_shot` 镜头优先复用来源镜头**已生成并审核的尾帧**，若没有，则复用来源镜头**已接受视频的末帧**。两者都没有时，该命令以明确错误暂停/阻止，不会自动生成替代帧、退回 `t2va`，或启动视频。来源恢复后由用户手动重试。自动 CLI 不使用 `first_only`。

### 旧 Studio 项目兼容

共享工作流字段是对 `project.json` 的增量扩展，旧文件不做一次性破坏性迁移。缺少 `reference_plan`、`reference_assets`、`workflow_*` 和 `keyframes` 的项目仍可读取；既有演员视图和导入图继续作为人工接受的参考素材。`keyframes=null` 的旧镜头保留原来的 `t2va`/`ref2va`/`i2v` 路由与已接受 attempts，仍可直接验收和合成，不会被强制改成新 `fl2va` 流程。只有用户为该镜头显式启动关键帧流程后才使用新路由；旧 attempt 历史保留，是否可选中/接受仍按现有 `state_revision` 与 stale 规则判断。

### 人工验收与重拍

Studio **不自动接受、不自动重拍，也不会在失败后自动重试任务**。Agent 评审在生成后自动运行并展示，但只是人工接受的依据之一：

- 技术检查必须通过，不能用评审覆盖绕过；
- Agent 拒绝或评分低于阈值时，接受需要明确确认 `override_review`；
- “重拍”是用户再次触发生成，旧 attempts 保留；编辑导致旧版本过期后，旧版本不能接受到当前镜头；
- 接受不同的上游版本会使使用其首帧的下游镜头过期，需要重新规划和生成。

### 人物参考图与 `ref2va`

Studio 为每个角色维护一组参考图视图，让不同硬切镜头保持同一个人物和同一套造型：

- 默认四个视图：`front`（正面全身）、`side`（侧面全身）、`back`（背面全身）、`closeup`（面部特写）。在“演员与参考”页可查看缩略图、修改每个视图的生成提示词、单独重新生成、导入 PNG/JPEG（最大 8 MiB）或删除视图；`front` 是 `ref2va` 的生成门槛；`fl2va` 使用首帧，不需要参考图，其余视图可选。
- 参考图由 Seedream（`doubao-seedream-5-5-261028`，TokenHub `/api/v3`）生成，按 `REALIZER_IMAGE_SIZE`（默认 `2K`）请求并关闭水印。`front` 先生成，`side`/`back`/`closeup` 以当前 `front` 作为参考图生成；结果下载到项目媒体目录。单个视图失败只记录该视图的错误，不会自动重试，也不阻塞其他视图或已完成的镜头。
- 新的共享工作流在生成分镜后运行 Agent 参考图规划、Seedream 生成与逐张审核，然后停在 `references_reviewed` gate。不支持共享参考图接口的旧 director 仍走既有图库路径：若已配置图片模型且 `REALIZER_AUTO_GENERATE_REFERENCES=true`（默认），Studio 自动为缺图视图排队一次生成任务。两种路径都不会自动覆盖已有图片（包括导入图）。“生成人物参考图”只补缺图，单视图的“重新生成”才会明确覆盖该视图；已过期（`stale`）但仍有图片的视图也不会自动刷新，需在对应视图手动重新生成或重新导入。
- 配置项：`REALIZER_IMAGE_MODEL=doubao-seedream-5-5-261028`（为空时不会自动排队参考图生成）、`REALIZER_IMAGE_BASE_URL`（默认 `https://ai-tokenhub.com/api/v3`）、`REALIZER_IMAGE_API_KEY`（留空回落到 `REALIZER_LLM_API_KEY`）、`REALIZER_IMAGE_SIZE`（默认 `2K`）。
- “视频制作”页的镜头卡片显示“人物参考图绑定”：每个角色当前可用视图数、缺失或已过期的视图，以及动态计算出的有效视频模式（`fl2va` / `ref2va` / `t2va`）。走 `ref2va` 时，缺少任一角色的当前 `front` 会禁用“生成视频”并指出具体人物；`fl2va` 使用首帧，不因缺少参考图而被阻止。`stale` 视图不计入可用视图，也不会发给当前视频服务。
- 视频路由在真正构造请求时计算，`plan.mode` 只是提示词阶段的建议：有显式或继承首帧的镜头继续 `fl2va`；无首帧且有人物的镜头使用当前参考图走 `ref2va`（发送 `input_references`，不发送首帧）；无人物且无首帧的镜头仍为 `t2va`。
- 参考图变化（生成、导入、删除）会使该人物参与、且没有可用首帧的镜头（即会走 `ref2va` 的镜头）失效：`state_revision` 增加，旧 attempts 不能接受到当前镜头，下游首帧依赖按既有规则递归失效。人物描述或服装变化会把该人物 `source=generated` 的视图标记为过期（保留用户改过的提示词），导入图不会自动过期。
- 一个 H3 `ref2va` 请求最多 12 张参考图（4 个视图 × 3 个人物）；超过时明确报错，要求减少人物或视图，不会静默截断。使用参考图的生成会把参考图路径加入 Agent 评审 payload；自动接受/重拍规则不变。

### H3 与任务约束

- 实际生成需要提前单独启动并配置当前视频服务，或配置可用的远程视频 provider；Studio 不启动/停止视频服务。浏览、编辑和查看任务中心不需要 H3。
- `ref2va` 需要 H3 服务以 `combined` 任务模式启动（vLLM-Omni `--task-type combined`）。只加载 FL2VA 的服务不能处理 `ref2va`，需要将 H3 以 `combined` 模式启动。
- `mock` provider 可离线生成占位媒体用于验证流程，不代表真实 H3 生成质量。
- 每个项目同时只能有一个活动 job；所有项目的 H3 生成由全局锁串行执行。活动 job 期间，冲突的编辑、聊天、生成、接受与合成会返回 409，前端也会禁用对应操作。
- `plan_scene`、`plan_shot`、`generate` 和 `mix` 都是可轮询 job；前端约每 2 秒读取项目状态。轮询失败不会重发原任务。

### Studio 与只读任务中心

项目源状态是 `data/agent-film/<project_id>/project.json`。进行中只有项目文件，没有活动 `report.json`，因此 `/tasks` 不把它当成已完成运行。`mix` 成功后写入 `master.mp4`、`master.jpg` 和兼容的 `report.json`，项目以同一 ID 出现在 **`/tasks` 只读历史视图**；任务中心不提供 Studio 编辑或生成操作。

完成项目仍可编辑。首次后续编辑会把旧项目、成片和报告归档，并撤回活动报告，避免 `/tasks` 展示过期完成版本；重新合成会更新同一项目 ID 的报告，旧版本保留在 `archive/`。

### Studio 回归验证

以下命令从仓库根目录运行，不会启动 H3、真实 Agent 或图形浏览器；H3/Agent 边界由测试替身提供。Node 行为测试必须实际执行，不能用静态检查或跳过代替：

```bash
env NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1 \
  .venv/bin/pytest \
  tests/test_agent.py tests/test_scene.py tests/test_projects.py \
  tests/test_project_store.py tests/test_project_service.py \
  tests/test_project_api.py tests/test_web_studio.py -q
node --test tests/web_studio_behavior.test.js
node --check web/studio.js

# 全量 Python 回归
env NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1 \
  .venv/bin/pytest -q
```

缺少 `ffprobe` 的环境需在结果中单独列出依赖它的既有 CLI 集成测试；Studio focused suite 和 Node 行为测试仍须全部通过。真实 H3 与图形浏览器验收由后续控制器执行，不属于上述离线命令。

## CLI 流程

```text
剧本.txt
  ↓ Agent plan_scene
ScriptPlan:
  characters[]  （id/name/gender/age/appearance/costume/notes）
  scenes[]      （heading/location/time_of_day/weather/style/objects）
    shots[]     （id/beat/characters/duration/dialogue/screen_text/
                 shot_design/prompt_brief/continuity/from_shot/allow_static）
  ↓ Agent plan_references（人物可多视图，场景可多图）
ReferencePlan
  ↓ Seedream 生成 + Agent review_image（每张最多 3 次尝试）
out/references/
  ↓ 逐镜：
     判断首帧来源
       hard_cut / 首镜：生成首帧
       continue_previous / from_shot：复用来源镜头已生成并审核的尾帧
     Agent plan_keyframes（首/尾帧提示词 + 参考图 id）
     校验并补齐本镜人物、场景的必要参考图
     Seedream 生成首帧/尾帧 + Agent review_image（每张最多 3 次尝试）
     Agent plan_shot（附带首帧、尾帧与 shot_context）
  ↓ H3 provider（fl2va：first_frame + last_frame）
take-XX.mp4
  ↓ inspect_clip 技术检查 + Agent review_shot（视频路径，shell/ffmpeg 自行抽帧）
accepted / rejected；rejected 时按 prompt_feedback 改提示词或换 seed 重拍
  ↓ 最多 --retries 次（默认 2），仍失败则 failed 停止
  ↓ 选中片段记录末帧；连续镜头首帧始终使用已生成的 last 关键帧
  ↓ mix / master
master.mp4 + report.json

参考图或任一关键帧 3 次尝试失败：
  report.status = "paused"，写入 report.pause，停止后续镜头与合成，CLI 退出码 1
```

## 参考图、关键帧与 fl2va

### 参考图

- `plan_scene` 之后调用 `plan_references`，为每个出场人物规划至少一个视图（例如正面、侧面、背面、面部特写，可增加自定义视图），并为每个场景规划至少一张场景图；人物和场景的覆盖由运行器硬校验，缺项在生成前报错。
- 参考图用现有 `SeedreamClient` 生成，不传显式尺寸，按 `REALIZER_IMAGE_SIZE`（默认 `2K`）请求。图片保存在 `<out>/references/`，文件名由安全 slug 加全局图片 id 的稳定 hash 构成，例如 `character-wang_miao-front-<hash>.png`；不安全组件和输出路径碰撞会在生成前报错。
- 每个参考图 id 形如 `character:<character_id>:<view_id>` 或 `scene:<scene_index>:<image_id>`；`reference_ids` 只能引用更早生成的图片，未知或前向引用会在生成前报错。人物/场景覆盖必须与 `ScriptPlan` 精确一致，缺失或凭空增加的 owner/index 都不会产生图片费用。
- 每次返回先用 Pillow 完整解码和校验，扩展名来自实际图片格式；HTML、任意字节和截断图片记为失败尝试，不写文件、不送审。每次尝试保存为 `<safe-id>-attempt-NN.<ext>`，接受后复制到 `<safe-id>.<ext>`，因此失败重试不会覆盖历史证据。
- 每张参考图生成后立即由 Agent `review_image` 审核，审核上下文包含完整 `PlanCharacter`/`PlanScene` 与分数线；审核不通过时把 feedback 追加到下一次提示词，最多 3 次尝试。已接受素材会立即写入报告，后续图片暂停不会丢掉它们。

### 关键帧

- 每个镜头在 `plan_shot` 之前调用 `plan_keyframes`，得到首帧提示词（硬切/首镜）、尾帧提示词和选中的参考图 id。
- 全局参考图目录只用于 `plan_keyframes` 规划。运行器对 Agent 选择去重，并补齐本镜每个出场人物至少一张参考图、本镜场景至少一张；生成与审核只收到这个本镜相关目录。未选择的片外人物和其他场景被排除，Agent 显式选择的连续性引用会保留。
- 首帧与尾帧使用同一本镜目录，尾帧额外收到已接受首帧。单次图片请求最多 10 张参考图（尾帧包含首帧），超限会在任何关键帧生成前明确报错，不会静默截断或退回全片目录。
- 硬切镜头和首镜生成首帧 + 尾帧；`continue_previous` 复用上一镜已生成的尾帧，`from_shot` 复用指定镜头的已生成尾帧，这两种连续镜头只生成新的尾帧，且 `first_frame_prompt` 必须为 `null`。来源镜头不存在或没有已生成尾帧时暂停，绝不回退到 `t2v` 或重新生成首帧。
- 首帧和尾帧按 provider 的实际视频比例与分辨率生成：例如 768P 16:9 为 `1344x768`，支持 2K 的 MiniMax 为 `2560x1440`，Sand 16:9 固定为 `1920x1080`。没有明确尺寸映射会报错；Sand 最终视频计划强制沿用关键帧比例。
- 每帧生成后立即以 `kind=first_frame|last_frame` 和实际分数线调用 `review_image`，最多 3 次尝试。尝试图片写入 `first-attempt-NN.<ext>` / `last-attempt-NN.<ext>`，接受后复制到 `<out>/shot-NNN/first.<ext>` 与 `last.<ext>`；每次尝试后的部分状态立即写入 `report.json` 和 `shot.json`。
- 首尾帧在本镜第一次视频生成前固定；视频重拍或提示词修订只重新生成视频，不会重新生成首帧/尾帧。`plan_shot` 会收到首帧、尾帧路径和镜头上下文，提示词必须描述从首帧到尾帧之间的动作与变化。

### fl2va 要求

- 所有自动流程镜头最终都携带 `first_frame` 和 `last_frame` 调用视频后端，报告中的 `effective_video_mode` 为 `fl2va`（内部 `ShotPlan.mode` 仍为 `i2v`）。
- 运行器在 `plan_scene` 之前检查 provider 能力：`seedance`、`sand`、`minimax`、`mock` 通过；本地 `omni` 只支持首帧，会在任何图片生成之前直接报错，避免产生无效图片费用。不支持首尾帧时不会静默退化为 `t2v`/单帧 `i2v`。
- 本流程面向 Seedance `doubao-seedance-2-6-flash-261215`（`fl2va`）；本地 Omni 不支持尾帧输入，不适用于本流程。

## 连续性

`ScriptPlan` 中每镜使用显式连续性：

- `hard_cut`：不继承上一镜；首帧与尾帧都由图片模型生成并审核，视频走 `fl2va`；
- `continue_previous`：首帧复用上一镜已生成并通过审核的 `last` 关键帧，只生成本镜尾帧，视频走 `fl2va`；
- `from_shot`：首帧复用更早某条 shot 已生成的 `last` 关键帧，只生成本镜尾帧，视频走 `fl2va`；用于“插入镜头后回到人物主镜头”。来源不存在时暂停，不回退。

每镜用 `plan_shot` 时，Agent 会收到 `shot_context`（镜头 brief、完整相关人物定义、完整场景定义、对白、屏幕文字、连续性、时长、`first_frame_source`、`effective_video_mode=fl2va`、上一轮验收反馈）和首帧/尾帧路径，必须按已固定的首尾帧写提示词。运行器会在模型返回后强制 `mode="i2v"`、清空不兼容的 `reference_images` / `reference_videos` / `reference_audios` 并写回 `first_frame`/`last_frame`，不会因 provider 解析而降级。

## 验收

图片审核（`AgentDirector.review_image`）：当 OpenCode 运行时无法把图片传给模型时，使用配置的视觉聊天模型直接发送候选图和参考图的 `image_url`，返回相同的 `ImageReview` 契约；其他 Agent 任务仍使用 OpenCode。

图片审核（`AgentDirector.review_image`）：

- 每张参考图、首帧、尾帧生成后立即审核；候选图、提示词、本镜相关参考图路径与上下文都会传给 Agent。参考图上下文包含完整角色/场景定义，关键帧上下文还包含 `shot_id`、`frame`、相关人物外观/服装和场景细节；`kind` 是 `character` / `scene` / `first_frame` / `last_frame`，`policy.accept_score_min` 为实际分数线。
- 返回 `accepted`、`score`、`issues`、`feedback`；`accepted` 且 `score >= --score` 才接受。
- 一次尝试 = 一次图片生成 + 一次 Agent 审核。生成失败、返回非图片字节、审核调用失败或审核结果无法解析都消耗一次尝试并写入 attempt 记录。
- 审核失败时把 feedback 追加到下一次提示词，最多 3 次尝试；仍失败则整次运行暂停（见下节）。
- 参考图不传显式尺寸，使用 `REALIZER_IMAGE_SIZE`（默认 `2K`）；关键帧使用视频配置的比例/分辨率。

视频技术检查（`studio.inspect_clip`）：

- 曝光（mean luma、异常曝光）；
- 运动（near-static 拒绝；`allow_static` 只用于故意静止的插入镜头）；
- 音视频时长差、音频是否存在（允许静音，因为第一版不验证音频内容）；
- i2v 接缝 PSNR（非 mock 后端且首帧存在时）；
- 生成 6 帧 contact sheet（记录和可选参考，不再是 Agent 的唯一视觉输入）。

Agent `review_shot`：

- 拿到 `video_path`，以及可选的 `contact_sheet_path` / `first_frame_path`；用 shell/ffmpeg 自行抽帧检查完整视频；
- 对照 `prompt_brief`、`plan.prompt`、`storyboard_prompt` 和 `technical` 指标；
- 返回 `accepted`、`score`、`issues`、`needs_prompt_revision`、`prompt_feedback`；
- 当前策略**不要求**精确屏幕文字，也不验证对白/音频内容。

通过条件：技术检查通过 && `review.accepted` && `review.score >= --score`（默认 60）。

重拍：

- `needs_prompt_revision=true`：带着 `prompt_feedback` 重新调用 `plan_shot`，再用新提示词生成；
- 否则：同一提示词换 seed 生成；
- 每镜最多 `--retries` 次重拍；仍失败则整个运行停止（符合“失败则停止”的策略），报告记录失败原因。视频重拍不会重新生成首尾帧。

## 暂停

任一参考图或关键帧在 3 次尝试内没有被接受时，整次自动运行暂停，而不是只跳过该图片或该镜头：

- `run` 捕获 `AgentFilmPaused`，设置 `report["status"] = "paused"`，写入 `report["pause"]`，保存 `report.json` 并返回报告；不生成 `master.mp4`，不调用 `mix`，不继续后续镜头。
- `report["pause"]` 字段：
  - `stage`：失败阶段，`reference` / `first_frame` / `last_frame`；
  - `shot_id`、`image_id`、`owner`：失败的镜头/图片 id；
  - `attempts`：失败图片已消耗的尝试次数（通常为 3）；
  - `attempt_history`：完整结构化尝试记录；关键帧暂停时包含本镜此前已接受首帧的历史，生成与审核异常均保留在各自 `error`；
  - `review`：最后一次可用审核结果（JSON）或 `null`；
  - `error`：最后一次具体生成/审核错误或审核拒绝原因，不再是泛化的暂停文案。
- 暂停是本次运行的终态，不实现断点续跑，也不复用已有输出目录；修复问题后必须使用新的 `--out` 目录重新运行。
- 已生成的参考图、关键帧、视频和报告全部保留，便于人工检查失败现场。`references.images[]` 保留暂停前已接受的参考图；`shots[i].keyframes` 保留已接受首帧及首/尾帧全部尝试，未接受的稳定 `last.<ext>` 不存在，但各次 attempt 文件仍可检查。
- CLI 退出码：`complete` 为 `0`；`paused` 为 `1`；`failed`（异常或视频阶段失败）为 `1`；脚本不存在/为空等参数错误为 `2`。`paused` 时终端只打印状态、镜头数、暂停摘要和报告路径，不打印 `master.mp4`。

## 命令

```bash
cd /home/dlb/realizer
# 真实 Seedance fl2va + Seedream 参考图/关键帧（需要配置 Seedance 与图片模型 key）
.venv/bin/realizer-agent-film data/rental_night.txt \
  --out data/agent-film/rental-night \
  --provider seedance --retries 2 --score 60 --max-shots 10

# 或模块入口
.venv/bin/python -m realizer.agent_film data/rental_night.txt --provider seedance

# 离线走通视频流程（mock 视频是测试图案；参考图/关键帧仍需要 Seedream 配置）
.venv/bin/realizer-agent-film examples/agent-film-script.txt --provider mock
```

常用参数：

- `--provider mock|seedance|sand|minimax`：覆盖 `REALIZER_H3_PROVIDER`，必须支持首尾帧；`omni` 虽仍是可解析的选项，但运行会在生成前报错说明不支持 `fl2va`。目标 provider 为 Seedance `doubao-seedance-2-6-flash-261215`。
- `--out PATH`：新输出目录，不能已存在；默认 `data/agent-film/<stem>-<timestamp>`。暂停/失败后重跑必须换新目录。
- `--retries N`：每镜视频最多重拍次数，默认 2；不改变图片阶段固定的 3 次尝试。
- `--score N`：视频与图片审核共用接受分数线，默认 60。
- `--max-shots N`：给 `plan_scene` 的分镜数量约束，默认 10。
- `--seed N`：初始 seed，默认 1101；每次视频尝试的 seed = `seed + (shot_index-1)*100 + attempt`。
- `--style`、`--title`：可选，覆盖分镜中的风格/标题。

图片模型配置（参考图与关键帧）：`REALIZER_IMAGE_MODEL`、`REALIZER_IMAGE_BASE_URL`、`REALIZER_IMAGE_API_KEY`（留空回落到 `REALIZER_LLM_API_KEY`）、`REALIZER_IMAGE_SIZE`（默认 `2K`）。Seedance 使用 `REALIZER_SEEDANCE_API_KEY`（或 `SEEDANCE_API_KEY`）与 `REALIZER_SEEDANCE_MODEL`。

## 输出

```text
<out>/
├── script.txt
├── scene_plan.json
├── report.json
├── master.mp4                 # 仅 status=complete
├── master.jpg                 # 仅 status=complete
├── references/
│   ├── character-wang_miao-front-<hash>.png          # 接受的稳定路径
│   ├── character-wang_miao-front-<hash>-attempt-01.png
│   └── scene-0-wide-<hash>.png
└── shot-001/
    ├── shot.json
    ├── first.png              # 首帧：硬切/首镜生成；连续镜头复用来源尾帧时不新建文件
    ├── first-attempt-01.png   # 每次生成独立保留；审核候选为 attempt 文件
    ├── last.png               # 尾帧：仅在审核接受后由对应 attempt 复制
    ├── last-attempt-01.png
    ├── attempt-01.mp4
    ├── attempt-01.jpg         # 6 帧 contact sheet
    ├── attempt-02.*
    └── selected-last.jpg      # 从入选视频抽取，兼容旧报告/世界状态
```

`report.json` 包含：

- 剧本、Agent 生成的 `scene_plan`、`status`（`planning` / `running` / `complete` / `paused` / `failed`）；
- `references`：参考图计划 `plan` 与已接受图片 `images[]`，每张图片包含 `id`、`kind`、`owner`、`prompt`、`references`、`path`、`review`、`attempts`；
- 每个 shot 的 `plan`、`storyboard_prompt`、`first_frame`、连续性、`effective_video_mode=fl2va`；
- 每个 shot 的 `keyframes`：`first_frame` / `last_frame`（暂停时可部分为 `null`）、`first_source` / `last_source`（`generated` / `previous` / `from_shot`）、`first_prompt` / `last_prompt`、去重后的本镜 `reference_image_ids`，以及带 `frame`、`prompt`、`reference_ids`、独立 `image_path`、可选 `accepted_path`、`review`、`error` 的 `attempts`；
- 每个视频 attempt 的 seed、task、clip、technical、technical_pass、review、accepted、error；
- 最终选中 attempt、selected-last 末帧；
- timeline 和 master 检查结果；
- `paused` 时额外包含 `pause`（`stage` / `shot_id` / `image_id` / `owner` / `attempts` / `attempt_history` / `review` / `error`）。

运行器会在每个阶段、每张接受的参考图和每次关键帧尝试后原子写入 `report.json`（临时文件 + rename），所以暂停或异常时磁盘上的报告包含最近保存的部分状态。


## V3 声音与表演分析（可选）

自动化流程可以在不改动生成逻辑的情况下启用本地声音后处理与表演分析：

```bash
.venv/bin/realizer-agent-film data/rental_night.txt \
  --provider seedance --sound --music warm --performance
```

- `--sound`：读取每镜 `dialogue`，按角色分配本地中文 TTS 声线，在最终 mix 前生成对白；可选 `--music off|warm|bright|mystery` 添加器乐配乐。对白会替换该镜原始音频，其他镜头保留原声；失败时自动回退到无本地声音的合成，并在报告中记录 `sound_warning`。
- `--performance`：每个 H3 take 生成后，用本地 MediaPipe Face Landmarker 分析单人镜头的表情/下颌/视线信号，并把结果写入 attempt 的 `performance`，同时作为 `shot_context.performance` 提供给 Agent review。模型缺失或分析失败不会中断生成。
- `--performance-model`：Face Landmarker 模型路径，默认 `data/models/face.task`。
- 声音与表演分析都依赖可选 extras 和模型；默认关闭，以保持旧自动化流程的行为不变。

`report.json` 的每个 attempt 会额外包含可选的 `performance` 字段；最终 `timeline.sound` 记录本地声音生成结果。

## 任务中心

Web 服务的 `/tasks` 以只读方式列出 Agent Film CLI 运行和已完成 Studio 项目。任务详情展示完整剧本、分页镜头设计、视频提示词、生成结果和 Agent 调用记录；浏览已有运行无需启动 H3。Studio 项目只有在成功合成并写入 `report.json` 后才出现，后续编辑/重新合成的归档与撤回规则见上文。

Agent 调用仅来自运行目录中可选的 `agent_transcript.json`，不会自动补录。该记录可能早于后续 `video_path` 复核并缺少后续复核调用；当前评审以 `report.json` 和“生成结果”页为准。

## 限制

- Agent 直接拿到视频路径，不再通过 `--file` 附件传视频；它可以用 shell/ffmpeg 自行抽取任意密度的帧检查完整视频。它仍不能听音频，对白内容需要 ASR；屏幕小字需要后期文字 overlay；这两项尚未纳入自动验收。
- 角色身份现在来自 `plan_references` 生成并由 Agent 审核的参考图；如果 3 次审核仍不通过，运行暂停而不是静默使用错误参考图。参考图没有外部真实肖像校验，只保证同一运行内的人物/场景一致性。
- H3 对中文小字渲染不稳定；邮件/微信/B超/招聘信息等建议后期合成。
- 首尾帧是每镜固定素材；视频重拍只重新生成视频。目标 provider 是 Seedance `doubao-seedance-2-6-flash-261215`（`fl2va`）；本地 Omni 不支持尾帧，不在本流程支持范围内。
- 运行需要可用的 Seedance/视频 provider、Seedream 图片模型和 Agent runtime；`.env` 中配置对应 key。参考图/关键帧阶段每张图最多 3 次尝试，没有跳过或只重试单张图片的续跑机制。

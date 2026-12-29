# Agent Film：参考图、关键帧与 fl2va 自动化流程设计

## 意图与原因

当前 `realizer-agent-film` 是“剧本 → plan_scene → 逐镜 plan_shot → 视频生成 → 评审 → 重拍/合成”的自动流程。它没有人物参考图、场景参考图，也不生成镜头首尾帧；镜头连续性主要靠上一镜的末帧，硬切镜头则退化为 `t2v`。这会导致人物和场景跨镜头漂移，也没有利用 Seedance 2.6 的 `fl2va`（首帧 + 尾帧）能力。

本次目标是把自动流程升级为：

1. `plan_scene` 后，由 Agent 规划需要的人物参考图和场景参考图，图片模型生成，LLM 审核。
2. 每个镜头先根据镜头设计生成或复用首帧和尾帧，再让 `plan_shot` 参考首尾帧生成视频提示词。
3. 所有镜头统一走首帧 + 尾帧的 `fl2va`。
4. 每张生成图片都经过 LLM 审核；单张图片 3 次仍不通过，就暂停整个自动运行并写入报告。
5. 本次只改自动化 CLI，Studio 保持现状。

## 目标

- 人物参考图按角色需要生成，不固定张数，例如正面、背面、侧面、面部特写，也可以由 Agent 增加其他视图。
- 场景参考图按剧本场景需要生成，一个场景可以有多张不同内容或角度的场景图。
- 参考图生成后、关键帧生成后都必须经过 LLM 审核；通过后才进入下一步。
- 连续镜头（`continue_previous`、`from_shot`）的首帧直接使用上一镜已生成的尾帧，不重新生成。
- 硬切镜头和首个镜头的首帧、尾帧都由图片模型生成。
- 所有镜头最终都携带首帧和尾帧调用视频模型；Seedance 路径为 `fl2va`。
- 3 次图片审核失败时停止整个自动运行，报告明确记录失败阶段、图片、尝试记录和原因。
- 自动化报告继续兼容现有任务中心和 `report.json` 结构；新增字段为向后兼容扩展。

## 非目标

- 不修改 Studio 的手动工作站。
- 不新增手动编辑参考图或关键帧的 UI。
- 不重构整个自动流程与 Studio 的共享 workflow engine；本次只在 `AgentFilmRunner` 中实现，并把新逻辑拆成可复用模块。
- 不改变视频审核策略、自动重拍策略、配音和配乐流程。
- 不实现本地 Omni 的尾帧输入；需要首尾帧的 `fl2va` 由支持尾帧的视频后端执行（当前为 Seedance/Sand 系列）。
- 暂停是本次运行的终态，不实现断点续跑；重新运行使用新的输出目录。

## 约束

- 当前 102 视频后端为 Seedance `doubao-seedance-2-6-flash-261215`；它支持 `first_frame` + `last_frame`。
- 本地 Omni `/v1/videos/sync` 当前只接收 `input_reference`（首帧），不能发送尾帧。自动化在启动前应检查所选 provider 是否支持首尾帧；不支持时直接报错，不要静默退化为 `t2v`/`i2v` 单帧。
- 图片模型使用现有 `SeedreamClient`，通过 `images` 参数传入参考图；生成结果保存到输出目录。
- LLM 审核通过 `AgentDirector` 的 OpenCode runtime 完成，使用同一个 agent 模型和现有超时配置。
- 3 次图片失败是**整个运行暂停**，不是只跳过该图片或该镜头。
- 每个图片尝试包含一次图片生成和一次 LLM 审核；生成错误、审核调用错误或审核结果无法解析都消耗一次尝试并写入尝试记录。
- 首尾帧使用 provider 的实际视频配置比例和分辨率（由 `h3_ratio` / `h3_resolution` 及模型能力推导），参考图使用 `image_size`。MiniMax 支持时 2K 不降为 768P；Sand 固定使用 1080p 和具体比例，最终视频计划不得改成与关键帧不同的比例。Seedance 在传入首尾帧时使用 `adaptive` 比例，因此首尾帧尺寸决定视频画幅。
- provider 能力检查在 `plan_scene` 之前执行：`seedance`、支持尾帧的 Sand/MiniMax 客户端和 `mock` 通过；本地 Omni 在开始生成前报错。这样不会先生成参考图和关键帧再失败。
- 关键帧必须至少引用每个出场人物的一张参考图，以及该镜头场景的一张参考图；代码校验并补齐这些必要引用，生成和审核只接收去重后的本镜相关目录（必要锚点 + Agent 选择的其他连续性引用），不发送未选择的片外人物或其他场景。单次图片请求最多 10 张参考图（尾帧请求包含首帧），超限在任何关键帧生成前明确报错。

## 方案

### 方案 A：在 AgentFilmRunner 上扩展，新逻辑独立成模块（选择）

在 `AgentFilmRunner` 的 `plan_scene` 之后插入参考图阶段，在每个镜头的 `plan_shot` 之前插入关键帧阶段，并新增图片审核任务。新逻辑放在独立模块中，保持 `AgentFilmRunner` 负责流程编排、图片模块负责参考图/关键帧/审核，后续 Studio 可以复用。

优点：改动集中、可先跑通、风险低。
缺点：自动化与 Studio 仍有两套编排，后续需要再统一。

### 方案 B：先抽共享 workflow engine

把计划、参考图、关键帧、生成、审核、接受、合成抽成共享内核，CLI 和 Studio 都使用。
优点：长期结构最好。缺点：改动面大，本次目标“先走通”容易被拖成架构重构。

### 方案 C：复用 V3 `film.py` / `FilmProject`

复用已有 actor/scene 参考图逻辑。
优点：有现成素材模型。缺点：数据模型、Agent 调用和 Studio 流程不同，接入成本高，且与本次 Agent 自动流程不一致。

已选择 A。

## 详细设计

### 1. 参考图计划：`plan_references`

在 `plan_scene` 成功后，新增 Agent 任务 `plan_references`，输入 `ScriptPlan`（人物、场景、风格、镜头概览），输出 `ReferencePlan`：

```text
ReferencePlan
  characters:
    - character_id
      views:
        - id             # 例如 front / side / back / closeup / custom_1
          prompt
          reference_ids  # 本计划内已存在的参考图全局 id
  scenes:
    - scene_index
      images:
        - id
          prompt
          reference_ids
```

- Agent 根据角色和剧情决定视图数量和具体视图；不固定为 4 张。
- Agent 根据场景需要决定场景图数量和内容；一个场景可以有多张。
- 每个在 `ScriptPlan` 中出现的人物至少有一张参考图；每个场景至少有一张场景图。
- 图片全局 id 使用 `character:<character_id>:<view_id>` 和 `scene:<scene_index>:<image_id>`。
- 生成顺序由计划列表决定；`reference_ids` 只能引用此前已经生成的图片。
- 人物视图默认先生成基础视图（通常是 `front`，若 Agent 没有 front 则使用列表第一张），其余视图可引用基础视图或其他已生成视图。
- 场景图默认不引用人物图；需要跨场景图保持同一空间时，可引用同场景已生成的场景图。
- Agent 必须给每张图一个可用于图片模型的完整提示词，描述主体、构图、光线、风格和需要保持一致的要素；不要依赖图片模型猜测剧本。

`AgentDirector` 增加 `plan_references` 方法，返回上述结构；解析失败按现有 Agent 重试模式处理。

### 2. 参考图生成与审核

新增独立图片流程模块（建议 `realizer/film_references.py`）：

```text
generate_reference_images(runner, plan_references)
```

流程：

1. 按 `ReferencePlan` 顺序遍历图片。
2. 对每张图片调用 `SeedreamClient.generate(prompt, images=reference_paths)`。
3. 先用 Pillow 完整解码并校验图片字节，按实际格式保存；非图片或截断数据记为一次失败尝试，不写文件也不送审。每次尝试保存为 `out/references/<safe-id>-attempt-NN.<ext>`，接受后复制为 `<safe-id>.<ext>`；`safe-id` 是安全 slug 加全局 id 的稳定 hash，并在生成前检查路径碰撞与目录约束。
4. 调用 `AgentDirector.review_image` 审核，传入完整角色/场景定义及分数线策略。
5. 审核通过条件：`review.accepted == true` 且 `review.score >= score_threshold`。
6. 不通过则把 `review.feedback` 追加到下一次生成提示词，重试。
7. 单张图片最多 3 次尝试（首次 + 2 次重试）；仍不通过则抛出 `AgentFilmPaused`，停止整个运行。

审核输入包括：

- 候选图片
- 本次图片提示词
- 该图片引用的参考图（如果存在）
- 角色描述/场景描述/镜头上下文
- 图片类型（人物参考图、场景参考图、镜头首帧、镜头尾帧）
- 审核标准

`review_image` 返回：

```text
ImageReview
  accepted: bool
  score: 0-100
  issues: list[str]
  feedback: str | null
```

审核标准按类型区分：

- 人物参考图：与角色描述、服装、年龄、性别、外貌一致；视图正确；基础视图与其他视图身份一致；主体完整、清晰；没有多余人物、文字或水印。
- 场景参考图：与场景地点、时间、天气、风格、道具一致；没有剧本未要求的明显人物；空间关系合理；风格与全片一致。
- 镜头首帧/尾帧：与镜头设计、故事板、参考人物和场景一致；人物身份和服装一致；首帧/尾帧的构图和动作阶段符合镜头要求；没有字幕、水印和额外人物。

审核调用使用现有 OpenCode agent 和视觉能力；具体图片通过附件传给 agent，不要求 agent 自己调用图片模型。

### 3. 关键帧计划：`plan_keyframes`

每个镜头**先生成首尾帧，再调用 `plan_shot`**。新增 Agent 任务 `plan_keyframes`，输入：

- 镜头设计上下文：`shot_id`、`scene_heading`、`beat`、`characters`、`duration`、`dialogue`、`screen_text`、`shot_design`、`prompt_brief`、`continuity`
- 可用的参考图目录（全局 id、类型、所属角色/场景、文件路径）
- 该镜头的首帧来源（生成或复用上一镜尾帧）
- 尾帧来源（始终生成）

注意：此时还没有视频提示词。关键帧计划基于镜头设计、参考图和连续性生成，不能依赖 `plan.prompt`。

输出：

```text
KeyframePlan
  first_frame_prompt: str | null    # 连续镜头为 null
  last_frame_prompt: str
  reference_image_ids: list[str]
```

- 连续镜头：`first_frame_prompt` 必须为 `null`，非空值在生成前明确报错；首帧直接复用上一镜已生成的尾帧。
- 硬切镜头和首个镜头：`first_frame_prompt` 和 `last_frame_prompt` 都必须存在。
- Agent 从全局参考图目录中选择本镜头需要的图片；代码校验 id 存在并去重。全局目录只用于规划，生成/审核输入是 Agent 已选引用加代码补齐必要锚点后的本镜子集。
- 人物镜头应包含对应人物的参考图；场景镜头应包含对应场景的参考图；Agent 也可显式选择片外人物等连续性引用，未选择的无关目录不会发送。
- 生成尾帧时，代码额外把本镜头的首帧作为参考图传给图片模型，保证同一镜头内首尾一致；Agent 不需要把这个首帧写进 `reference_image_ids`。

`AgentDirector` 增加 `plan_keyframes` 方法。

### 4. 关键帧生成与审核

每个镜头：

1. 调用 `plan_keyframes` 得到首尾帧提示词和参考图选择。
2. 决定首帧：
   - 硬切/首镜：调用图片模型生成首帧，带去重后的本镜相关参考图；审核，最多 3 次。
   - 连续镜头：直接使用上一镜已生成的尾帧，不调用图片模型、不重新审核。
3. 生成尾帧：调用图片模型，使用与首帧相同的本镜相关参考图以及本镜头首帧；审核，最多 3 次。
4. 首帧或尾帧 3 次审核失败：抛出 `AgentFilmPaused`，停止整个运行。
5. 调用 `plan_shot` 生成视频提示词和故事板，并把本镜头首帧、尾帧作为附件/上下文交给 Agent；提示词必须描述从首帧到尾帧之间的动作、镜头和变化，不能设计首尾帧无法支持的动作。
6. 把首帧和尾帧路径写入 `ShotPlan`，设置内部 `mode = "i2v"`、`hard_cut` 按镜头连续性设置。
7. 继续走现有视频生成、技术检查、表演分析和视频审核流程。

关键帧保存到：

```text
out/shot-001/first.jpg
out/shot-001/last.jpg
```

首帧/尾帧的图片提示词、参考图 id、尝试记录和审核结果都写入 `report.json` 的镜头记录。每次尝试后保存部分关键帧状态；接受前使用 `first-attempt-NN.<ext>` / `last-attempt-NN.<ext>` 保留证据，接受后复制到上述稳定路径。

### 5. 连续镜头的尾帧来源

- `continue_previous`：使用上一镜已生成的 `last` 关键帧，不使用从视频文件重新抽取的末帧。
- `from_shot`：使用指定镜头已生成的 `last` 关键帧。
- 如果来源镜头不存在或没有已生成尾帧，报错并暂停；不要回退到 `t2v` 或重新生成首帧。
- 视频生成后仍可保留现有视频末帧抽取逻辑用于报告和世界状态，但下一镜的首帧引用必须指向已生成的尾帧文件。

### 6. 所有镜头走 fl2va

- 内部仍使用现有 `ShotMode = "i2v"` 表示带帧的生成；`fl2va` 是报告和视频后端的有效模式名称。
- 每个视频计划必须同时有 `first_frame` 和 `last_frame`，并设置 `mode = "i2v"`。
- 视频生成前检查 provider 是否支持首尾帧：
  - `seedance`、支持 `last_frame` 的 Sand 接口：允许。
  - 本地 Omni 或其他不支持尾帧的 provider：抛出明确的 `AgentFilmError`，说明当前 provider 不支持 fl2va 首尾帧；不要静默丢弃尾帧。
- 继续使用 Seedance skill 写视频提示词；`plan_shot` 在首尾帧生成并审核之后调用，上下文明确告诉 Agent 本镜是 `fl2va`、首帧来源和尾帧已生成，并把首尾帧作为视觉输入，避免它仍按 `t2v`/`r2v` 规划。
- `plan_shot` 必须参考首尾帧写提示词：首帧是动作起点，尾帧是动作终点；提示词描述两者之间的运动，不能要求与首尾帧冲突的动作。若首尾帧与镜头设计冲突，优先修正提示词；只有首尾帧本身不合格才在生成阶段重试图片。

### 7. 失败暂停

新增：

```text
class AgentFilmPaused(AgentFilmError)
```

当参考图或关键帧 3 次审核失败时抛出。`AgentFilmRunner.run` 捕获后：

- 设置 `report["status"] = "paused"`
- 写入 `report["pause"]`：
  - 失败阶段（reference / first_frame / last_frame）
  - 镜头 id（如果有关）
  - 图片 id
  - 尝试次数及完整结构化 `attempt_history`（生成/审核错误也在其中）
  - 最后一次审核结果和具体终端错误；已接受参考图与部分关键帧仍保留在各自报告字段
- 保存 `report.json`
- 停止后续镜头和合成
- 返回报告；CLI 以非零退出码结束，便于自动化调用方识别暂停

已生成的参考图、关键帧、视频和报告保留，方便人工检查。

### 8. 报告结构扩展

在现有 `report.json` 中新增，不破坏旧字段：

```text
report.references = {
  plan: ReferencePlan,
  images: [
    {
      id, kind, owner, prompt, references, path,
      attempts: [{attempt, seed, review, path}],
      accepted, review
    }
  ]
}

report.shots[i].keyframes = {
  first: {source, path, prompt, references, attempts, review},
  last: {source, path, prompt, references, attempts, review}
}
```

`report.shots[i].plan` 中保留 `first_frame`、`last_frame`、`mode = "i2v"` 和 `effective_video_mode = "fl2va"`。

### 9. 代码落点

建议新增/修改：

```text
realizer/film_references.py      # 参考图计划数据结构、生成、审核、重试
realizer/agent_film.py           # 插入参考图阶段、关键帧阶段、fl2va、暂停处理
realizer/agent.py                # plan_references / plan_keyframes / review_image
realizer/seedream.py             # 复用；必要时补输出格式检测
realizer/world.py                # 只复用 ShotPlan 的首尾帧字段，不改变现有模式枚举
realizer/config.py               # 图片重试次数等配置（默认 3）
tests/test_agent_film_images.py  # 新流程单元测试
tests/test_agent_film.py         # 更新现有自动化测试
```

不修改 Studio 的 `ProjectService`、`projects.py`、`web/studio.js`。

## Builder check 后确定的实现决定

- 暂停是终态：不实现 resume，已有输出目录不自动复用；失败报告保留现场。
- 关键帧按视频配置比例/分辨率生成，参考图按 `image_size` 生成。
- provider 能力在 `plan_scene` 前检查，支持首尾帧的 provider 才能运行；不支持的 provider 不产生图片费用。
- 图片生成/审核的技术错误也计入 3 次尝试，失败后暂停并记录。
- 关键帧引用采用硬校验：缺少出场人物或场景的必要参考图时自动补齐；审核输入包含全部相关参考图。
- 首尾帧属于镜头本身，每个镜头生成一次并通过审核后固定；视频重拍只重新生成视频（必要时重新调用 `plan_shot` 修改提示词），不重新生成首尾帧。提示词必须适配已固定的首尾帧。
- `plan_shot` 在关键帧审核之后调用，并把首尾帧作为附件；连续镜头复用上一镜尾帧，不重新生成首帧。

## 测试策略

- `plan_references` 能返回多人物、多视图、多场景图，并校验图片 id 和引用顺序。
- 参考图审核通过才进入下一张；失败时带 feedback 重试；第 3 次失败后报告状态为 `paused`，不生成视频。
- 硬切镜头首帧、尾帧都生成；连续镜头首帧复用上一镜尾帧，只生成尾帧；`from_shot` 同理。
- 所有视频计划都有首帧和尾帧，内部 mode 为 `i2v`，报告有效模式为 `fl2va`。
- 图片模型收到正确的人物/场景参考图；尾帧生成额外收到首帧参考。
- 图片审核任务收到候选图、提示词、参考图和上下文；审核阈值与视频审核共用 `score_threshold`。
- 不支持的 provider 在开始生成前报错，不静默降级。
- 现有自动化测试、Studio 测试、视频 provider 测试继续通过。
- 在 102 上用 Seedance + Seedream 做一次短剧本 smoke run；如果实际成本或外部 API 不稳定，则先以 fake image/video 测试证明流程，再单独记录 smoke 结果。

## 未决与实现时需注意

- 参考图数量和 Seedream 参考图数量上限未在本次设定硬上限；实现时应对单次图片请求的参考图数量做合理限制并报错，而不是静默丢弃。
- `plan_references` 与 `plan_keyframes` 会增加 Agent 调用次数；实现时应复用已安装的 skill 和 runtime，避免每个图片单独启动 agent。
- `review_image` 需要确认 OpenCode runtime 能以附件形式读取图片；如果当前 wrapper 只支持单个附件，则按多文件列表传递。
- 本轮不实现本地 Omni 的尾帧；后续如需要，单独设计 provider 能力。
- 本次不把自动流程与 Studio 统一；新模块要避免依赖 Studio 的 `Project` 类型。

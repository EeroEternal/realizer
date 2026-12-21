# Agent Film：从剧本到验收成片

`realizer-agent-film` 是 Agent 导演驱动的电影流水线。输入只有一个剧本文件；Agent 负责拆解角色、场景和分镜，再为每一镜结合两个 skill 与当前视频模型写最终提示词；生成后由 Agent 直接拿到视频路径，用 shell/ffmpeg 自行抽帧验收，必要时重拍。

## Studio：手动控制的工作区

Web 服务提供 **`/studio`**，也可从 `/` 顶部导航进入。它复用 `plan_scene`、`plan_shot`、H3、`inspect_clip`、Agent `review_shot` 和 `mix`，但把自动运行器拆成由人逐步确认的项目工作区：

1. 在“剧本”页创建项目并保存剧本，手动点击“生成分镜”。已有分镜/生成结果的替换需要确认，旧项目与镜头会先归档。
2. 在“镜头设计”页直接编辑，或使用右侧 Agent 聊天。Agent 只返回修改提案和 diff；点击“应用修改”后才通过当前 `base_revision` 提交，绝不会自动应用。
3. 在“视频制作”页逐镜生成/编辑提示词，手动点击“生成视频”。每次生成保留一个 attempt，展示视频、联系表、技术检查和 Agent 评审；选择当前版本手动接受，或点击“重拍”生成新版本。
4. 在“成片”页检查已接受镜头摘要，确认每镜都有与当前 `state_revision` 匹配的已接受 attempt、当前提示词且未过期，再手动点击“合成成片”。任务完成后可播放 `master.mp4`、查看 `master.jpg` 海报，并打开该项目的 `/tasks/<project_id>` 报告。

### 人工验收与重拍

Studio **不自动接受、不自动重拍，也不会在失败后自动重试任务**。Agent 评审在生成后自动运行并展示，但只是人工接受的依据之一：

- 技术检查必须通过，不能用评审覆盖绕过；
- Agent 拒绝或评分低于阈值时，接受需要明确确认 `override_review`；
- “重拍”是用户再次触发生成，旧 attempts 保留；编辑导致旧版本过期后，旧版本不能接受到当前镜头；
- 接受不同的上游版本会使使用其首帧的下游镜头过期，需要重新规划和生成。

### H3 与任务约束

- 实际生成需要提前单独启动并配置 H3 服务，或配置可用的远程 H3 provider；Studio 不启动/停止 H3。浏览、编辑和查看任务中心不需要 H3。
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
  ↓ 逐镜 Agent plan_shot（加载 universal-cinematic-video-prompting + h3-prompt-writing）
plan.prompt / storyboard_prompt
  ↓ H3 provider
take-XX.mp4
  ↓ inspect_clip 技术检查 + Agent review_shot（视频路径，shell/ffmpeg 自行抽帧）
accepted / rejected；rejected 时按 prompt_feedback 改提示词或换 seed 重拍
  ↓ 最多 --retries 次（默认 2），仍失败则停止
  ↓ 选中片段末帧成为下一镜的 first_frame
  ↓ mix / master
master.mp4 + report.json
```

## 连续性

`ScriptPlan` 中每镜使用显式连续性：

- `hard_cut`：t2v，不继承上一镜；
- `continue_previous`：使用上一镜的入选末帧，i2v；
- `from_shot`：使用更早某条 shot 的末帧，i2v；用于“插入镜头后回到人物主镜头”。

每镜用 `plan_shot` 时，Agent 会收到 `shot_context`（镜头 brief、对白、屏幕文字、连续性、时长、上一轮验收反馈），并必须按计划使用 i2v/t2v。运行器会在模型返回后校验，若模式与分镜计划不符会带反馈重试一次。

## 验收

技术检查（`studio.inspect_clip`）：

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
- 每镜最多 `--retries` 次重拍；仍失败则整个运行停止（符合“失败则停止”的策略），报告记录失败原因。

## 命令

```bash
cd /home/dlb/realizer
# 真实本地 FastH3（需要先启动 REALIZER_OMNI_BASE_URL 指向的 H3 服务）
.venv/bin/realizer-agent-film data/rental_night.txt \
  --out data/agent-film/rental-night \
  --provider omni --retries 2 --score 60 --max-shots 10

# 或模块入口
.venv/bin/python -m realizer.agent_film data/rental_night.txt --provider omni

# 离线走通流程（mock 视频是测试图案，Agent 通常会判视觉不合格）
.venv/bin/realizer-agent-film examples/agent-film-script.txt --provider mock
```

常用参数：

- `--provider mock|omni|minimax|sand`：覆盖 `REALIZER_H3_PROVIDER`；第一版实测 `omni`。
- `--retries N`：每镜最多重拍次数，默认 2。
- `--score N`：Agent 接受分数线，默认 60。
- `--max-shots N`：给 `plan_scene` 的分镜数量约束，默认 10。
- `--seed N`：初始 seed，默认 1101；每次尝试的 seed = `seed + (shot_index-1)*100 + attempt`。
- `--style`、`--title`：可选，覆盖分镜中的风格/标题。

## 输出

```text
<out>/
├── script.txt
├── scene_plan.json
├── report.json
├── master.mp4
├── master.jpg
└── shot-001/
    ├── shot.json
    ├── attempt-01.mp4
    ├── attempt-01.jpg          # 6 帧 contact sheet
    ├── attempt-02.*
    └── selected-last.jpg
```

`report.json` 包含：

- 剧本、Agent 生成的 `scene_plan`；
- 每个 shot 的 `plan`、`storyboard_prompt`、`first_frame`、连续性；
- 每个 attempt 的 seed、task、clip、technical、technical_pass、review、accepted、error；
- 最终选中 attempt、selected-last 末帧；
- timeline 和 master 检查结果。

## 任务中心

Web 服务的 `/tasks` 以只读方式列出 Agent Film CLI 运行和已完成 Studio 项目。任务详情展示完整剧本、分页镜头设计、视频提示词、生成结果和 Agent 调用记录；浏览已有运行无需启动 H3。Studio 项目只有在成功合成并写入 `report.json` 后才出现，后续编辑/重新合成的归档与撤回规则见上文。

Agent 调用仅来自运行目录中可选的 `agent_transcript.json`，不会自动补录。该记录可能早于后续 `video_path` 复核并缺少后续复核调用；当前评审以 `report.json` 和“生成结果”页为准。

## 限制

- Agent 直接拿到视频路径，不再通过 `--file` 附件传视频；它可以用 shell/ffmpeg 自行抽取任意密度的帧检查完整视频。它仍不能听音频，对白内容需要 ASR；屏幕小字需要后期文字 overlay；这两项尚未纳入自动验收。
- 角色身份没有外部肖像参考时，由 Agent 从剧本推断 appearance/costume；首镜的人脸一致性依赖后续末帧/评审，不能保证。
- H3 对中文小字渲染不稳定；邮件/微信/B超/招聘信息等建议后期合成。
- 第一版实测目标是本地 `omni`（FastH3）。`build_h3` 也接入了 minimax/sand，但 seed/重拍和验收只在本地 omni + mock 上验证过。
- 运行期间需要 H3 服务；`.env` 中 `REALIZER_OMNI_BASE_URL` 指向该服务。

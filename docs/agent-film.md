# Agent Film：从剧本到验收成片

`realizer-agent-film` 是 Agent 导演驱动的电影流水线。输入只有一个剧本文件；Agent 负责拆解角色、场景和分镜，再为每一镜结合两个 skill 与当前视频模型写最终提示词；生成后由 Agent 直接拿到视频路径，用 shell/ffmpeg 自行抽帧验收，必要时重拍。

## 流程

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

Web 服务的 `/tasks` 以只读方式列出 Agent Film 运行。任务详情展示完整剧本、分页镜头设计、视频提示词、生成结果和 Agent 调用记录；浏览已有运行无需启动 H3。

Agent 调用仅来自运行目录中可选的 `agent_transcript.json`，不会自动补录。该记录可能早于后续 `video_path` 复核并缺少后续复核调用；当前评审以 `report.json` 和“生成结果”页为准。

## 限制

- Agent 直接拿到视频路径，不再通过 `--file` 附件传视频；它可以用 shell/ffmpeg 自行抽取任意密度的帧检查完整视频。它仍不能听音频，对白内容需要 ASR；屏幕小字需要后期文字 overlay；这两项尚未纳入自动验收。
- 角色身份没有外部肖像参考时，由 Agent 从剧本推断 appearance/costume；首镜的人脸一致性依赖后续末帧/评审，不能保证。
- H3 对中文小字渲染不稳定；邮件/微信/B超/招聘信息等建议后期合成。
- 第一版实测目标是本地 `omni`（FastH3）。`build_h3` 也接入了 minimax/sand，但 seed/重拍和验收只在本地 omni + mock 上验证过。
- 运行期间需要 H3 服务；`.env` 中 `REALIZER_OMNI_BASE_URL` 指向该服务。

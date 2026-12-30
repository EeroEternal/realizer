# Realizer

[V3.6 个人电影库](docs/library.md) · [V3.5 AI 导演](docs/director.md) · [V3.4 剪辑与后期](docs/editing.md) · [V3.3 对白、音效与配乐](docs/sound.md) · [Cloudflare 云端部署](docs/cloudflare.md) · [浏览器电影工作室](docs/web-studio.md) · [Film Studio V2 使用指南](docs/film-studio-v2.md) · [一句话编剧](docs/writer.md) · [多场景剧本](docs/story.md) · [数字演员档案](docs/actor-profiles.md) · [表演分析与对白混音](docs/performance.md) · [双镜头示例](examples/film.json) · [开发路线图](https://github.com/EeroEternal/realizer/issues/1)

**LLM 宇宙 + Agent 导演 + DiT 实现器（MiniMax H3）** —— 一个可交互的生成式世界循环。

用户输入一个意图（“往前走”“左转进那家店”“下雨了”），Agent 导演更新世界状态并规划下一个镜头，
H3 把这个镜头渲染成 4–15 秒的片段，片段末帧回写进世界状态，成为下一段的起点。

> 定位说明：这是**准实时 / 交互式短片段循环**，不是连续实时世界模拟。
> 实测每段端到端 37–57 秒（Highspeed 768P，含导演、轮询与下载），交互是“回合制”的。

## 架构

```
用户意图（文字 / 快捷方向）
        ↓
[Agent Director]  维护 World State（能看见上一段末帧），输出 state patch + ShotPlan
        ↓
[H3 Realizer]     POST /video_generation → 轮询 → 下载片段
        ↓
[Continuity]      ffmpeg 抽末帧 → 接缝 PSNR 探针 → 写回 World State
        ↓
前端按序播放片段队列
```

由代码强制的设计：

- **连续性不靠模型自觉**：只要上一段末帧存在且导演没有显式声明 `hard_cut`，
  计划会被强制成 `i2v`（末帧作为 `first_frame`）。导演每回合都会改写 `location`，
  所以“地点变了”不能当作切场景的信号 —— 走进便利店不是切镜头。
- **每会话同时只允许 1 个在途生成**：下一段必须基于**已完成**片段的末帧来规划，
  并行生成会各自从同一帧出发而漂移。
- **导演有眼睛**：每回合把上一段末帧作为图像喂给导演 LLM，让它以画面为准修正文字状态
  （物体、地点、天气），避免文字世界和画面慢慢脱节。
- **猜测镜头不进世界**：打开预生成后，导演会猜下一个意图并提前生成一段。
  猜中就直接顶替真实回合（省掉一段延迟），猜错则标记 `superseded` 丢弃 ——
  猜测镜头在被采纳前不写世界状态、不写连续性，但**可能已经计费**。
- **付费任务不重发**：只有查询与下载会重试；提交结果不确定时绝不自动重发。

## 快速开始

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env        # 填入 REALIZER_H3_API_KEY（可选：REALIZER_LLM_API_KEY）

# 1) 离线跑通全链路（ffmpeg 渲染占位片段，不花钱、不需要 key）
REALIZER_H3_PROVIDER=mock .venv/bin/uvicorn realizer.server:app --port 8000
# 打开 http://127.0.0.1:8000

# 2) 终端版循环
REALIZER_H3_PROVIDER=mock .venv/bin/python -m realizer.cli --location "Tokyo night street, neon signs"

# 3) 测试
.venv/bin/python -m pytest
```

需要 `ffmpeg`（`brew install ffmpeg`）；没有系统 ffmpeg 时可装 `pip install imageio-ffmpeg`。

## 配置

| 变量 | 默认 | 说明 |
|------|------|------|
| `REALIZER_H3_PROVIDER` | `minimax` | `minimax` 官方 API；`sand` Sand AI；`seedance` TokenHub Seedance 2.6 Flash；`omni` 本地 FastH3；`mock` 离线占位片段 |
| `REALIZER_H3_API_KEY` | — | 也接受 `MINIMAX_API_KEY` |
| `REALIZER_H3_BASE_URL` | `https://api.minimax.cn/v2` | 国际站用 `https://api.minimax.io/v2` |
| `REALIZER_H3_MODEL` | `MiniMax-H3` | 见下方变体表 |
| `REALIZER_H3_RESOLUTION` / `RATIO` / `DURATION` | `768P` / `16:9` / `6` | 超出模型范围时会被钳制到合法值 |
| `REALIZER_H3_MAX_DURATION` | `0` | 单段时长上限；`0` 表示不额外限制，仅使用当前模型自身的时长限制 |
| `REALIZER_H3_AUDIO` | `true` | `false` 输出无声片段 |
| `REALIZER_H3_PROMPT_EXPANSION` | 空 | 仅 Max / Max-Turbo：`disabled` / `balanced` / `quality` |
| `REALIZER_H3_RESPONSE_FORMAT` | `flat` | `flat` 响应带实测 `usage`（输出秒数、输入图数），计费按实测算；`task` 是嵌套结构，无 usage |
| `REALIZER_H3_POLL_INTERVAL` / `POLL_TIMEOUT` | `3` / `900` | 轮询间隔与超时（秒） |
| `REALIZER_H3_RETRY_DELAY` | `2` | 查询 / 下载重试的退避基数（秒） |
| `REALIZER_DIRECTOR` | `auto` | `auto`（有 LLM key 用直接 LLM，否则规则）/ `agent`（外部 agent CLI）/ `llm` / `rule` |
| `REALIZER_AGENT_TYPE` | `opencode` | Agent 运行时：`opencode` 或 `command`（自定义 CLI 命令模板） |
| `REALIZER_AGENT_PROFILE` | `director` | OpenCode agent 类型，生成 `.opencode/agents/<profile>.md` |
| `REALIZER_AGENT_MODEL` | 空 | `provider/model`，如 `tokenhub/deepseek-v4-1-flash-261214` |
| `REALIZER_AGENT_CLI` | `opencode` | opencode 可执行文件名或绝对路径 |
| `REALIZER_AGENT_WORKDIR` | 空 | agent 子进程工作目录；空表示仓库根目录 |
| `REALIZER_AGENT_TIMEOUT` | `300` | 单次 agent 调用超时（秒） |
| `REALIZER_AGENT_STANDALONE` | `true` | 每次调用用独立 OpenCode server，不复用后台服务 |
| `REALIZER_AGENT_SKILLS` | `h3-prompt-writing,universal-cinematic-video-prompting` | 启动时安装 skill；`seedance` 模式自动以 `seedance-2-6-flash` 替换 H3 prompt skill |
| `REALIZER_AGENT_COMMAND` | 空 | `agent_type=command` 时的命令模板；占位符 `{prompt_file}` `{system_file}` `{model}` `{agent}` `{files}` |
| `REALIZER_IMAGE_MODEL` | 空 | 人物参考图使用的 Seedream 模型，例如 `doubao-seedream-5-5-261028`；也写进导演系统提示词 |
| `REALIZER_LLM_BASE_URL` / `API_KEY` / `MODEL` | OpenAI 兼容 | 例：`https://api.minimax.io/v1` + `MiniMax-M4` |
| `REALIZER_LLM_REASONING_EFFORT` | 空 | M 系列思考深度 `low`–`max`；导演建议 `low`（实测 6–9 秒/次） |
| `REALIZER_LLM_VISION` | `true` | 把上一段末帧作为图像喂给导演；接口不支持图像时自动退回纯文本 |
| `REALIZER_LLM_DRIFT_CHECK` | `true` | 每段完成后让导演看新末帧，判断是否与文字状态矛盾；后台跑，只花 LLM token |
| `REALIZER_DATA_DIR` | `data` | 片段、末帧、SQLite 会话库 |
| `REALIZER_MAX_PENDING_SHOTS` | `1` | 每会话在途生成上限 |
| `REALIZER_BUDGET_USD` | `0` | 每会话预估花费硬上限（实测 usage 优先，否则目录价估算），`0` 关闭 |
| `REALIZER_SEAM_PSNR_WARN` | `25` | 接缝 PSNR 低于该值时在镜头上打连续性告警 |
| `REALIZER_SAND_API_KEY` | — | 仅 `provider=sand`；也接受 `SAND_API_KEY` |
| `REALIZER_SAND_BASE_URL` | `https://api.sand.ai/compatible/ark/api/v3` | Ark 兼容端点 |
| `REALIZER_SAND_MODEL` | `magi-2` | 目前文档只列了这一个模型 |
| `REALIZER_SAND_POLL_INTERVAL` | `10` | 文档要求单个任务每 10 秒轮询一次 |
| `REALIZER_SAND_ENHANCE_PROMPT` | `false` | 为 `true` 时才发送 `enhance_prompt`（端点拒绝未知创建字段） |
| `REALIZER_SEEDANCE_API_KEY` | — | 仅 `provider=seedance`；留空回落 `REALIZER_LLM_API_KEY` |
| `REALIZER_SEEDANCE_BASE_URL` | `https://ai-tokenhub.com/api/v3` | TokenHub Ark 兼容 API |
| `REALIZER_SEEDANCE_MODEL` | `doubao-seedance-2-6-flash-261215` | Seedance 2.6 Flash |
| `REALIZER_SEEDANCE_POLL_INTERVAL` | `10` | 单个任务轮询间隔（秒） |
| `REALIZER_SEEDANCE_GENERATE_AUDIO` | `true` | 请求生成音频 |
| `REALIZER_SEEDANCE_WATERMARK` | `false` | 是否请求水印 |

预生成缓冲不是环境变量，而是**每会话**的开关：建会话时传 `prefetch` / `max_speculative`（0–4，默认 1），
或之后 `POST /api/sessions/{id}/prefetch`；CLI 用 `--prefetch`。

### Agent 导演（OpenCode CLI）

`REALIZER_DIRECTOR=agent` 时，LLM 导演不再是单次 `chat/completions` 调用，而是由外部 agent CLI 运行。默认运行时是 **OpenCode**（v2 的 `opencode run`）；`REALIZER_AGENT_TYPE=command` 可以用自定义命令模板接其它 CLI。

```bash
# 在 Realizer 进程的 .env 里
REALIZER_DIRECTOR=agent
REALIZER_AGENT_TYPE=opencode
REALIZER_AGENT_PROFILE=director
REALIZER_AGENT_MODEL=tokenhub/deepseek-v4-1-flash-261214
REALIZER_AGENT_CLI=/root/.opencode/bin/opencode
REALIZER_AGENT_WORKDIR=/home/dlb/realizer
REALIZER_LLM_API_KEY=...          # opencode.json 用 {env:REALIZER_LLM_API_KEY} 读取
```

启动 LLM 导演时会做两件事：

1. 把启用的 prompt skills 安装到 `.opencode/skills/`；默认是 `h3-prompt-writing` + `universal-cinematic-video-prompting`，`seedance` 模式自动安装 `seedance-2-6-flash` + universal；
2. 生成 `.opencode/agents/<profile>.md`，其系统提示词说明：
   - 导演的身份和职责；
   - 图片/视觉模型（导演自身，支持看上一段末帧）和当前配置的视频模型（H3 / Sand / 本地 FastH3 / mock）；
   - 已安装 skill 的用途与加载要求（seedance 模式使用 `seedance-2-6-flash`）；
   - `plan_scene` / `plan_shot` / `review_shot` / `predict_next_intent` / `check_drift` 任务和 JSON 输出格式。
   - `plan_scene` 从完整剧本提取角色、场景和分镜；`review_shot` 直接拿视频路径，用 shell/ffmpeg 自行抽帧检查完整 take。

`.opencode/` 是启动时生成的目录，已加入 `.gitignore`；源码 skill 仍在 `skills/` 下，便于审阅和升级。项目根目录的 `opencode.json` 定义 `tokenhub` provider 和模型，**不要**把 API key 写进该文件，它通过 `{env:REALIZER_LLM_API_KEY}` 从环境读取。

导演 agent 通过 `opencode run --standalone --format json --agent <profile> --model <model> --file <末帧>` 调用；每次调用都带上一段末帧（若存在）。返回 JSON 中的 `plan.prompt` 交给视频模型，`storyboard_prompt` 是用 `universal-cinematic-video-prompting` 设计出的完整分镜/电影提示词，会记录在：

- `Shot.storyboard_prompt`（SQLite `shots.storyboard_prompt`）；
- `GET /api/sessions/{id}` 的 `shots[].storyboard_prompt`；
- Web 前端的「分镜提示词」折叠块。

agent 调用失败时会回退到规则导演，并在 `plan.rationale` 中留下 warning。直接测试 agent：

```bash
cd /home/dlb/realizer
.venv/bin/python -m realizer.agent            # 只安装 skill/agent profile
.venv/bin/python -m realizer.agent --prompt "用 h3-prompt-writing 写一个 5 秒镜头提示词"
# 或直接调用 OpenCode（需要先 export REALIZER_LLM_API_KEY）
opencode run --standalone --format json --agent director \
  --model tokenhub/deepseek-v4-1-flash-261214 "Reply: OK"
```

`REALIZER_AGENT_TYPE=command` 时，用 `REALIZER_AGENT_COMMAND` 提供命令模板，占位符为 `{prompt_file}`、`{system_file}`、`{model}`、`{agent}`、`{files}`；`skills/` 仍会安装到 `.opencode/skills`，系统提示词写入 `.opencode/realizer/<profile>.system.txt`。

### Agent Film（剧本 → 分镜 → 提示词 → 生成 → 验收）

使用说明见 [Agent Film 文档](docs/agent-film.md)。Web 服务的 `/tasks` 任务中心以只读方式列出 Agent Film CLI 运行和已完成 Studio 项目；详情页展示完整剧本、分页镜头设计、视频提示词、生成结果和 Agent 调用记录，浏览已有运行无需启动 H3。

#### Studio：手动逐镜工作区

启动 Web 服务后打开 **`/studio`**（也可从 `/` 顶部的 Studio 链接进入）。Studio 把同一个剧本流水线拆成由用户逐步确认的四个页签：

1. **剧本**：创建项目、保存标题/剧本，手动运行 `plan_scene` 生成角色、场景和镜头设计；替换已有分镜前会确认并归档旧状态。
2. **镜头设计**：直接编辑镜头，或与 Agent 对话。Agent 修改先显示 diff，只有点击“应用修改”才会提交；不会静默应用。
3. **视频制作**：逐镜运行 `plan_shot`、编辑提示词、点击“生成视频”，查看技术检查和 Agent 评审，再手动接受某个当前版本或点击“重拍”生成新版本。
4. **成片**：核对所有镜头的当前已接受版本，手动点击“合成成片”，播放 `master.mp4`、查看海报，并跳转到该项目的只读任务中心报告。

**Studio 不会自动接受或自动重拍。** 生成后的 Agent 评审会自动展示，但接受由人决定；技术检查未通过的版本不能覆盖接受，Agent 拒绝或低分版本需要明确确认评审覆盖。重拍只会创建一个新的生成版本，旧版本保留供比较。

实际视频生成需要单独启动并配置 H3 服务（或远程 H3 provider）；Studio 不启动或停止 H3。`mock` provider 可用于离线占位流程，但不代表真实生成质量。浏览项目、编辑剧本以及查看 `/tasks` 不需要 H3。

每个项目同时只有一个活动任务；各项目的 H3 生成还通过全局锁串行执行。任务运行期间冲突的编辑、聊天、生成、接受与合成操作会禁用，前端只轮询状态，不会自动重试失败任务。

Studio 项目存放在 `data/agent-film/<project_id>/`。进行中的项目没有 `report.json`，不会出现在 `/tasks`；成功合成后写入兼容报告并以同一项目 ID 出现在只读 `/tasks`。完成后的首次编辑会归档旧项目/成片/报告并撤回活动报告，重新合成后更新同一项目的完成记录，不会新建第二个任务 ID。

#### CLI：自动验收流水线

`realizer-agent-film` 是剧本驱动的自动运行器，输入只有剧本文本，不再手工写 `project.json` 或角色卡：

```text
剧本.txt
  → Agent plan_scene      角色卡、场景、分镜、连续性、对白、屏幕文字
  → Agent plan_shot       每镜的 H3 plan.prompt + storyboard_prompt
  → H3 provider           生成 take
  → Agent review_shot     视频路径 + 技术检查（agent 用 shell/ffmpeg 自行抽帧）
  → 最多重拍 2 次         失败则停止
  → 混音/拼接             master.mp4 + report.json
```

```bash
cd /home/dlb/realizer
.venv/bin/realizer-agent-film data/rental_night.txt \
  --out data/agent-film/rental-night \
  --provider omni --retries 2 --max-shots 10
# 也可以用模块入口：
.venv/bin/python -m realizer.agent_film data/rental_night.txt --provider omni
```

- `--provider omni` 使用当前 `.env` 的本地 FastH3；`--provider mock` 可用于离线验证流程，但 mock 生成的是测试图案，Agent 通常会判不合格。
- 技术检查复用 `studio.inspect_clip`：曝光、运动、音视频时长/音频存在、接缝 PSNR；画面验收时 Agent 拿到入选视频路径，用 shell/ffmpeg 自行抽取帧（可看多于 6 帧）检查完整视频，6 帧 contact sheet 只作为可选参考。
- 验收规则：技术检查通过且 Agent `accepted=true` 且 `score >= --score`（默认 60）才算通过；不通过时如果 `needs_prompt_revision=true`，会带着 `prompt_feedback` 重新调用 `plan_shot` 生成新提示词，否则换 seed 重拍；每镜最多重拍 `--retries` 次，之后停止。
- 每镜的 `plan.prompt`、`storyboard_prompt`、每个 attempt 的技术指标、Agent review、seed、选中片段和末帧都记录在 `report.json` 和 `shot-XXX/shot.json`。
- 输出目录：`master.mp4`、`master.jpg`、`report.json`、`scene_plan.json`、`script.txt`、`shot-XXX/attempt-XX.mp4`、`attempt-XX.jpg`、`selected-last.jpg`。
- 当前验收范围是**画面 + 技术检查**：Agent 直接检查视频路径并用 shell/ffmpeg 自行抽帧，能覆盖完整视频的画面与时间连续性；它仍不能听音频，台词内容需要 ASR，屏幕小字需要后期 overlay；这两项尚未纳入自动验收。
- 采用 `shot_context` 的显式连续性：`hard_cut` 用 t2v；`continue_previous` 使用上一镜末帧；`from_shot` 使用更早某镜的末帧（用于插入后回到人物镜头）。

### H3 变体与目录价（国际站，美元 / 输出秒）

| 模型 | 分辨率 | 时长 | 768P 价 | 备注 |
|------|--------|------|---------|------|
| `MiniMax-H3` | 480P / 768P / 2K | 4–15s | $0.08 | 质量优先；2K $0.13 |
| `MiniMax-H3-Highspeed` | 480P / 768P | 4–15s | $0.06 | 质量与速度平衡，**本项目实测用这个** |
| `MiniMax-H3-Lite` | 480P / 768P | 4–15s | $0.04 | 最便宜；不支持 `adaptive` 比例 |
| `MiniMax-H3-Max` / `-Max-Turbo` | 480P / 768P | 5–15s | $0.08 / $0.04 | 支持 `extra.prompt_expansion_mode` |
| `MiniMax-H3-MG` | 768P / 2K | 4–15s | $0.04 | 第三方托管 |
| `MiniMax-H3-NC` | 480P / 768P | 4–15s | $0.03 | 快速预览；不支持 `adaptive` 比例 |

每个任务的前 5 张输入图免费，所以“末帧续拍”不产生额外输入费用；超出后按图计费
（H3 $0.04 / Highspeed $0.03 / Lite $0.02 每张，其余变体未建模）。

### 另一个生成模型：TokenHub Seedance 2.6 Flash

`REALIZER_H3_PROVIDER=seedance` 使用 TokenHub 的 Seedance 2.6 Flash（Ark 兼容任务 API）：

- 创建：`POST https://ai-tokenhub.com/api/v3/contents/generations/tasks`
- 查询：`GET https://ai-tokenhub.com/api/v3/contents/generations/tasks/{id}`
- 模型：`doubao-seedance-2-6-flash-261215`
- 支持首帧、首尾帧、多模态参考（图片/视频/音频），最多 10 张参考图、5 个参考视频、5 段参考音频；时长最长 30 秒
- 当前 Realizer 配置：`generate_audio` 默认开启，`watermark` 默认关闭；首帧镜头自动使用 `ratio=adaptive`
- 本地图片以 data URI 发送；本地参考视频会被拒绝（需要公开 HTTPS URL）

进入该模式后，Agent 会自动安装并使用 `skills/seedance-2-6-flash/SKILL.md`，不再安装 H3 prompt skill。

### 另一个生成模型：Sand AI（magi-2）

`REALIZER_H3_PROVIDER=sand` 改用 Sand AI 的 **Ark 兼容端点**。请求形态和 H3 一样
（`content[]` + `role: first_frame`，图片可内联 data URI），所以导演、连续性链和引擎都不用改；
只有路径、几个字段名和比例规则不同（实现见 `realizer/h3.py` 的 `SandArkClient` / `build_sand_payload`）：

| | MiniMax H3 V2 | Sand Ark |
|---|---|---|
| 创建 | `POST {base}/video_generation` → `task_id` | `POST {base}/contents/generations/tasks` → `id`（HTTP 200） |
| 查询 | `GET {base}/query/video_generation/{id}` | `GET {base}/contents/generations/tasks/{id}` |
| 视频地址 | `content.url` | `content.video_url` |
| 终态 | succeeded / failed / cancelled | succeeded / failed / cancelled / **expired** |
| 比例 | i2v 恒 `adaptive` | **没有** `adaptive`，必须给具体比例 |
| 分辨率 | `768P` / `2K` | `1080p` |
| 实测 usage | 有（flat 响应） | **没有**，计费退回目录价估算（$0.08/秒） |
| 轮询 | 3 秒 | 文档要求 10 秒 |
| 专有字段 | `audio` / `response_format` / `extra` / `aigc_watermark` | `enhance_prompt`（其它未知创建字段会 400） |

Sand 的参考视频只接受公开 HTTPS URL（图片和音频可以内联 data URI），所以 `reference_videos`
给本地路径会被直接拒绝，而不是发出一个注定 400 的请求。

时长：`magi-2` 实测接受 4–20 秒（5 / 15 / 20 秒都跑过），`SAND_MODEL_LIMITS` 上限即 20；
更高是否被接受未知。会话侧 `REALIZER_H3_MAX_DURATION` 默认是 0（不额外封顶），
因此 20 秒会按 Sand 模型自身的上限处理。

## 目录

```
realizer/
  config.py     环境变量配置（自动读取 .env）
  world.py      WorldState / ShotPlan / Shot / Session 模型（含 speculative / patch / usage / drift_note）
  director.py   RuleDirector（关键词）+ LLMDirector（看图、兜底、连续性强制、意图预测、漂移检查）
  h3.py         H3 V2 客户端、Sand Ark 客户端、请求体校验与钳制、免费调用重试、MockH3
  media.py      ffmpeg 抽首/末帧、接缝 PSNR、占位片段、本地文件 → data URI
  pricing.py    目录价 + 实测 usage 计费（预算护栏用）
  session.py    SQLite 存储 + 回合循环（act / run_shot / retry_shot / resume_pending / advance / prefetch）
  server.py     FastAPI：会话、意图、重试、预生成开关、片段与末帧流、预估花费
  cli.py        终端循环（--prefetch）
web/index.html  前端：播放队列、意图输入、自动续拍与预生成开关、花费 / 接缝 / 漂移显示
tests/          60 项测试
.github/workflows/tests.yml  push / PR 跑 pytest
```

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/health` | 当前 provider / 模型 / 导演类型 / 单价 / 预算 |
| `POST` | `/api/sessions` | 新建会话（`location`、`style`、`time_of_day`、`weather`、`max_shots`、`prefetch`、`max_speculative`） |
| `GET` | `/api/sessions/{id}` | 世界状态 + 镜头列表 + `estimated_cost_usd` |
| `POST` | `/api/sessions/{id}/act` | 提交一个意图，返回镜头（后台生成）；命中预生成镜头时直接顶替 |
| `POST` | `/api/shots/{id}/retry` | 重新接管一个已提交但没拿到片段的镜头（不产生新任务） |
| `POST` | `/api/sessions/{id}/auto` | 开关自动续拍 |
| `POST` | `/api/sessions/{id}/prefetch` | 开关预生成缓冲 |
| `GET` | `/api/shots/{id}/clip` · `/frame` | 片段 / 末帧 |

## 可靠性

- **查询与下载自动重试**（免费且幂等）；**提交永不重发**（可能已计费）。
- **`run_shot` 兜底**：任何异常都记录在镜头上而不是打断会话。
- **`retry_shot`**：对已提交的任务重新轮询 / 下载 —— 下载阶段挂掉不会烧掉第二次生成。
- **`resume_pending`**：服务重启时自动接管在途镜头；`act` 遇到无人轮询的在途镜头会重新接管，
  避免一次崩溃把会话永久锁死（每会话只允许 1 个在途任务）。
- **接缝探针**：每段续拍自动比较“上一段末帧 vs 本段首帧”的 PSNR，低于阈值就打告警。
- **漂移检查**：每段完成后后台让导演看新末帧，判断画面是否与文字状态矛盾，结论写进镜头的 `drift_note`。
- **预生成缓冲**：猜测镜头有独立上限（`max_speculative`），不占用真实回合的在途名额；
  用户意图与猜测“宽松匹配”时直接采纳，否则标记 `superseded`。

## 成本与安全

- 每个会话有 `max_shots` 上限（默认 12）；`REALIZER_BUDGET_USD` 会在**提交前**拦截超支回合，
  被拦截的回合不产生任何任务，也不改动世界状态。
- 护栏按**实测 usage**（`output_seconds` + 超出免费额度的输入图）计价；拿不到 usage 的镜头退回目录价估算。
  已有 `task_id` 但最终 failed / superseded 的镜头**照样计入** —— 任务可能已被受理计费。
- 预估值仅供参考，以控制台实际计费为准。
- 本地抽出的末帧以 data URI 内联发送（几十 KB 的 JPEG），因此不需要对外暴露文件服务；
  但请求体上限 64 MB，大文件请改用公开 URL。
- 密钥只放 `.env`（已 gitignore），不要提交进仓库。

## 已验证 / 未验证

已验证（真实 API，2026-12-11，Highspeed 768P + MiniMax M4 导演）：

- **12 回合连续漫游**（街道 → 左转 → 小巷 → 观察 → 抬头看招牌 → 大雨 → 屋檐躲雨 → 雨停 → 书店 → 书架）：
  全部成功，第 0 段 t2v 之后 11 段全部 i2v 且无硬切。
- **镜头运动 PSNR 10.2–16.5 dB**：每一段都真的动了，没有“原地冻结”的回合。
- **无风格崩塌**：联系表上 12 帧始终是雨夜、霓虹、湿地面；书店内部的光照变化由意图本身解释。
- **导演视觉**：回放同一批末帧时，导演能逐回合读出画面里的具体物体并修正状态。
- **flat 响应的实测 usage**：`response_format=flat` 的查询返回 `usage`（`output_seconds`、`input_image_count`、
  `total_tokens`）以及 `resolution` / `duration` / `ratio` / `task_type`，计费因此可以从估算换成实测。
- **导演模型延迟**（同一意图，`effort=low`）：`MiniMax-M4` 10.0 秒；`MiniMax-M3.1-Flash` 5.8 秒，
  物体清单更细、prompt 用中文。默认仍是 M4（画质/一致性优先），需要更快可换 Flash。
- 预算护栏、请求体约束、重试 / 恢复路径、预生成命中 / 丢弃、漂移检查、实测计费、末帧抽取、
  Sand Ark 载荷与响应、mock 全链路：60 项测试通过。

**Sand AI（`provider=sand`，2026-12-11，magi-2；规则导演与 `MiniMax-M4` LLM 导演各跑了一轮）**：

- 用仓库代码跑通 2 回合（t2v → i2v，5 秒）：两段都 `ready`，**真实接缝 PSNR 30.14 dB**，无连续性告警。
- 输出 1920×1080、25 fps、请求 5 秒实际 5.2 秒、H.264 + AAC；t2v 约 92 秒、i2v 约 102 秒。
- **15 秒也被接受**：3 回合（t2v → i2v → i2v）全部 `ready`，接缝 29.01 / 32.04 dB，
  每段 378 帧 / 15.12 秒，端到端 225–252 秒/段，估算花费 $3.60（3 × 15 秒 × $0.08）。
- Ark 响应确实没有 `usage`，所以 `cost_usd` 为空，会话花费走目录价估算。
- 另用独立探测验证过一次 `first_frame` data URI 续拍：接缝 27.45 dB，而片段内部相邻帧是 24.7–25.4 dB，
  即接缝的变化量和正常运动一个量级。
- **20 秒也被接受**（直连 HTTP 探测，绕过钳制）：`status=succeeded`、`duration=20`、1080p、16:9、25 fps，
  实际 506 帧 / 20.24 秒，端到端 275.9 秒，估算 $1.60。据此把 `SAND_MODEL_LIMITS["magi-2"].max` 提到 20。
- **LLM 导演 + 15 秒**（`MiniMax-M4` 导演，3 回合 t2v → i2v → i2v）：三段全部 `ready`，
  接缝 **30.41 / 32.49 dB**，无连续性告警，**没有 drift_note**，延迟 166–218 秒/段，估算 $3.60。
  提示词比规则导演细得多（例如第三段明确写了「a single warmly lit second-floor window comes into frame」），
  抽查画面确认这扇暖光窗确实出现在第三段后半 —— 规则导演那次「镜头仰进全黑楼面」的翻车没有重演。
  代价是第 2 段后半整体偏暗（约占半段），黑色电影风格下可接受，但不是每个意图都这样。
- **20 秒的 `first_frame` 续拍也被接受**（走仓库的 `SandArkClient` + `build_sand_payload`，
  `h3_max_duration=20`）：`succeeded`、506 帧 / 20.24 秒、1080p、25 fps，端到端 322.7 秒。
- **但那一发的接缝很差：21.58 dB**（阈值 25，会打连续性告警）。源末帧与新片段第 0–25 帧的 PSNR
  恒定在 21.58–21.85 dB，所以不是淡入也不是解码问题；目视确认模型认出了场景（门、灯、砖巷）
  却**重新构图**（门拉远、露出大片湿石板路）。中心裁切/放大 1.0–2.2x 最多只把分数拉到 23.71 dB，
  说明几何是真的重画，不是变焦。
- **15 秒对照（同一锚点帧、同一提示词，只改时长）：23.02 dB，同样不贴首帧**，画面是同一种重构图。
  两档只差 1.4 dB，而会话内 15 秒的接缝是 29–32 dB —— **所以退化来自这个锚点/提示词，不是时长**。
  该锚点取自 20 秒 t2v 探测片段的末帧，YAVG 只有 8.4/255（极暗），且末两帧 78 dB（几乎静止），
  很可能是「极暗 + 近静止」的首帧让模型选择重画。**20 秒 i2v 在会话式锚点下是否贴首帧仍未验证。**

**已作废的结论**：早先报告的“接缝 PSNR 31.2–37.1 dB、零连续性告警”**量错了对象**。
探针比较的是「上传给 H3 的首帧」和「新片段实际首帧」——这两张本来就该一样，所以分数永远很高，
它并不能说明相邻两段接得上。真实接缝当时每次都会**回跳约 1 秒**（见下方故障 3）。

实测中修掉的三个真实故障：

1. 片段已提交（已计费）但下载时 TLS 断连，异常直接冒泡终止会话 → 现在下载重试 + 异常收敛到镜头。
2. 崩溃让镜头永久停在 `running`，而每会话只允许 1 个在途任务，会话被锁死 →
   现在 `retry_shot` / `resume_pending` / `act` 重新接管；那次被锁住的镜头已成功找回（未重复计费）。
3. `extract_last_frame` 用 `-sseof -1` 加 `-frames:v 1`，抽到的是**末尾前 23 帧**而不是最后一帧，
   于是每段 i2v 都从上一段倒数第 1 秒的画面续拍，接缝处画面回跳、观感突兀；
   而接缝探针恰好比较了同一张被上传的帧，所以一直显示完美。现在改成真正取最后一帧，
   并加了回归测试（占位片段带帧计数器，旧实现与真正末帧只有 21 dB，新实现 > 40 dB）。
   同一批已生成片段按各自锚点帧重剪后，接缝步长与前后运动一致（18.9–29.1 dB），不再回跳。

未验证：

- 超过 12 回合的漂移；2K 输出；`Lite` / `Max` / `NC` 等其他变体的实际表现。
- `last_frame` 单独使用、reference-to-video、callback 回调。
- **末帧修复后只用真实 API 跑过 3 回合的会话**（Sand，规则导演和 LLM 导演各一次）；MiniMax 侧的多回合长会话还没有用修复后的代码重跑。
- **Sand 侧只验证了 1080p / 16:9 / t2v + first_frame，时长 5 秒和 15 秒的完整会话**；6–14 秒没试过（15 秒一次就通过了），
  20 秒做过 t2v 探测和一次 `first_frame` 续拍（都被接受），但那次续拍的接缝只有 21.58 dB，同锚点的 15 秒对照也只有 23.02 dB ——
  **会话式锚点下的 20 秒 i2v 还没测**；20 秒以上是否被接受未知（当前 `SAND_MODEL_LIMITS` 上限是 20）；
  其它比例、`enhance_prompt`、`reference_image`、限流表现和错误体格式都没试。
- **预生成缓冲只经过单元测试**（mock provider）：命中采纳、未命中丢弃、独立上限、猜测不改世界状态。
  真实 API 下的命中率、猜测镜头的实际浪费比例还没有数据 —— 建议先小额度试。
- **漂移检查只经过单元测试**：真实画面上的误报 / 漏报率未知。
- 几何持久性：画面风格与语义连贯，但并没有真正的 3D 地图，街景细节每段会重新“合理化”。

## 参考

- [H3 V2 创建任务](https://platform.minimax.io/docs/api-reference/video-generation-v2-create)
- [H3 V2 查询任务](https://platform.minimax.io/docs/api-reference/video-generation-v2-query)
- [定价总览](https://platform.minimax.io/docs/pricing/overview)
- [MiniMax M 系列模型调用（OpenAI 兼容）](https://platform.minimax.io/docs/guides/text-generation)
- [MiniMax H3 发布博客](https://www.minimax.io/blog/minimax-h3)

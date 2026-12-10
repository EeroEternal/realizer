# Realizer

**LLM 宇宙 + Agent 导演 + DiT 实现器（MiniMax H3）** —— 一个可交互的生成式世界循环。

用户输入一个意图（“往前走”“左转进那家店”“下雨了”），Agent 导演更新世界状态并规划下一个镜头，
H3 把这个镜头渲染成 4–15 秒的片段，片段末帧回写进世界状态，成为下一段的起点。

> 定位说明：这是**准实时 / 交互式短片段循环**，不是连续实时世界模拟。
> 实测每段端到端 31–38 秒（Highspeed 768P，含轮询与下载），因此交互是“回合制”的；
> 长距离探索仍可能出现漂移。

## 架构

```
用户意图（文字 / 快捷方向）
        ↓
[Agent Director]  维护 World State，输出 state patch + ShotPlan
        ↓
[H3 Realizer]     POST /video_generation → 轮询 → 下载片段
        ↓
[Continuity]      ffmpeg 抽末帧 → 写回 World State
        ↓
前端按序播放片段队列
```

两个由代码强制的设计：

- **连续性不靠模型自觉**：只要上一段末帧存在且导演没有显式声明 `hard_cut`，
  计划会被强制成 `i2v`（末帧作为 `first_frame`）。导演每回合都会改写 `location`，
  所以“地点变了”不能当作切场景的信号 —— 走进便利店不是切镜头。
- **每会话同时只允许 1 个在途生成**：下一段必须基于**已完成**片段的末帧来规划，
  并行生成会各自从同一帧出发而漂移。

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
| `REALIZER_H3_PROVIDER` | `minimax` | `minimax` 官方 API；`mock` 离线占位片段 |
| `REALIZER_H3_API_KEY` | — | 也接受 `MINIMAX_API_KEY` |
| `REALIZER_H3_BASE_URL` | `https://api.minimax.cn/v2` | 国际站用 `https://api.minimax.io/v2` |
| `REALIZER_H3_MODEL` | `MiniMax-H3` | 见下方变体表 |
| `REALIZER_H3_RESOLUTION` / `RATIO` / `DURATION` | `768P` / `16:9` / `6` | 超出模型范围时会被钳制到合法值 |
| `REALIZER_H3_AUDIO` | `true` | `false` 输出无声片段 |
| `REALIZER_H3_PROMPT_EXPANSION` | 空 | 仅 Max / Max-Turbo：`disabled` / `balanced` / `quality` |
| `REALIZER_H3_POLL_INTERVAL` / `POLL_TIMEOUT` | `3` / `900` | 轮询间隔与超时（秒） |
| `REALIZER_DIRECTOR` | `auto` | `auto`（有 LLM key 用 LLM，否则规则）/ `llm` / `rule` |
| `REALIZER_LLM_BASE_URL` / `API_KEY` / `MODEL` | OpenAI 兼容 | 例：`https://api.minimax.io/v1` + `MiniMax-M4` |
| `REALIZER_LLM_REASONING_EFFORT` | 空 | M 系列思考深度 `low`–`max`；导演建议 `low`（实测 6–9 秒/次） |
| `REALIZER_DATA_DIR` | `data` | 片段、末帧、SQLite 会话库 |
| `REALIZER_MAX_PENDING_SHOTS` | `1` | 每会话在途生成上限 |
| `REALIZER_BUDGET_USD` | `0` | 每会话预估花费硬上限（按目录价估算），`0` 关闭 |

### H3 变体与目录价（国际站，美元 / 输出秒）

| 模型 | 分辨率 | 时长 | 768P 价 | 备注 |
|------|--------|------|---------|------|
| `MiniMax-H3` | 480P / 768P / 2K | 4–15s | $0.08 | 质量优先；2K $0.13 |
| `MiniMax-H3-Highspeed` | 480P / 768P | 4–15s | $0.06 | 质量与速度平衡，**本项目实测用这个** |
| `MiniMax-H3-Lite` | 480P / 768P | 4–15s | $0.04 | 最便宜；不支持 `adaptive` 比例 |
| `MiniMax-H3-Max` / `-Max-Turbo` | 480P / 768P | 5–15s | $0.08 / $0.04 | 支持 `extra.prompt_expansion_mode` |
| `MiniMax-H3-MG` | 768P / 2K | 4–15s | $0.04 | 第三方托管 |
| `MiniMax-H3-NC` | 480P / 768P | 4–15s | $0.03 | 快速预览；不支持 `adaptive` 比例 |

每个任务的前 5 张输入图免费，所以“末帧续拍”不产生额外输入费用。

## 目录

```
realizer/
  config.py     环境变量配置（自动读取 .env）
  world.py      WorldState / ShotPlan / Shot / Session 模型
  director.py   RuleDirector（关键词）+ LLMDirector（OpenAI 兼容，带兜底与连续性强制）
  h3.py         H3 V2 客户端、请求体校验与钳制、MockH3
  media.py      ffmpeg 抽末帧、占位片段渲染、本地文件 → data URI
  pricing.py    目录价估算（预算护栏用）
  session.py    SQLite 存储 + 回合循环（act / run_shot / advance）
  server.py     FastAPI：会话、意图、片段与末帧流、预估花费
  cli.py        终端循环
web/index.html  前端：播放队列、意图输入、自动续拍开关、花费显示
tests/          31 项测试
```

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/health` | 当前 provider / 模型 / 导演类型 / 单价 / 预算 |
| `POST` | `/api/sessions` | 新建会话（`location`、`style`、`time_of_day`、`weather`、`max_shots`） |
| `GET` | `/api/sessions/{id}` | 世界状态 + 镜头列表 + `estimated_cost_usd` |
| `POST` | `/api/sessions/{id}/act` | 提交一个意图，返回镜头（后台生成） |
| `POST` | `/api/sessions/{id}/auto` | 开关自动续拍 |
| `GET` | `/api/shots/{id}/clip` · `/frame` | 片段 / 末帧 |

## 成本与安全

- 每个会话有 `max_shots` 上限（默认 12）；`REALIZER_BUDGET_USD` 会在**提交前**按目录价拦截超支回合，
  被拦截的回合不产生任何任务，也不改动世界状态。
- 预估值仅供参考，以控制台实际计费为准。
- 每次生成都是一次付费任务：提交结果不确定时（网络超时）**不会自动重发**，以免重复扣费。
- 本地抽出的末帧以 data URI 内联发送（几十 KB 的 JPEG），因此不需要对外暴露文件服务；
  但请求体上限 64 MB，大文件请改用公开 URL。
- 密钥只放 `.env`（已 gitignore），不要提交进仓库。

## 已验证 / 未验证

已验证（真实 API，2026-12-11，Highspeed 768P + MiniMax M4 导演）：

- 三回合连续行走（往前走 → 左转进便利店 → 突然下起大雨）全部成功：
  t2v 37.5s、i2v 34.1s（8s 片段）、i2v 35.9s，端到端含轮询与下载。
- 连续性肉眼核对：每段首帧与上一段末帧一致；第 1 回合结束时镜头已在店内，
  第 2 回合从店门口回望街道且雨势明显变大，世界状态与画面一致。
- 导演 LLM：M4 `effort=low` 单次 6–9 秒，返回 JSON 合法；连续性强制规则生效（`hard_cut=false`）。
- 预算护栏、请求体约束、mock 全链路：31 项测试通过。

未验证：

- 长会话（>10 段）的漂移程度；2K 输出；`Lite` / `Max` / `NC` 等其他变体的实际表现。
- `last_frame` 单独使用、reference-to-video、callback 回调。
- 预生成缓冲（当前是严格顺序生成，下一段必须等上一段完成）。

## 参考

- [H3 V2 创建任务](https://platform.minimax.io/docs/api-reference/video-generation-v2-create)
- [H3 V2 查询任务](https://platform.minimax.io/docs/api-reference/video-generation-v2-query)
- [定价总览](https://platform.minimax.io/docs/pricing/overview)
- [MiniMax M 系列模型调用（OpenAI 兼容）](https://platform.minimax.io/docs/guides/text-generation)
- [MiniMax H3 发布博客](https://www.minimax.io/blog/minimax-h3)

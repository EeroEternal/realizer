# Realizer

**LLM 宇宙 + Agent 导演 + DiT 实现器（MiniMax H3）** —— 一个可交互的生成式世界循环。

用户输入一个意图（“往前走”“左转进那家店”“下雨了”），Agent 导演更新世界状态并规划下一个镜头，
H3 把这个镜头渲染成 4–15 秒的片段，片段末帧回写进世界状态，成为下一段的起点。

> 定位说明：这是**准实时 / 交互式短片段循环**，不是连续实时世界模拟。
> 每一段都需要一次异步生成任务，延迟取决于模型变体、分辨率和账号配额；长距离探索仍可能出现漂移。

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

关键设计：**连续性由代码强制，不靠模型自觉**。只要上一段末帧存在且地点没变，
导演产出的计划会被强制升级成 `i2v`（末帧作为 `first_frame`）；并且同一会话同时只允许
一个在途生成任务 —— 下一段必须基于**已完成**片段的末帧来规划，否则并行生成会各自从同一帧出发而漂移。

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
| `REALIZER_H3_MODEL` | `MiniMax-H3` | `MiniMax-H3`（768P/2K，4–15s）或 `MiniMax-H3-Max`（480P/768P，5–15s） |
| `REALIZER_H3_RESOLUTION` / `RATIO` / `DURATION` | `768P` / `16:9` / `6` | 超出模型范围时会被钳制到合法值 |
| `REALIZER_H3_POLL_INTERVAL` / `POLL_TIMEOUT` | `3` / `900` | 轮询间隔与超时（秒） |
| `REALIZER_DIRECTOR` | `auto` | `auto`（有 LLM key 用 LLM，否则规则）/ `llm` / `rule` |
| `REALIZER_LLM_BASE_URL` / `API_KEY` / `MODEL` | OpenAI 兼容 | 任何 chat completions 端点 |
| `REALIZER_DATA_DIR` | `data` | 片段、末帧、SQLite 会话库 |
| `REALIZER_MAX_PENDING_SHOTS` | `1` | 每会话在途生成上限 |

## 目录

```
realizer/
  config.py     环境变量配置
  world.py      WorldState / ShotPlan / Shot / Session 模型
  director.py   RuleDirector（关键词）+ LLMDirector（OpenAI 兼容，带兜底）
  h3.py         H3 V2 客户端、请求体校验与钳制、MockH3
  media.py      ffmpeg 抽末帧、占位片段渲染、本地文件 → data URI
  session.py    SQLite 存储 + 回合循环（act / run_shot / advance）
  server.py     FastAPI：会话、意图、片段与末帧流
  cli.py        终端循环
web/index.html  前端：播放队列、意图输入、自动续拍开关
tests/          导演、请求体校验、mock 全链路测试
```

## API

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/api/health` | 当前 provider / 模型 / 导演类型 |
| `POST` | `/api/sessions` | 新建会话（`location`、`style`、`time_of_day`、`weather`、`max_shots`） |
| `GET` | `/api/sessions/{id}` | 世界状态 + 镜头列表 |
| `POST` | `/api/sessions/{id}/act` | 提交一个意图，返回镜头（后台生成） |
| `POST` | `/api/sessions/{id}/auto` | 开关自动续拍 |
| `GET` | `/api/shots/{id}/clip` · `/frame` | 片段 / 末帧 |

## 成本与安全

- 每个会话有 `max_shots` 上限（默认 12），**自动续拍会持续消耗额度**，不用时请关掉。
- 每次生成都是一次付费任务：提交结果不确定时（网络超时）**不会自动重发**，以免重复扣费。
- 本地抽出的末帧以 data URI 内联发送（几十 KB 的 JPEG），因此不需要对外暴露文件服务；
  但请求体上限 64 MB，大文件请改用公开 URL。

## 已验证 / 未验证

已验证（本仓库测试覆盖，19 项通过）：

- 请求体构造与约束：`first_frame`/`last_frame` 与 `reference_*` 互斥、t2v 必须显式 ratio、
  reference audio 必须伴随图像或视频、时长/分辨率按模型钳制、prompt 长度上限。
- 导演连续性：首段 `t2v`、次段自动 `i2v` 并挂上末帧；LLM 返回 `t2v` 且地点未变时强制升级。
- 全链路（mock）：会话 → 生成 → 下载 → 抽末帧 → 回写 → 下一段从该帧接续；片段与末帧 HTTP 可取。

未验证（需要真实 key 与额度）：

- 真实 H3 生成的**延迟、画质、角色一致性、长会话漂移程度**。
- 末帧作为 `first_frame` 时 H3 的实际接续效果（可能需要把分辨率/时长固定在某一档才稳定）。
- `last_frame` 单独使用：文档在组合说明里允许，但角色说明要求与首帧配对，本项目未做特殊处理。
- 具体价格、并发与速率限制。

## 参考

H3 V2 请求契约依据官方文档（创建 / 查询 / 重生成），本次实现读取的是一份标注
“来源核验日期 2026-10-06”的文档镜像，**未对真实 API 发起调用**：

- [video-generation-v2-create](https://platform.minimax.cn/docs/api-reference/video-generation-v2-create)
- [video-generation-v2-query](https://platform.minimax.cn/docs/api-reference/video-generation-v2-query)
- [video-generation-v2-regeneration](https://platform.minimax.cn/docs/api-reference/video-generation-v2-regeneration)

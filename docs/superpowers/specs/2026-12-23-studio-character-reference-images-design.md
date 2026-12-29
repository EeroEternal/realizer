# Studio 人物参考图与 H3 参考条件设计（方案 C）

日期：2026-12-23
状态：待实现批准

## 背景

当前 Studio 已经有：

- 人物文字描述 `PlanCharacter`
- 项目参考图 `ProjectReferences`（演员、服装、场景各一张）
- 单镜头的显式首帧绑定 `ProjectShot.reference_first_frame`
- H3 生成：首帧存在时走 `fl2va`，否则走 `t2va`
- Agent 评审、技术检查、手动接受与混合

实际使用中，人物的文字描述不足以让不同硬切镜头保持同一张脸和同一套造型。用户要求：

- 为每个人物生成多视角参考图
- 参考图的生成提示词可编辑
- 支持从外部导入参考图
- 之后每个分镜都要使用对应人物的参考图
- 使用 Seedream 5.5 生成参考图
- 不采用“用 Seedream 生成镜头关键帧”的方案 B；实测生成的关键帧还不如原来的首帧

## 目标

1. 在 Studio 中建立人物级多视角参考图库。
2. 用 TokenHub `doubao-seedream-5-5-261028` 生成参考图，提示词可修改、可重生成。
3. 支持从外部导入/替换每个视角。
4. 每个含人物的分镜都必须具备对应人物的参考图，否则不能生成视频。
5. 采用方案 C：
   - 连续镜头（`continue_previous` / `from_shot`，且有可用首帧）：继续使用上一镜末帧/指定首帧，H3 `fl2va`。
   - 硬切/新角度/新场景且有人物的镜头：使用人物参考图，H3 `ref2va`。
   - 无人物硬切镜头：继续 `t2va`。
6. 保留 Studio 的手动生成、手动接受、手动重拍；不自动接受、不自动重拍。

## 非目标

- 不生成 Seedream 镜头关键帧，不增加关键帧阶段。
- 不改变现有连续镜头的首帧继承规则。
- 不引入 H3 reference video / reference audio。
- 不做人物参考图的自动评审接受。
- 不改变现有任务中心和 session API。

## 已确认的技术事实

### Seedream

已用现有 TokenHub key 实测成功：

```text
POST https://ai-tokenhub.com/api/v3/images/generations
model: doubao-seedream-5-5-261028
```

- 同一把 key 可用（不是 `/api/v1`）
- `image` 支持多张参考图
- `image` 支持 `data:image/png;base64,...`
- 请求 `size` 的面积必须至少 921600 像素；`1280x720` 可用
- `image` 输入会反映在响应的 `usage.input_images`
- 支持 `watermark` 参数；生产默认应关闭水印

### H3

- 本地 vllm-omni H3 支持 `task-type combined`，同时加载 FL2VA/Ref2VA transformer
- `ref2va` 请求使用 `input_references`，不能同时使用 first_frame
- 本地 H3 服务允许最多 12 张 reference image（vllm-omni 当前限制）
- 现有 Realizer `h3.py` 的本地 `OmniClient` 只发送 first_frame，不支持 `input_references`

### Studio

- `ProjectReferences` 当前只有 `actors: dict[str, str]`，每人一张
- `reference_first_frame` 是单镜头显式首帧绑定，仍有价值
- 当前生成路径只根据 `plan.mode` / `first_frame` 构造 `ShotPlan`，没有人物参考图
- 当前 Agent review 不接收人物参考图

## 方案选择

- **A**：所有有人物的镜头都直接走 H3 `ref2va`。简单，但会丢失 `continue_previous` 的精确首帧连续性。
- **B**：Seedream 用“人物参考图 + 上一镜末帧”生成镜头关键帧，H3 `fl2va` 用关键帧作首帧。人物一致性和连续性兼顾，但实测生成关键帧质量不如原来的首帧，用户否决。
- **C（采用）**：按连续性分流。连续镜头保留原首帧；硬切/新角度使用人物参考图 + `ref2va`。人物参考图只用于人物一致性和硬切镜头，不再生成整镜关键帧。

## 详细设计

### 1. 人物参考图库

每个人物拥有一组参考图视图。默认 4 个视图：

```text
front      正面全身
side       侧面全身
back       背面全身
closeup    面部特写
```

视图可以按实现需要扩展为自定义视图，但 v1 先固定这四个，允许修改 prompt 和替换图片。

数据模型：

```text
ProjectReferenceView
  id: str                    # front | side | back | closeup
  label: str
  prompt: str                # 可编辑的生成提示词
  image: str | None          # 项目 media 相对路径
  source: generated | imported | None
  stale: bool = False        # 依赖 front 的生成结果是否过期
  generated_at: float | None
  error: str | None
```

`ProjectReferences` 新增：

```text
actor_views: dict[str, list[ProjectReferenceView]]
```

旧的 `actors: dict[str, str]` 继续兼容，并在迁移时作为一个 `front` 视图读取。

### 2. 参考图的生成

- 使用 `SeedreamClient`，配置：
  - `image_model = doubao-seedream-5-5-261028`
  - `image_base_url = https://ai-tokenhub.com/api/v3`
  - `image_api_key` 优先使用独立配置，未配置时回落到 `REALIZER_LLM_API_KEY`
- 每个视图的 prompt 默认由人物描述生成，用户可在 UI 直接修改。
- 生成顺序：
  1. 先生成 `front`
  2. `side`、`back`、`closeup` 将 `front` 作为 Seedream 的参考图，再生成
  3. 所有生成结果下载到项目媒体目录并保存
- `front` 改变或从外部导入后：
  - 依赖它的生成视图标记 `stale=true`
  - 不自动删除旧图
  - 用户可单个重新生成或全部重新生成
  - `stale` 视图不满足人物参考图门槛，也不会发送给 H3；因此 front 改变后，H3 `ref2va` 会先只用当前可用的 front，直到其他视图重新生成
- 外部导入：
  - 每个视图独立上传 PNG/JPEG（沿用 Studio 8 MiB、16 MP 限制）
  - 导入后 `source=imported`，替换当前视图
- 不自动重试 Seedream 失败；失败状态保留，用户可手动重试。

生成时机：

- 默认在 `plan_scene` 成功后，为尚未生成参考图的人物自动排队一次参考图生成任务。
- 也可以手动点击“生成人物参考图”。
- 已有参考图不重复自动覆盖，用户可手动重生成。

### 3. 分镜与参考图绑定

- 走 `ref2va` 的含人物分镜，必须为其中每个人物提供**当前且非 stale 的 `front` 参考图**；缺少时禁止生成。走 `fl2va` 的镜头使用首帧，不因缺少人物参考图而被阻止。
- `side`、`back`、`closeup` 可选；只有当前且非 stale 的视图会发给 H3。
- 分镜不需要单独保存一份人物参考图副本；它从人物参考图库按 `shot.characters` 自动解析。
- 这样同一个人物在不同分镜使用同一组参考图，避免参考图本身不一致。
- UI 在分镜卡片显示：
  - 使用的人物
  - 每个人物的视图数量
  - 缺失的参考图
  - 当前 H3 任务模式（`fl2va` / `ref2va` / `t2va`）

### 4. 生成策略（方案 C）

H3 路由在真正构造请求时动态计算；`ShotPromptPlan.mode` 是提示词规划阶段的建议值，不是最终任务类型。分镜 UI 显示动态计算出的 `effective_mode`。参考图在 plan_scene 后自动生成不会使已有 `plan` 失效，也不会要求重新 `plan_shot`。

构造 H3 请求时按以下优先级：

1. **显式或继承的首帧存在**
   - 包括 `shot.reference_first_frame`
   - `continue_previous` 且前一镜有 accepted 首帧
   - `from_shot` 且源镜头有 accepted 首帧
   - 使用 H3 `fl2va`
   - 保留现有 `first_frame_source` / `first_frame_attempt` 记录
2. **没有首帧、且分镜有人物**
   - 使用人物参考图
   - 使用 H3 `ref2va`
   - 不发送 first_frame
   - 需要 H3 服务以 `combined` 模式启动
3. **没有首帧、且分镜无人物**
   - 使用 H3 `t2va`

### 5. H3 请求

`OmniClient` 需要新增 `ref2va` 分支：

```text
无 reference_images:
  有 first_frame -> task=fl2va，input_reference
  无 first_frame -> task=t2va

有 reference_images:
  task=ref2va，input_references=[...]
  不发送 first_frame
```

`ShotPlan.mode` 在 ref2va 时使用 `r2v`，`reference_images` 使用项目内的图片路径。

参考图选择：

- 按 `shot.characters` 顺序
- 每个角色按 `front, side, back, closeup` 顺序
- 只选择当前且非 stale 的视图
- 最多 12 张；超过时明确报错，要求减少人物/视图，不静默截断
- 在发送给 H3 的 prompt 前附加简短的 reference manifest，例如：
  ```text
  Reference images: 1-4 = 王邈 (front, side, back, closeup); ...
  ```
  让模型知道每张参考图属于谁

H3 服务必须使用：

```text
--task-type combined
```

如果服务没有加载 Ref2VA，`ref2va` 请求返回明确错误，提示用户重新启动 H3。

### 6. 失效规则

- 参考图新增/替换/删除（包括补上原本缺失的参考图）：
  - 若该人物参与 `ref2va` 硬切镜头，或该镜头原本因缺图无法生成、现在路由变为 `ref2va`，则该分镜的 `state_revision` 增加，旧 attempt 变成旧版本，不能接受；原先已接受的 `t2va` attempt 也不会自动保留为当前版本。
  - 若该分镜的 accepted 末帧被下游 `continue_previous` / `from_shot` 用作首帧，下游按现有 frame-dependency 规则递归失效。
  - 连续镜头不发送参考图，参考图变化不改变其视频生成输入；但仍需满足“有当前 front 参考图”的门槛。
- `front` 变化时，依赖它的生成视图标记 `stale`；用户重新生成后可清除。`stale` 视图不参与 H3。
- 人物描述、服装、角色元数据变化时：
  - 现有 `plan_stale` / 失效规则继续生效。
  - 该人物的 `source=generated` 参考视图标记 `stale`，用户编辑过的 `prompt` 保留；
  - `source=imported` 的参考图不因描述变化自动失效，由用户负责更新；
  - 需要重新生成或导入当前视图后，硬切镜头才能再次使用 `ref2va`。
- 分镜 `characters` 修改继续沿用现有 `plan_stale` / 失效规则。
- 只有在需要 `ref2va` 时才要求当前 `front` 参考图；缺少时禁止开始视频生成并给出具体缺失人物。`fl2va` 使用首帧，不需要人物参考图。

### 7. 评审

- 当前 Agent 评审仍以视频、contact sheet、首帧、技术检查为主。
- 参考图存在时，评审 payload 增加参考图路径，供 Agent 检查人物身份一致性。
- 不新增自动接受、自动重拍逻辑；评分与人工接受门槛保持现状。

### 8. API 与 UI

建议新增：

```text
POST /api/projects/{id}/references/actors/{actor}/generate
POST /api/projects/{id}/references/actors/{actor}/views/{view}/import
PATCH /api/projects/{id}/references/actors/{actor}/views/{view}
```

- 生成是异步 job，沿用项目单个 active job、轮询状态和错误记录
- 更新 prompt 是轻量 PATCH
- 导入参考图用与当前 `/references` 一致的 data URL/PNG/JPEG 校验
- 现有 `/references` 接口保留，用于演员、服装、场景的单图兼容路径；其中 actor 上传/删除必须更新 `actor_views[actor].front`，不能另写一套与 `actor_views` 并行的真相源
- `references.actors` 旧字段只作为迁移读取来源；新写入以 `actor_views` 为准

UI：

- 场景计划面板中增加每个人物的参考图卡片
- 展开视图：缩略图、可编辑 prompt、生成、外部导入、删除/重生成
- 分镜面板增加参考图绑定状态和缺失提示
- 显示动态计算出的有效 H3 模式（`fl2va` / `ref2va` / `t2va`）
- 生成视频按钮在缺少当前 `front` 参考图或没有 `plan` 时禁用
- 参考图变化时显示“旧版本不能接受”的既视提示

### 9. 配置

新增设置：

```text
REALIZER_IMAGE_MODEL=doubao-seedream-5-5-261028
REALIZER_IMAGE_BASE_URL=https://ai-tokenhub.com/api/v3
REALIZER_IMAGE_API_KEY=           # 可留空，回落到 REALIZER_LLM_API_KEY
```

参考图默认 `size=2K`、`watermark=false`；H3 参考图路径由项目媒体目录提供。

## 约束与风险

- H3 `ref2va` 需要以 `combined` 模式运行；现有 `fl2va` 服务不能处理 `ref2va`
- 1 个镜头最多 12 张 H3 参考图；4 个默认视图 × 3 个人物刚好达到上限
- Seedream 自动生成参考图会产生 API 费用；生成任务失败不应阻塞已经完成的镜头
- H3 参考模式生成速度可能比 `fl2va` 慢，需在 102 上实测
- 参考图由 Seedream 生成，人物身份也需要人工检查；外部导入是质量补救路径

## 测试与验收

至少覆盖：

1. Seedream 请求：`/api/v3/images/generations`、base64 多图、错误处理、下载保存
2. `front -> side/back/closeup` 生成顺序与 `stale` 规则
3. 外部导入、删除、prompt 修改
4. 分镜参考图解析、缺失时禁止生成
5. H3 C 策略：
   - 连续镜头 -> `fl2va`
   - 有首帧的硬切 -> `fl2va`
   - 无首帧有人物 -> `ref2va`
   - 无人物 -> `t2va`
6. H3 `ref2va` 请求映射和 12 张上限
7. 参考图变化后硬切镜头 attempt 失效
8. 现有测试不回归：单首帧、continuity、accept、mix、review
9. 真实 H3 `combined` 服务 smoke：至少一个 `ref2va` 请求成功返回视频

## 待实现验证

- H3 `ref2va` 在 102 的四卡 `combined` 服务上实际出片质量与速度
- Seedream `watermark=false` 是否被 TokenHub 接受（建议实现时确认）
- 多个人物时 reference manifest 是否被模型正确理解
- 参考图生成时 `front` 作为 image input 对 side/back/closeup 的一致性收益

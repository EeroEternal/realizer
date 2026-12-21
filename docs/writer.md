# 从一句创意开始制作

[《伞下回音》可编辑示例](../examples/umbrella.json)以本机编剧模型的输出为基础，人工调整了道具、动作和父女关系。可直接用 `realizer-film examples/umbrella.json --plan-only --out data/umbrella-preview` 检查，不需要连接编剧服务。

`realizer-film --idea` 调用编剧模型生成故事梗概、角色设定、场景和分镜，再用 Film Studio 的项目规则检查演员引用、场景和首帧来源。模型只能返回剧本字段。外部文件、生成服务、镜头数量、时长和重拍次数由制作侧控制。

## 编剧服务

| 选项 | 连接方式 |
| --- | --- |
| `--writer local`（默认） | 使用[本地视觉服务](local-vision.md)的文本接口，模型别名 realizer-vision，端口 18084 |
| `--writer cpu` | 使用工作站上的 OpenAI 兼容文本服务，模型别名 realizer-writer，端口 18085 |
| `--writer configured` | 使用 REALIZER_LLM_BASE_URL、REALIZER_LLM_MODEL 和相应密钥。会把创意和修订内容发送到配置的服务，可能产生费用 |

前两个选项只连接回环地址，不携带云端密钥，需要服务支持 JSON Schema 输出。程序不会自行切换服务。编剧服务与视频生成、视觉审片可以独立选择。

本机测试使用 llama.cpp 的 llama-server 和 Qwen3-1.7B-Q8_0.gguf。安装该程序并准备模型后，在另一个终端启动。

```bash
llama-server -m /path/to/Qwen3-1.7B-Q8_0.gguf -a realizer-writer \
  --host 127.0.0.1 --port 18085 -c 8192 -np 1 -t 8 --reasoning off \
  --chat-template-kwargs '{"enable_thinking":false}'
```

## 预览剧本

```bash
uv run --extra studio realizer-film \
  --idea '雨停后，一名修伞匠发现最后一把无人认领的红伞里藏着女儿小时候画的回家地图。' \
  --writer cpu --shots 4 --duration 5 --takes 1 --retakes 1 \
  --plan-only --out data/umbrella-plan
```

`--plan-only` 会请求编剧模型，跳过视频生成和视觉审片。剧本未通过校验时最多请求一次修订。再次失败会停止。每次运行请使用新目录。

- brief.json 保存创意、模型名称和拍摄参数。
- screenplay.json 保存标题、梗概、角色、场景和每镜的动作、布光、运镜及结尾状态。
- project.json 是可编辑的制作项目，能加入[演员档案](actor-profiles.md)、[剧情条件](story.md)及[声音素材](performance.md)。
- outline.json 给出每镜的实际提示词、接拍来源和生成次数上限。上一镜的结尾状态会进入下一镜的提示词。

默认四镜，每镜请求 5 秒、首轮一个候选、最多重拍一次，最多请求 8 段视频。允许 1 至 32 镜、每镜 5 至 14 秒、1 至 8 个首轮候选以及 0 至 4 次重拍。模型的上下文长度和服务超时可能限制实际可生成的剧本长度。模型有时会误解创意，建议核对分镜中的道具、动作与角色出场。

## 制作

去掉 `--plan-only` 后会继续制作，成片和报告写入输出目录的 film 子目录。默认 mock 模式生成测试图案，适合验证剪辑和计时。真实制作加上 `--provider omni` 并配置 FastH3。需要真实视觉审片时另加 `--local-vision` 或 `--vision`，否则沿用技术评分。

如已预览并编辑项目，可以直接复用以下命令，避免重新编剧。

```bash
uv run --extra studio realizer-film data/umbrella-plan/project.json \
  --provider omni --local-vision --out data/umbrella-film
```

# 多场景剧本与剧情连续性

[《末班渡轮》四镜头示例](../examples/story.json)在码头镜头之间插入一段茶杯回忆。回到码头时，第三镜从第一镜的末帧接拍。第四镜切到近景，林认出船上的哥哥。

## 拍摄前核对分镜

```bash
uv run --extra studio realizer-film examples/story.json --plan-only --out data/story-plan
```

该命令只解析和校验项目，写出 outline.json。无需启动 Blender、生成服务或审片模型。检查每镜的 prompt、接拍来源 anchor_shot、计划写入的 updates 以及最多可能发出的生成请求数 max_generations。镜头编号从 1 开始。导入镜头的生成请求数为 0。planned_final_story 表示所有镜头都入选时的预计状态。

## 编写剧本

- **场景**。scenes 把场景标识映射到 title 与 setting。title 用于章节，setting 写入生成和视觉审片的提示词。声明了场景表时，每镜都要指定已定义的 scene。未使用场景表的旧项目仍可直接运行。
- **剧情记忆**。story.facts 保存诸如船的位置、道具归属等当前状态。同名键更新后会覆盖旧值。保持内容简短，所有当前事实都会进入下一镜的提示词。
- **人物关系**。story.relationships 以角色为起点和终点，单向记录一个角色对另一个角色的认识。双方都要在 actors 中声明。只有至少一方出镜时才把该关系加入提示词。未出镜角色可以作为剧情背景。双向关系需要分别填写。
- **前置条件**。镜头中的 requires 只检查列出的 facts 与 relationships，按字符串精确比较。项目加载时按镜头顺序预演状态变化，缺失或相矛盾的条件会导致校验失败。
- **结果**。updates 使用相同结构，只修改列出的项目。当前镜头的预期变化要写进 prompt，更新值从下一镜开始生效。剧情状态由剧本指定，系统不会从画面自动确认某件事已经发生。

例如下列分镜要求渡轮已经抵达，并在该镜入选后更新人物关系。

```json
{
  "scene": "arrival",
  "cast": {"Lin": {}},
  "requires": {"facts": {"ferry": "arriving"}},
  "prompt": "Lin recognizes Wei off camera and smiles.",
  "updates": {"relationships": {"Lin": {"Wei": "has recognized her brother on the ferry"}}}
}
```

## 接拍和剪辑

continue_previous 从紧邻的上一镜接拍。resume_scene 从同一场景最近一次入选的镜头接拍，适用于中间插入其他场景的情形。首次进入场景时不能使用 resume_scene。两种方式都与 first_frame、portrait_of、use_previs 互斥。省略这些字段会独立开镜。选择接拍会影响生成首帧和接缝检查，无法自动修正导入视频中已存在的跳切。

```bash
uv run --extra studio realizer-film examples/story.json --provider omni --out data/story-run
```

以上命令会调用真实生成服务。可按需加上 [本地视觉审片](local-vision.md) 参数。每次运行使用新目录。每镜入选并提取末帧后，report.json 的 story 才会向前推进。各镜的 story_before、story_after 和 anchor_shot 可用于复查。一次拍摄失败时，已完成镜头的剧情记录仍然保留。

工具按 shots 顺序拼接胜出片段。相邻同场景镜头合并为一个章节，离开再返回时另起一章。timeline.chapters 按实际成片的 24 fps 帧号记录起止位置，包含 start_frame，不包含 end_frame。章节同时写入 chapters.ffmetadata 和 MP4。可用以下命令查看播放器收到的章节信息。

```bash
ffprobe -v error -show_chapters -of json data/story-run/master.mp4
```

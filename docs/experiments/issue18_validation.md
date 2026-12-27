# Issue #18 扩散导演复验

2026-12-26。导演使用 Gemini 4 Hydrogen，匿名评审使用 Gemini 4 Neon。逐对结果与成本估算见[实验记录](issue18_hydrogen_neon_validation.json)。

## 如何读结果

主实验包含车站转头、灯塔扫光和咖啡馆对白，使用种子 101、202、303、404，每组 12 条首拍。A 使用默认参数，B 使用固定规则，C 由模型规划。每条最多重拍一次。主实验共生成 58 条视频，原始 C 和 B 各通过 5 条。

在 C 组中，3 条车站首拍被诊断为运动异常，原来的导演重拍沿用了首拍种子。回放保留原首拍、原导演参数与素材，统一将这 3 条重拍换成下一个种子。每个位置只计一次重拍。3 条里有 1 条从失败转为通过，其余 2 条仍失败。回放结果与原始实验分开报告，不能视为独立复验。

| 主实验 | 首拍通过 | 重拍后通过 | 平均光流误差 | 平均亮度跳变 |
| --- | ---: | ---: | ---: | ---: |
| A 默认 | 5/12 | 6/12 | 3.867 | 7.751 |
| B 固定规则 | 4/12 | 5/12 | 3.800 | 5.520 |
| C 原始 | 5/12 | 5/12 | 4.150 | 6.320 |
| C 换种子回放 | 5/12 | 6/12 | 4.066 | 6.337 |

回放中 C 比 B 多通过 1 条，平均亮度跳变高 0.817，低于允许的退化上限 1.0。C 与 A 的通过数相同。灯塔的 4 个种子在三组中都没有通过，扫光造成的曝光变化仍需进一步区分。光流检查逐段判定，均值低于阈值的镜头仍可能有局部异常。

每对 B/C 最终镜头按两个顺序送审，模型只看到目标描述和两段视频。两次都投给同一组才计胜，两次都判平才计平，其余单列。回放后 C 胜 5 对、B 胜 1 对、平局 3 对、顺序不一致 3 对。这是模型偏好数据。人工评分尚未收集。

## 独立复验结论

12 条独立样本均首拍通过。A、B、C 各通过 4/4，C 比 B 的通过率提升为零，未达到预设的 5 个百分点。C 平均亮度跳变为 0.769，B 为 1.052。C 平均光流误差为 3.252，B 为 3.120。Neon 在 4 对视频的正反顺序中都选择了 C，但每组只有 4 条且均未触发重拍，无法据此验证换种子策略的独立收益。

保留实验状态。下一轮应在独立的运动异常样本上检验重拍收益，并完成真人匿名评审。工作区 data/issue18-check/blind-review.zip 含 36 条回放后主实验视频、12 条独立复验视频与空白评分表。对照表单独保存，不随评分包分发。

## 复验条件

- 独立复验使用雨巷撑伞和暮色渡轮，配对种子为 505、606，文生视频。主实验使用首帧引导，跨路由比较有局限。
- FastH3 使用 4 张 RTX 6000D 和四步 Turbo LoRA。表中的时间按引擎端到端耗时统计，未乘卡数。导演费用根据令牌估算，未计入额外评审调用。
- 视频生成时运行的是修正能力声明前的引擎。已核实管线忽略 guidance_scale 和 negative_prompt，不能将效果归因于这两项参数。当前代码根据管线实际输入报告能力。
- 另有两条路由检查。文生视频样本通过，Ref2VA 样本成功生成但局部运动检查失败。后者只提供了一张参考图，不能据此判定多图一致性。
- 通过率提升要求至少 5 个百分点。平均亮度跳变与平均光流误差各自最多退化 1.0。每条最多 240 秒、导演费用估算上限 0.10 美元。单条视频的最低评分为 93，亮度跳变上限 6，光流误差上限 7.5，有首帧时接缝 PSNR 至少为 28 dB。

## 复跑

在环境中配置 REALIZER_OMNI_BASE_URL、REALIZER_LLM_BASE_URL、REALIZER_LLM_MODEL 和 REALIZER_LLM_API_KEY。主实验素材目录应包含 station_turn_anchor.png、lighthouse_beam_anchor.png 和 cafe_dialogue_anchor.png。以下命令按当前代码运行，模型返回与采样结果可能变化。每个已完成组合的 result.json 保存在对应视频目录中。

```bash
python -m realizer.experiments.ablation_runner --provider omni --protocol main --anchors-dir data/anchors --out data/main
python -m realizer.experiments.ablation_runner --provider omni --protocol holdout --out data/holdout
```

匿名评审命令会向 Gemini 发送目标提示词与 B、C 两组最终视频。使用环境变量 GEMINI_API_KEY 提供凭据。

```bash
python -m realizer.experiments.blind_review data/main/ablation_report.json
python -m realizer.experiments.blind_review data/holdout/ablation_report.json
```

## 离线人工偏好评审

在实验目录准备好私有配对表与匿名视频后，可从仓库根目录构建页面。只把生成的 review 目录交给评审者，配对表留在实验端。

```bash
root=data/issue18-check
python -m realizer.experiments.human_review build "$root/private/blind_key.json" "$root/sync" "$root/review"
python -m realizer.experiments.human_review summarize "$root/private/blind_key.json" ratings-*.json
```

每位评审用独立代号打开 index.html，按随机顺序观看 16 组视频，每组 3 段，分别给出 1 至 5 分的整体偏好，允许同分。浏览器本地保存进度，全部完成后导出 JSON。汇总时检查代号重复、缺失评分及分值范围。主集与保留集分开计算各组均分及 C 对 B 的配对胜平负。配对数包含多位评审对同一镜头的评分，不能当成独立镜头数量。此页只收集整体偏好，分项评分仍可使用原始 CSV。

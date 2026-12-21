# V3.3 对白、音效与配乐

在本地工作室打开一部已完成的影片，选择镜头并进入「声音」。

1. 给出镜演员选择声线。同一角色跨镜头共用一个语音模型说话人编号。可以试听，不能从演员参考图克隆声音。
2. 添加中文台词，把起点设为相对本镜的秒数。每镜最多八句，每句最多 120 个字符。为下一句留足时间，合成时最多加速到 1.24 倍。超长时请缩短台词或提前起点。
3. 单人镜头可勾选「按口型对齐时间」。系统用下颌运动和语音强度估计时间差，按 24 帧时间线移动对白。多人、缺少人脸模型、信号不明确或移动后越界时保留原入点。此功能不修改嘴部画面。
4. 选择温暖、轻快或悬疑配乐。系统按片名、风格和成片时长生成器乐轨，对白期间自动压低配乐。原片已有对白时，可将「对白镜头原声」设为静音，避免双声。
5. 选择「用原片重新配音」另存为新版本。该操作沿用入选素材，无需重新生成视频。修改镜头或演员后需要另行拍摄。成片旁可以下载对白 WAV、音效 WAV、配乐 WAV 和带角色名的 SRT 字幕。

## 本地安装

在仓库根目录执行以下命令。需要 FFmpeg，语音文件放在默认模型目录。自定义模型根目录可设置环境变量 `REALIZER_MODEL_DIR`。

```bash
mkdir -p data/models/aishell3
(
  set -e
  cd data/models/aishell3
  base=https://huggingface.co/csukuangfj/vits-zh-aishell3/resolve/ae95e353daa4b3fa413d5ec298532a1ae37300cc
  for file in vits-aishell3.int8.onnx tokens.txt lexicon.txt
  do
    curl -fLsS "$base/$file" -o "$file"
  done
  sha256sum -c - <<'HASH'
5ef667dbbe0795688da93d779828cf38e6ad8ef8e82aa7dc5804873a50556057  vits-aishell3.int8.onnx
50b45a7b7de1752fd3c7b4755661c285f1547f59186eca2281089a81307ad953  tokens.txt
ab2e61d357551e7b24ddd965d924aca784c20165ff58c150794e539c6b5e9e35  lexicon.txt
HASH
)
```

需要按口型对齐时，再按[表演分析指南](performance.md)下载并校验 `data/models/face.task`。启动工作室后打开 [本机页面](http://127.0.0.1:18088/studio)。

```bash
uv run --extra studio --extra voice --extra performance uvicorn realizer.server:app --host 127.0.0.1 --port 18088
```

## 云端

[realizer.cloud](https://realizer.cloud) 会将本镜对白、声线描述、口型和配乐要求写入 MiniMax H3 提示词。确认付费生成前可以检查提示词。云端逐镜生成，实际发音、跨镜音色和音乐衔接取决于模型。精确固定说话人、试听、调整已有素材的对白时间和分轨导出均在本地完成。

## V3.3 表演和声音设计

- 每句可选自然、轻声、低落、欣喜、急切，并调整 0.7 至 1.4 倍语速。本机通过语速、音高和音量组合模拟语气，先点「试听」检查效果。成片合成时，如果台词过长，仍会尝试加速。
- 「全片嘴部动画」默认关闭。开启后按最终对白强度和 MediaPipe 面部关键点调整下唇开合。检测到多人、嘴部过小或明显侧脸时跳过相应帧。结果栏显示每镜处理帧数。它不能逐音素重建嘴形、牙齿和舌头，复杂遮挡可能出现变形。关闭后可从原始镜头重新混音。
- 环境可选室内、雨声或风声。选择脚步、滴答、敲门或机械声并设置相对本镜的秒数。脚步和滴答持续到本镜结束。混音时对环境和动作音一起压低音量，音效 WAV 保留压低前的声音。
- 全片采用同一配乐主题。每镜可设置轻柔、平稳或渐强，旋律和节拍跨镜延续。云端会把这些选择写进每镜提示词。

## 本地授权参考声线

仅使用本人或已获授权的声音。需要上一节的 voice 依赖。通过 [sherpa-onnx 的 ZipVoice 示例](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/zipvoice-tts.py)提供的模型在本机推理。首次安装在仓库根目录运行以下命令。

```bash
(
  set -e
  mkdir -p data/models/zipvoice data/models/voices
  cd data/models/zipvoice
  base=https://github.com/k2-fsa/sherpa-onnx/releases/download
  curl -fLsS "$base/tts-models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia.tar.bz2" -o model.tar.bz2
  curl -fLsS "$base/vocoder-models/vocos_24khz.onnx" -o vocos_24khz.onnx
  sha256sum -c - <<'HASH'
77219c8b40f4ee8d73a7f902305ff6c1128ef9b54461c41b4ca6ed890b6c2803  model.tar.bz2
bcb3b970e384161c4d634f0bb9e999ff1c471b34c9bc0b1049a5014065ed3cc0  vocos_24khz.onnx
HASH
  tar -xjf model.tar.bz2 --strip-components 1
)
```

将 3 至 15 秒、单声道、16 至 48 kHz 的 PCM16 录音放入 `data/models/voices/lin.wav`。用 `sha256sum data/models/voices/lin.wav` 计算摘要。确认授权后，在同一目录创建 `lin.json`，将下面的转写和摘要替换为实际值。

```json
{
  "authorized": true,
  "text": "录音逐字转写",
  "sha256": "录音的64位小写十六进制摘要"
}
```

刷新本地工作室，在「声音」的演员设置下选择参考声线并试听。录音留在本机，草稿只保存声线编号。移除授权文件后该声线将不可用于后续合成，已导出的音频和成片保留。授权标记由本机操作者维护，系统无法核实录音来源。

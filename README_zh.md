# Lean TTS ONNX

[English](README.md)

以纯汉字版模型为基础的独立推理仓库。输入参考音频、参考转写和目标文本，即可在 CPU 上用 ONNX Runtime 合成中英文语音，输出 24 kHz 单声道音频。

## 安装和推理

需要 Python 3.10 或更新版本。代码和模型包单独存放。将完整模型包放在本地目录。每套 FP32 模型包约 2.7 GiB。

```bash
python -m pip install .
lean-tts verify --model ./models/hanzi-base8
lean-tts infer --model ./models/hanzi-base8 \
  --reference-audio ./reference.wav \
  --reference-text "请核对参考音频的转写。" \
  --text "今天下午，我们在办公室见面。" \
  --seconds 3 --output ./generated.wav
```

| 模型包 | 权重 | 流式推理 |
| --- | --- | --- |
| `hanzi-base8` | 汉字版 800k EMA | 8 步，文本 CFG 5，语音 CFG 2 |
| `hanzi-dmd4` | 汉字版 DMD 2000 步 | 4 步，使用学生模型的蒸馏引导 |

目标文本直接填原文。中文按训练词表直接编码汉字，分句逗号归一化为半角，数字之间的全角逗号保留。参考转写加目标文本最多取 640 个 token，参考和生成音频共用 768 个 latent 帧的上下文。可用 `--seconds` 指定目标时长，省略时根据参考估计。

## 流式接口

将 `--output` 设为 `-`，CLI 会按块向 stdout 写入 24 kHz、单声道、s16le 裸 PCM。Python 接口 `LeanTTS.stream()` 返回逐块的 float32 PCM，可直接接入播放或服务端流式传输。

首个完整块为 8 帧（320 ms），后续完整块为 32 帧（1.28 s）。生成器复用 K/V 和卷积缓存。参考音频只做一次 RedAE 编码，每轮 RedAE 只解码当前新增的 latent。日志中的 TTFA 从读参考音频前开始计时，到第一段 PCM 可用为止，模型加载在计时前完成。

导出方法见[英文使用说明](README.md#export)，模型包文件说明见[模型包布局](docs/model-bundle.md)。

# LeanTTS

[English](README.md)

LeanTTS 自有源码采用 [Apache 2.0](LICENSE)。另见[模型权重许可](MODEL_LICENSE.md)和[第三方许可声明](THIRD_PARTY_NOTICES.md)。

以纯汉字版模型为基础的独立推理仓库。输入参考音频、参考转写和目标文本，即可在 CPU 上用 ONNX Runtime 合成中英文语音，输出 24 kHz 单声道音频。

## 仓库结构

- 根目录的 `infer_onnx.py`、`infer_torch.py` 和 `app.py` 分别运行 ONNX、PyTorch 和网页 Demo。
- `prepare_data.py`、`train.py` 和 `distill.py` 分别用来准备数据、训练基座和跑 DMD。
- `lean_tts_onnx/` 是可导入的实现，`onnx/` 放导出图的实现，`configs/` 和 `examples/` 放配置和示例。

安装后也可以使用 `lean-tts`、`lean-tts-demo`、`lean-tts-torch`、`lean-tts-encode-data`、`lean-tts-prepare-data` 和 `lean-tts-dmd` 命令。

## 安装和推理

需要 Python 3.10 或更新版本。代码和模型包单独存放。将完整模型包放在本地目录。每套 FP32 模型包约 2.7 GiB。

```bash
python -m pip install .
python infer_onnx.py verify --model ./models/hanzi-base8
python infer_onnx.py --model ./models/hanzi-base8 \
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

## 浏览器 Demo

```bash
python -m pip install '.[demo]'
python app.py --model ./models/hanzi-dmd4 --threads 4
```

打开 `http://127.0.0.1:7860`，上传或录制参考音频并填写参考转写和目标文本。页面播放完成后的 WAV。需要逐块处理 PCM 时，可以接下面的 Python 接口。

## 流式接口

将 `--output` 设为 `-`，CLI 会按块向 stdout 写入 24 kHz、单声道、s16le 裸 PCM。Python 接口 `LeanTTS.stream()` 返回逐块的 float32 PCM，可直接接入播放或服务端流式传输。

首个完整块为 8 帧（320 ms），后续完整块为 32 帧（1.28 s）。生成器复用 K/V 和卷积缓存。参考音频只做一次 RedAE 编码，每轮 RedAE 只解码当前新增的 latent。日志中的 TTFA 从读参考音频前开始计时，到第一段 PCM 可用为止，模型加载在计时前完成。

[Python 示例](examples/stream_to_wav.py)可直接运行，演示如何把 PCM 逐块写入 WAV 并记录每块的到达时间。

## PyTorch 和训练

```bash
python -m pip install '.[training]'
python infer_torch.py --checkpoint ./checkpoints/step_800000.pt \
  --codec-dir ./models/hanzi-base8 --reference-audio ./reference.wav \
  --reference-text "这是参考音频的转写。" \
  --text "今天下午，我们在办公室见面。" --output generated.wav
```

文本编码器和生成器由 PyTorch 执行，音频编解码使用匹配的 RedAE ONNX 图。基础模型默认 8 步，蒸馏 checkpoint 默认 4 步，可用 `--device cuda` 将 PyTorch 模型放到 GPU。

- [数据准备](docs/data.md)说明音频清单、RedAE latent 分片、索引和归一化文件。
- [训练和蒸馏](docs/training.md)给出基础训练、恢复、两段 warm-start、DMD 和续训命令。
- [ONNX 导出](README.md#export)和[模型包布局](docs/model-bundle.md)说明如何发布推理权重。

## 效率复现与发布验证

- [CPU RTF 和 TTFA 测速](docs/benchmark.md)及[请求清单示例](examples/benchmark_manifest.jsonl)。
- [ONNX 导出后的数值校验](docs/onnx-validation.md)。
- [模型架构](assets/architecture.mmd)（Mermaid 源文件）。
- [第三方声明](THIRD_PARTY_NOTICES.md)，含 RedAE 来源和许可证。

运行 `python -m unittest discover -s tests` 执行轻量测试。

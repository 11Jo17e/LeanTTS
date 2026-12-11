# LeanTTS

**用一段参考录音合成中英文语音，支持在 CPU 上边生成边输出。**

[English](README.md) · [快速开始](#快速开始) · [网页体验](#网页体验) · [文档](#文档)

给 LeanTTS 一段录音、录音里说的内容，再输入你想合成的文本，就可以用相近的声音朗读。输出音频为 24 kHz 单声道。

| 模型 | 适用场景 |
| --- | --- |
| **LeanTTS 8 步版** | 标准模型，适合初次使用。 |
| **LeanTTS 4 步版** | 蒸馏得到的版本，适合希望更快生成语音的应用。 |

## 快速开始

需要 Python 3.10 或更新版本。模型文件单独提供，请将完整的 [ONNX 模型包](docs/model-bundle.md) 放到 `./models/leantts`。两个版本使用相同的命令。

```bash
python -m pip install .
python infer_onnx.py --model ./models/leantts --reference-audio ./reference.wav --reference-text "这就是我在录音里说的话。" --text "我们明天上午见面，好吗？" --output ./generated.wav
```

把示例里的参考转写换成 `reference.wav` 里的实际内容。生成的语音保存在 `generated.wav`。

## 网页体验

```bash
python -m pip install ".[demo]"
python app.py --model ./models/leantts
```

打开终端显示的本地地址，上传或录制一段语音，填写录音里的内容，再输入想听的文本。

## 工作原理

LeanTTS 用参考录音确定声音特征，然后分段生成语音。当前一段可以开始播放时，模型会继续生成下一段。

![论文中的 LeanTTS 架构、流式生成流程和注意力示意图](assets/architecture.png)

## 文档

- [推理和流式接口](docs/inference.md)
- [数据准备](docs/data.md)与[训练和蒸馏](docs/training.md)
- [ONNX 模型包](docs/model-bundle.md)与[导出校验](docs/onnx-validation.md)
- [CPU 测速](docs/benchmark.md)，测量生成速度和首段音频等待时间

[源码许可](LICENSE) · [模型权重许可](MODEL_LICENSE.md) · [第三方许可声明](THIRD_PARTY_NOTICES.md)

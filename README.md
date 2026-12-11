# LeanTTS

**Generate Chinese and English speech in a reference voice, with streaming on CPU.**

[简体中文](README_zh.md) · [Quickstart](#quickstart) · [Browser demo](#browser-demo) · [Documentation](#documentation)

Give LeanTTS a short voice recording, its transcript, and the text you want spoken. LeanTTS generates 24 kHz mono audio and can send each segment as soon as it is ready.

| Model | When to use it |
| --- | --- |
| **LeanTTS 8-Step** | The standard model and a good starting point. |
| **LeanTTS 4-Step** | A distilled model for applications that need faster generation. |

## Quickstart

Use Python 3.10 or newer. Place a complete [ONNX model bundle](docs/model-bundle.md) in `./models/leantts`. Model files are provided separately from this repository. Both models use the same commands.

```bash
python -m pip install .
python infer_onnx.py --model ./models/leantts --reference-audio ./reference.wav --reference-text "This is what I said in the clip." --text "Shall we meet tomorrow morning?" --output ./generated.wav
```

Replace the sample reference transcript with what is actually spoken in `reference.wav`. The generated speech is saved as `generated.wav`.

## Browser demo

```bash
python -m pip install ".[demo]"
python app.py --model ./models/leantts
```

Open the local address printed in the terminal. Upload or record a voice sample, enter its transcript, then type the text you want to hear.

## How it works

LeanTTS uses the reference recording to guide the voice and generates speech a segment at a time. Each segment is ready for playback while the next one is being generated.

![LeanTTS architecture, streaming generation, and attention mask from the paper](assets/architecture.png)

## Documentation

- [Inference and streaming API](docs/inference.md)
- [Data preparation](docs/data.md) and [training and distillation](docs/training.md)
- [ONNX model bundles](docs/model-bundle.md) and [export validation](docs/onnx-validation.md)
- [CPU benchmark](docs/benchmark.md) for generation speed and time to first audio

[Source license](LICENSE) · [Model weight license](MODEL_LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

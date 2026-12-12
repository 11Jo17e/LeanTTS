# LeanTTS

LeanTTS is a lightweight text-to-speech model for Mandarin Chinese and English. Give it a short voice recording and its transcript to read new text in a similar voice. It streams audio on a CPU, so playback can begin while the rest of the speech is still being generated.

[简体中文](README_zh.md) · [Quickstart](#quickstart) · [Browser demo](#browser-demo) · [Documentation](#documentation)

## Models

| Model | When to use it |
| --- | --- |
| **LeanTTS 8-Step** | The standard model and a good starting point. |
| **LeanTTS 4-Step** | A distilled model for applications that need faster generation. |

## Quickstart

Use Python 3.10 or newer and a complete [ONNX model bundle](docs/model-bundle.md). Model files are separate from this source repository. Place either bundle in `./models/leantts` to run the example.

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

Open the local address printed in the terminal. Upload or record a voice sample, enter its transcript, then type the text you want to hear. Audio plays as it is generated, and the page shows the wait for the first sound.

To auto-fill the reference transcript, install `".[demo,asr]"` and launch with `--whisper-model ./models/whisper-base`. The directory should contain a local Transformers Whisper model. The transcript stays editable, and you can switch to manual input.

The demo encodes the reference when you select it and reuses that encoding for subsequent requests. For Chinese synthesis, it normalizes punctuation and reads questions and exclamations with a sentence-ending full stop. Decimal points are preserved.

## How it works

LeanTTS uses the reference recording to guide the voice and generates 24 kHz mono audio one segment at a time.

![LeanTTS architecture, streaming generation, and attention mask from the paper](assets/architecture.png)

## Documentation

- [Inference and streaming API](docs/inference.md)
- [Data preparation](docs/data.md) and [training and distillation](docs/training.md)
- [ONNX model bundles](docs/model-bundle.md) and [export validation](docs/onnx-validation.md)
- [CPU benchmark](docs/benchmark.md) for generation speed and time to first audio

[Source license](LICENSE) · [Model weight license](MODEL_LICENSE.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

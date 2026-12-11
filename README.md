# LeanTTS

[中文](README_zh.md)

LeanTTS source uses [Apache 2.0](LICENSE). See [model weight licensing](MODEL_LICENSE.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

Zero-shot text-to-speech in Chinese and English using the Hanzi LeanTTS model. The inference package runs on CPU with ONNX Runtime and can stream 24 kHz mono PCM. It takes a voice reference, its transcript, and the text to synthesize.

| Interface | What it does |
| --- | --- |
| [Command line](#quickstart) | Synthesize a WAV or pipe raw PCM |
| [Local browser demo](#local-browser-demo) | Upload a reference, enter text, then play or download the result |
| [Python API](#streaming-and-the-python-api) | Consume PCM blocks as they are generated |
| [PyTorch](#pytorch-inference) | Run the text encoder and generator from a checkpoint |
| [Training](docs/training.md) | Prepare data, train the base model and distill a four-step student |

## Repository layout

- `infer_onnx.py`, `infer_torch.py`, `app.py` run the supported inference interfaces.
- `prepare_data.py`, `train.py`, `distill.py` run the data, training and distillation recipes.
- `lean_tts_onnx/` contains the reusable runtime, PyTorch model and training implementations.
- `onnx/` contains the graph exporters called by `export_onnx.sh`. See `configs/` and `examples/` for configuration and manifest examples.

The installed commands (`lean-tts`, `lean-tts-demo`, `lean-tts-torch`, `lean-tts-encode-data`, `lean-tts-prepare-data` and `lean-tts-dmd`) are also available.

## Quickstart

Use Python 3.10 or newer. The runtime performs CPU inference with NumPy and ONNX Runtime.

```bash
python -m pip install .
```

### Model bundles

Use a local directory for each model. Each bundle includes a manifest, SHA-256 checksums, the training vocabulary, and eight ONNX graphs. Keep the files from one bundle together. Each complete FP32 bundle occupies about 2.7 GiB.

| Bundle | Checkpoint | Streaming inference |
| --- | --- | --- |
| `hanzi-base8` | Hanzi 800k EMA | 8 steps, text CFG 5, speech CFG 2 |
| `hanzi-dmd4` | Hanzi DMD 2000 | 4 steps, guidance distilled into the student |

```bash
python infer_onnx.py verify --model ./models/hanzi-base8
python infer_onnx.py --model ./models/hanzi-base8 \
  --reference-audio ./reference.wav \
  --reference-text "This is the transcript of the reference recording." \
  --text "Please leave the package by the front door." \
  --seconds 3 --output ./generated.wav
```

Use a clean recording and its exact transcript. Pass the bare target text. Chinese uses direct Hanzi tokens and the checkpoint vocabulary. The frontend maps Chinese clause commas to ASCII commas and retains full-width commas between digits, matching training. The combined reference and target sequence is capped at 640 tokens. The reference and generated audio together can occupy up to 768 latent frames (30.72 seconds). Omitting `--seconds` enables a duration estimate from the reference transcript.

## Local browser demo

Install the demo extra and launch it with a local model bundle.

```bash
python -m pip install '.[demo]'
python app.py --model ./models/hanzi-dmd4 --threads 4
```

Open `http://127.0.0.1:7860`, upload or record a reference, enter its transcript and type the target text. The page plays the completed WAV. Use the PCM interface below to handle blocks as they arrive.

## Streaming and the Python API

`--output -` emits headerless signed 16-bit little-endian PCM to stdout as each block is decoded. The first full block covers 8 frames (320 ms) and later full blocks cover 32 frames (1.28 s). The final block is cropped to the requested duration. The generator reuses attention K/V and convolution caches. RedAE encodes the reference once and decodes only each new latent block.

```python
from lean_tts_onnx.runtime import LeanTTS

model = LeanTTS("./models/hanzi-dmd4", threads=4)
for pcm in model.stream("reference.wav", "This is the reference transcript.",
                        "Can you call me tomorrow?", seconds=2.5):
    # Send the 24 kHz mono float32 samples to your playback or transport layer.
    print(pcm.shape)
```

The [runnable Python example](examples/stream_to_wav.py) logs when each block arrives and writes the blocks directly to a WAV.

Reuse the same `LeanTTS` instance for serial requests to keep ONNX sessions loaded. The CLI reports per-request TTFA and RTF to stderr. TTFA starts before reference loading and ends when the first decoded PCM block is available. Session construction is outside that interval. The seed controls the NumPy noise generator. For matched PyTorch/ONNX comparisons, pass the same initial float32 latent noise through `stream(..., noise=...)`. References already at 24 kHz also avoid resampling differences.

## PyTorch inference

`lean-tts-torch` loads the Hanzi text encoder and generator from a trusted PyTorch checkpoint and uses the matching ONNX RedAE codec for audio I/O.

```bash
python -m pip install '.[training]'
python infer_torch.py --checkpoint ./checkpoints/step_800000.pt \
  --codec-dir ./models/hanzi-base8 --reference-audio ./reference.wav \
  --reference-text "This is the reference transcript." \
  --text "Please leave the package by the front door." --output generated.wav
```

The PyTorch generator defaults to eight guided steps for a base checkpoint and four steps for a distillation checkpoint. Use `--device cuda` to place the PyTorch model on a GPU.

## Training

The [training guide](docs/training.md) covers the [audio and latent data formats](docs/data.md), the Hanzi base recipe and the three-stage DMD pipeline. Example configurations are provided for the [base model](configs/hanzi384.yaml) and [DMD](configs/dmd.yaml).

## Export

The exporter uses the PyTorch model implementation in this repository and matching RedAE encoder and decoder graphs. It verifies the checkpoint's vocabulary and compares the exported generator graphs against PyTorch.

```bash
python -m pip install '.[training,export]'
mkdir -p models
bash export_onnx.sh ./checkpoints/step_800000.pt \
  ./models/hanzi-base8 ./models/new-base8 base8
bash export_onnx.sh ./checkpoints/dmd_002000.pt \
  ./models/hanzi-dmd4 ./models/new-dmd4 dmd4
```

Model weights and the matching codec are separate from the Python package. See [model bundle layout](docs/model-bundle.md).

## Benchmarks and release checks

- [CPU RTF and TTFA benchmark](docs/benchmark.md) and [request manifest example](examples/benchmark_manifest.jsonl).
- [Numerical validation after ONNX export](docs/onnx-validation.md).
- [Third-party notices](THIRD_PARTY_NOTICES.md), including RedAE.

Run the lightweight checks with `python -m unittest discover -s tests`.

## Architecture

```mermaid
flowchart LR
    A[Reference audio] --> B[RedAE encoder]
    C[Reference transcript and target text] --> D[Hanzi tokenizer and text encoder]
    B --> E[Streaming flow generator]
    D --> E
    E -->|8 initial frames, then 32 frames per block| F[RedAE decoder]
    F --> G[24 kHz PCM stream]
```

[Mermaid source](assets/architecture.mmd)

# Lean TTS ONNX

[中文](README_zh.md)

Zero-shot text-to-speech in Chinese and English using the Hanzi Lean TTS model. The inference package runs on CPU with ONNX Runtime and can stream 24 kHz mono PCM. It takes a voice reference, its transcript, and the text to synthesize.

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
lean-tts verify --model ./models/hanzi-base8
lean-tts infer --model ./models/hanzi-base8 \
  --reference-audio ./reference.wav \
  --reference-text "This is the transcript of the reference recording." \
  --text "Please leave the package by the front door." \
  --seconds 3 --output ./generated.wav
```

Use a clean recording and its exact transcript. Pass the bare target text. Chinese uses direct Hanzi tokens and the checkpoint vocabulary. The frontend maps Chinese clause commas to ASCII commas and retains full-width commas between digits, matching training. The combined reference and target sequence is capped at 640 tokens. The reference and generated audio together can occupy up to 768 latent frames (30.72 seconds). Omitting `--seconds` enables a duration estimate from the reference transcript.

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

Reuse the same `LeanTTS` instance for serial requests to keep ONNX sessions loaded. The CLI reports per-request TTFA and RTF to stderr. TTFA starts before reference loading and ends when the first decoded PCM block is available. Session construction is outside that interval. The seed controls the NumPy noise generator. For matched PyTorch/ONNX comparisons, pass the same initial float32 latent noise through `stream(..., noise=...)`. References already at 24 kHz also avoid resampling differences.

## Export

The local inference package can be installed independently. Exporting from training checkpoints requires the Hanzi training source tree, its PyTorch environment, `onnx`, `onnxruntime`, and the matching RedAE encoder and decoder graphs. The codec graphs must use the original latent normalization statistics. The exporter checks the checkpoint's vocabulary hash, verifies exported graph outputs against PyTorch and packages the graphs with a checksum inventory.

```bash
bash tools/export_models.sh /path/to/training-source /path/to/step_800000.pt \
  /path/to/matching-redae-graphs ./models/hanzi-base8 base8
bash tools/export_models.sh /path/to/training-source /path/to/dmd_002000.pt \
  /path/to/matching-redae-graphs ./models/hanzi-dmd4 dmd4
```

Create the output parent directory first. Model weights are supplied separately from the Python package. See [the bundle layout](docs/model-bundle.md) for details.

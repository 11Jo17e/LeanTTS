# Model bundle layout

Each preset has its own directory. Copy the complete directory to the inference host and pass it to `lean-tts infer --model`. The shell command `lean-tts verify --model /path/to/bundle` verifies every required graph and the vocabulary.

| Preset directory | Source checkpoint | Sampling |
| --- | --- | --- |
| `hanzi-base8` | `step_800000.pt` EMA | Eight Euler steps with text CFG 5 and speech CFG 2 |
| `hanzi-dmd4` | `dmd_002000.pt` EMA | Four Euler steps with one conditioned branch |

| File | Role |
| --- | --- |
| `manifest.json` | Schema version, checkpoint, tokenizer hash, sampler and audio settings |
| `checksums.json` | SHA-256 inventory verified by `lean-tts verify` |
| `vocab.txt` | Exact token ordering from Hanzi training |
| `text_encoder.onnx` | Encodes the combined reference transcript and target text |
| `redae_encoder.onnx` | Encodes normalized reference latents |
| `redae_decoder.onnx` | Decodes each new latent block |
| `condition.onnx` | Projects the encoder features for the generator |
| `sampling_conditions.onnx` | Precomputes per-step time and duration conditioning |
| `cache_refresh.onnx` | Builds attention and convolution state from the reference prefix |
| `flow_precomputed.onnx` | Computes Euler velocity for the current latent block |
| `cache_append.onnx` | Appends denoised frames to K/V and advances the convolution state |

The eight-step graph uses three branches, in the order full conditioning, no text and no reference audio. The four-step graph uses one conditioned branch. CFG settings and step grids live in the bundle manifest. The codec graphs can be shared across releases with the same RedAE checkpoint and latent statistics.

The CPU runtime creates one session per graph and keeps intra-op spinning enabled for the repeatedly called flow graph. It carries the generator attention and convolution state between generated blocks. RedAE encodes the reference once and decodes each new latent block.

New ONNX exports include `LICENSE`, `MODEL_LICENSE.md`,
`THIRD_PARTY_NOTICES.md`, and `licenses/`. Keep these files with the model
bundle when redistributing it. See [model weight licensing](../MODEL_LICENSE.md)
for the scope of the LeanTTS weight license.

The inference wheel includes the CLI and the Python runtime. The source tree also includes the checkpoint exporter. Export was exercised with PyTorch 2.7, ONNX 1.16 and ONNX Runtime 1.23.2.

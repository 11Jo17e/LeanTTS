# Third-party notices

## RedAE (FireRedAudio)

LeanTTS uses RedAE for audio encoding and decoding. The LeanTTS model bundles
contain `redae_encoder.onnx` and `redae_decoder.onnx`, exported from the RedAE
weights without retraining or fine-tuning. The PyTorch inference entry point
uses those codec graphs as well. The graphs are separate from the source and
Python package.

| Upstream material | Source and license declaration |
| --- | --- |
| FireRedAudio source | [FireRedTeam/FireRedAudio](https://github.com/FireRedTeam/FireRedAudio), [Apache-2.0 license](https://github.com/FireRedTeam/FireRedAudio/blob/main/LICENSE) |
| FireRedAudio model release | [FireRedTeam/FireRedAudio on Hugging Face](https://huggingface.co/FireRedTeam/FireRedAudio), declared Apache-2.0 in the model card |

For a redistributed codec bundle, record the precise upstream artifact and
revision and include the [Apache 2.0 license text](https://www.apache.org/licenses/LICENSE-2.0)
and any applicable upstream NOTICE and copyright attributions. Mark the
graphs as ONNX exports. Review the upstream voice-cloning use statement
before describing commercial use of the resulting bundle.

FireRedAudio credits the Vocos inverse STFT implementation. The codec
implementation used for export includes an MIT notice for that portion
(Copyright (c) 2023 Charactr Inc.). Retain applicable upstream notices
with the corresponding artifacts.

LeanTTS's own source and trained weights require a separate license decision.

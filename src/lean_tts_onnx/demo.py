"""Local browser demo for the Lean TTS ONNX runtime."""
import argparse
from pathlib import Path

from .runtime import LeanTTS


def create_demo(model, gr):
    import numpy as np

    def synthesize(reference_audio, reference_text, target_text, seconds):
        if reference_audio is None:
            raise gr.Error("Upload or record a reference clip.")
        if not (reference_text or "").strip() or not (target_text or "").strip():
            raise gr.Error("Enter the reference transcript and target text.")
        try:
            chunks = model.stream(reference_audio, reference_text, target_text, seconds=seconds)
            pcm = np.concatenate(list(chunks))
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error
        if not np.isfinite(pcm).all():
            raise gr.Error("Inference returned invalid audio.")
        samples = np.round(np.clip(pcm, -1.0, 32767 / 32768) * 32768).astype(np.int16)
        return model.sample_rate, samples

    with gr.Blocks(title="Lean TTS ONNX", analytics_enabled=False) as demo:
        gr.Markdown("# Lean TTS ONNX")
        with gr.Row():
            with gr.Column():
                reference_audio = gr.Audio(sources=["upload", "microphone"], type="filepath",
                                           label="Reference audio")
                reference_text = gr.Textbox(label="Reference transcript", lines=3)
            with gr.Column():
                target_text = gr.Textbox(label="Text to synthesize", lines=5)
                seconds = gr.Number(label="Target duration in seconds", value=None, minimum=0.01,
                                    info="Leave blank to estimate from the reference.")
                generate = gr.Button("Generate speech", variant="primary")
        audio = gr.Audio(label="Generated speech", format="wav", interactive=False)
        generate.click(synthesize, [reference_audio, reference_text, target_text, seconds], audio,
                       api_name="synthesize", concurrency_limit=1)
    return demo


def main():
    parser = argparse.ArgumentParser(prog="lean-tts-demo")
    parser.add_argument("--model", required=True, type=Path, help="Path to a complete model bundle")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    try:
        import gradio as gr
    except ImportError as error:
        parser.exit(1, f"Install the demo extra with python -m pip install '.[demo]' ({error}).\n")
    model = LeanTTS(args.model, threads=args.threads)
    create_demo(model, gr).queue().launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()

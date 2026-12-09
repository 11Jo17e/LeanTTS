"""Write the public model bundle manifest and SHA-256 inventory."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lean_tts_onnx.bundle import FILES, FORMAT, PRESETS, sha256


def main():
    bundle = Path(sys.argv[1])
    preset, checkpoint = sys.argv[2:]
    manifest = dict(
        preset=preset, checkpoint=checkpoint,
        vocab_sha256=sha256(bundle / "vocab.txt"), **FORMAT, **PRESETS[preset],
    )
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    checksums = {name: sha256(bundle / name) for name in (*FILES, "manifest.json")}
    (bundle / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")


if __name__ == "__main__":
    main()

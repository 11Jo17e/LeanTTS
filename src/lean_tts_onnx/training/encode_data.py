"""Encode a JSONL audio/text manifest into portable RedAE latent shards."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data_format import load_stats
from .prepare_data import prepare
from ..bundle import sha256
from ..redae import DIM, HOP, RedAE, read_mono


def encode_dataset(args):
    stats = json.loads(args.latent_stats.read_text(encoding="utf-8"))
    _, mean, std = load_stats(args.latent_stats, stats["codec_id"])
    mean, std = mean.numpy(), std.numpy()
    encoder_hash = stats.get("onnx_encoder_sha256")
    if encoder_hash and sha256(args.codec_dir / "redae_encoder.onnx") != encoder_hash:
        raise ValueError("The RedAE encoder does not match the normalization statistics")
    codec = RedAE(args.codec_dir, threads=args.threads, decoder=False)
    input_manifest = args.manifest.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".encode-data-", dir=output.parent) as temp:
        staging = Path(temp) / "data"
        staging.mkdir()
        manifest = staging / "train.jsonl"
        shard = np.empty((args.shard_frames, DIM), dtype=np.float16)
        shard_id = offset = count = 0
        with input_manifest.open(encoding="utf-8") as source, manifest.open("w", encoding="utf-8") as target:
            for index, line in enumerate(source, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                transcript = row["text"].strip()
                if not transcript:
                    raise ValueError(f"Empty transcript on line {index}")
                path = input_manifest.parent / row["audio"]
                wave = read_mono(path)
                frames = (len(wave) + HOP - 1) // HOP
                if not 2 <= frames <= args.max_frames:
                    raise ValueError(f"{path}: expected 2 to {args.max_frames} latent frames, got {frames}")
                if offset + frames > args.shard_frames:
                    np.save(staging / f"latents_{shard_id:05d}.npy", shard[:offset])
                    shard_id += 1
                    offset = 0
                normalized = codec.encode(wave)[0]
                shard[offset:offset + frames] = (normalized * std + mean).astype(np.float16)
                if not np.isfinite(shard[offset:offset + frames]).all():
                    raise ValueError(f"{path}: raw latent outside float16 range")
                record = dict(latent_shard=f"latents_{shard_id:05d}.npy", latent_offset=offset,
                              latent_frames=frames, latent_audio_samples=len(wave), caption=transcript)
                if "utt" in row:
                    record["utt"] = row["utt"]
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
                offset += frames
                count += 1
                if count % 100 == 0:
                    print(f"Encoded {count} utterances", flush=True)
        if offset:
            np.save(staging / f"latents_{shard_id:05d}.npy", shard[:offset])
        prepare(manifest, args.latent_stats, args.bucket_width, args.max_frames)
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        staging.rename(output)
    print(output / "train.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "codec-dir", "latent-stats", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--shard-frames", type=int, default=65536)
    parser.add_argument("--max-frames", type=int, default=768)
    parser.add_argument("--bucket-width", type=int, default=25)
    args = parser.parse_args()
    if args.bucket_width < 1 or not 2 <= args.max_frames <= min(args.shard_frames, 65535):
        parser.error("Expected positive bucket width and 2 <= max-frames <= min(shard-frames, 65535)")
    encode_dataset(args)


if __name__ == "__main__":
    main()

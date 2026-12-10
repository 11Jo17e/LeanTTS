"""Build training indices for a manifest of existing raw RedAE latent shards."""
import argparse
import fcntl
import json
import struct
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data_format import DIM, HOP, SAMPLE_RATE, load_stats

INDEX_SUFFIXES = (".offsets.bin", ".shards.bin", ".frames.bin")
META_SUFFIX = ".meta.json"


def prepare(manifest, stats_path, bucket_width, max_frames):
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    codec_id = stats["codec_id"]
    load_stats(stats_path, codec_id)
    with manifest.open('rb') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        outputs = [manifest.with_name(manifest.name + suffix) for suffix in (*INDEX_SUFFIXES, META_SUFFIX)]
        if any(path.exists() for path in outputs):
            raise FileExistsError("Manifest already has training sidecars")
        current = None
        seen = set()
        row_count = 0
        with TemporaryDirectory(prefix=".latent-index-", dir=manifest.parent) as tmp:
            paths = [Path(tmp) / path.name for path in outputs]
            with ExitStack() as stack:
                offsets, shards, frames = [stack.enter_context(path.open("wb")) for path in paths[:3]]
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    shard = (manifest.parent / row["latent_shard"]).resolve(strict=True)
                    if shard != current:
                        if shard in seen or len(seen) >= 65536:
                            raise ValueError("Keep each latent shard contiguous and use at most 65,536 shards")
                        current, shard_id = shard, len(seen)
                        seen.add(shard)
                        array = np.load(shard, mmap_mode="r", allow_pickle=False)
                        if array.ndim != 2 or array.shape[1] != DIM or array.dtype != np.float16:
                            raise ValueError(f"Expected a [frames, {DIM}] float16 shard: {shard}")
                        shard_length = len(array)
                        del array
                    count = int(row["latent_frames"])
                    start = int(row["latent_offset"])
                    samples = int(row["latent_audio_samples"])
                    if not (2 <= count <= max_frames and start >= 0 and start + count <= shard_length):
                        raise ValueError(f"Invalid latent slice on row {row_count + 1}")
                    if samples <= 0 or (samples + HOP - 1) // HOP != count:
                        raise ValueError(f"Frame count disagrees with sample count on row {row_count + 1}")
                    if not isinstance(row["caption"], str) or not row["caption"].strip():
                        raise ValueError(f"Expected a nonempty transcript on row {row_count + 1}")
                    offsets.write(struct.pack("<Q", offset))
                    shards.write(struct.pack("<H", shard_id))
                    frames.write(struct.pack("<H", count))
                    row_count += 1
            if not row_count:
                raise ValueError("Manifest is empty")
            metadata = dict(codec_id=codec_id, latent_format="raw_fireredaudio_float16",
                            sample_rate=SAMPLE_RATE, hop_length=HOP, frame_bucket_width=bucket_width)
            paths[-1].write_text(json.dumps(metadata, indent=2) + "\n")
            for source, target in zip(paths, outputs):
                source.rename(target)
    print(f"Indexed {row_count} utterances across {len(seen)} shards")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--latent-stats", required=True, type=Path)
    parser.add_argument("--bucket-width", type=int, default=25)
    parser.add_argument("--max-frames", type=int, default=768)
    args = parser.parse_args()
    if args.bucket_width < 1 or not 2 <= args.max_frames <= 65535:
        parser.error("Expected a positive bucket width and max frames in [2, 65535]")
    prepare(args.manifest, args.latent_stats, args.bucket_width, args.max_frames)


if __name__ == "__main__":
    main()

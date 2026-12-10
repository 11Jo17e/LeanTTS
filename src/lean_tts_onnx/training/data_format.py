"""Training-side RedAE latent dimensions and normalization."""
import json
from pathlib import Path

import torch

SAMPLE_RATE, HOP, DIM = 24000, 960, 64


def load_stats(path, codec_id):
    stats = json.loads(Path(path).read_text(encoding="utf-8"))
    if stats["codec_id"] != codec_id:
        raise ValueError("Latents and statistics use different codec identities")
    mean, std = torch.tensor(stats["mean"], dtype=torch.float32), torch.tensor(stats["std"], dtype=torch.float32)
    if mean.shape != (DIM,) or std.shape != (DIM,):
        raise ValueError("Expected 64 per-channel means and standard deviations")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 1e-6).any():
        raise ValueError("Invalid or degenerate latent statistics")
    return stats, mean, std

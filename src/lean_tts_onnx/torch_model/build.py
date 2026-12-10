"""Shared VoxAudio flow model and batch construction for RedAE latents."""
from pathlib import Path

import torch
import yaml

from .dfot_audio import DFoTAudio, get_id2chunk_random


def load_config(path):
    with Path(path).open() as stream:
        return yaml.safe_load(stream)


def create_model(config):
    m = config['model']
    return DFoTAudio(latent_dim=m['latent_dim'], text_dim=m['text_encoder_dim_for_gen'],
                     hidden_dim=m['hidden_dim'], depth=m['depth'], fused_depth=m['fused_depth'],
                     num_heads=m['num_heads'], mlp_ratio=m['mlp_ratio'],
                     latent_seq_len=m['latent_seq_len'], text_seq_len=m['text_seq_len'],
                     chunk_size=m['chunk_size'], v2=m['v2'], use_duration_cond=m['use_duration_cond'])


def flow_batch(batch, config, device):
    z1 = batch['latent'].to(device, non_blocking=True)
    lengths = batch['lengths'].to(device, non_blocking=True)
    ids = get_id2chunk_random(z1.shape[0], z1.shape[1],
                              config['training']['random_chunk_boundary_prob'],
                              lengths.tolist(), device)
    t_chunks = torch.rand(z1.shape[0], int(ids.max()) + 1, device=device)
    t = t_chunks.gather(1, ids)
    z0 = torch.randn_like(z1)
    zt = (1 - t[..., None]) * z0 + t[..., None] * z1
    valid = torch.arange(z1.shape[1], device=device)[None, :] < lengths[:, None]
    return zt, t, z1 - z0, ids, valid

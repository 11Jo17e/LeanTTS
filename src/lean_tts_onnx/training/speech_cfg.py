"""Audio-condition dropout on A50's clean reference prefix."""

import torch


TASK_VERSION = 'a50_reference_dropout_v1'


def make_speech_generator(device, seed, rank):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 2000003 + rank)
    return generator


def drop_reference_prefix(zt, t, a_mask, generator, probability=0.3):
    """Zero only selected A-sample reference frames; keep target/history unchanged.

    `a_mask` starts exactly at each A sample's reference/target boundary.
    The zero vector is in normalized RedAE latent space. `t=1` and chunk IDs
    remain unchanged so the null branch differs only in reference content.
    """
    if not 0 <= probability <= 1:
        raise ValueError('probability must be in [0, 1]')
    selected = torch.nonzero(a_mask.any(dim=1), as_tuple=False).flatten()
    if not len(selected):
        return {'eligible': 0, 'dropped': 0, 'dropped_frames': 0}
    draws = torch.rand(len(selected), device=zt.device, generator=generator)
    dropped = selected[draws < probability]
    frames = 0
    for b in dropped.tolist():
        prefix = int(torch.nonzero(a_mask[b], as_tuple=False)[0, 0])
        if prefix < 1 or not torch.all(t[b, :prefix] == 1):
            raise ValueError('A sample has invalid clean reference prefix')
        zt[b, :prefix] = 0
        frames += prefix
    return {'eligible': int(len(selected)), 'dropped': int(len(dropped)),
            'dropped_frames': frames}

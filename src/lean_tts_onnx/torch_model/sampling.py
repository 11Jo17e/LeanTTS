"""Cached PyTorch sampling for the reference-conditioned Hanzi checkpoints."""
import torch

from .cached_flow import CachedChunkFlow


def chunk_ids_first(prefix_frames, end, chunk_size, first_chunk, device):
    positions = torch.arange(end, device=device)
    prefix_chunks = (prefix_frames + chunk_size - 1) // chunk_size
    reference_ids = positions // chunk_size + 1
    generated = positions - prefix_frames
    extra = torch.where(generated < first_chunk, 0, (generated - first_chunk) // chunk_size + 1)
    return torch.where(positions < prefix_frames, reference_ids, prefix_chunks + 1 + extra)[None]


@torch.inference_mode()
def stream_latents(model, reference, text, text_lengths, frames, *, steps, guided, seed=1234):
    """Yield only the newly generated latent frames for each chunk."""
    if reference.shape[0] != 1 or reference.shape[1] == 0 or frames < 1:
        raise ValueError("Expected one reference and a positive number of target frames")
    device = reference.device
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(1, frames, model.latent_dim, device=device, generator=generator)
    z = torch.cat((reference, noise), dim=1)
    prefix = reference.shape[1]
    branches = 3 if guided else 1
    if guided:
        text = torch.cat((text, torch.zeros_like(text), text))
        text_lengths = torch.cat((text_lengths, torch.ones_like(text_lengths), text_lengths))
    duration = torch.full((branches,), z.shape[1] / 25, device=device)
    cache = CachedChunkFlow(model, text, text_lengths, duration)
    start = prefix
    while start < z.shape[1]:
        size = 8 if start == prefix else model.chunk_size
        end = min(start + size, z.shape[1])
        current = z[:, start:end].clone()
        ids = chunk_ids_first(prefix, end, model.chunk_size, 8, device).expand(branches, -1)
        history = z[:, :start].expand(branches, -1, -1).clone()
        if guided:
            history[2, :prefix] = 0
        cache.refresh(history, ids)
        for step in range(steps):
            t = torch.full((branches, end - start), step / steps, device=device)
            velocity = cache.flow(current.expand(branches, -1, -1), t, ids)
            if guided:
                both, no_text, no_reference = velocity.chunk(3)
                velocity = no_text + 5 * (both - no_text) + 2 * (both - no_reference)
            current = current + velocity / steps
        z[:, start:end] = current
        start = end
        yield current

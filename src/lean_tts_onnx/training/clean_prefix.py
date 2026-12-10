"""Mixed original AR-FM and clean-reference-prefix batch construction."""

import torch

from ..torch_model.build import flow_batch


TASK_VERSION = 'clean_prefix_random_chunks_long_ref_v3'


def make_task_generator(device, seed, rank):
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 1000003 + rank)
    return generator


def mixed_flow_batch(batch, config, device, generator, a_fraction=0.5,
                     eligible_indices=None, long_reference_probability=1 / 3):
    """Return flow inputs, disjoint task masks and simple task statistics.

    Original random draws happen first for the entire batch. All A-only draws
    use a separate generator so original samples keep the C training RNG path.
    """
    if not 0 <= a_fraction <= 1:
        raise ValueError('a_fraction must be in [0, 1]')
    zt, t, target, ids, valid = flow_batch(batch, config, device)
    count = len(batch['lengths'])
    lengths = batch['lengths'].tolist()
    candidates = range(count) if eligible_indices is None else eligible_indices
    eligible = [i for i in candidates if 0 <= i < count and
                75 <= int(lengths[i]) <= config['model']['latent_seq_len']]
    population = count if eligible_indices is None else len(eligible_indices)
    a_count = min(round(population * a_fraction), len(eligible))
    a_mask = torch.zeros_like(valid)
    original_mask = valid.clone()
    if a_count == 0:
        return zt, t, target, ids, original_mask, a_mask, {
            'a_samples': 0, 'original_samples': population, 'a_prefix_frames': 0,
            'a_target_frames': 0, 'a_fallback_samples': 0, 'a_long_reference_samples': 0}

    eligible_tensor = torch.tensor(eligible, device=device, dtype=torch.long)
    selected = eligible_tensor[torch.randperm(len(eligible), device=device,
                                              generator=generator)[:a_count]]
    z1 = batch['latent'].to(device, non_blocking=True)
    prefixes = []
    fallback = 0
    for b in selected.tolist():
        length = int(lengths[b])
        if length >= 107:
            lo, hi = 75, min(125, length - 32)
            if length >= 126 + 32:
                use_long_reference = torch.rand((), device=device, generator=generator)
                if use_long_reference < long_reference_probability:
                    lo, hi = 126, min(175, length - 32)
            prefix = int(torch.randint(lo, hi + 1, (1,), device=device,
                                       generator=generator).item())
        else:
            prefix = length - 32
            fallback += 1
        prefixes.append(prefix)
        # The existing random boundary process is preserved. Insert a single
        # boundary at the reference/target split when one is not already there.
        if ids[b, prefix] == ids[b, prefix - 1]:
            ids[b, prefix:] += 1
        chunk_ids = ids[b, prefix:length]
        n_chunks = int(chunk_ids[-1] - chunk_ids[0] + 1)
        chunk_times = torch.rand(n_chunks, device=device, generator=generator)
        local_t = chunk_times[(chunk_ids - chunk_ids[0]).long()]
        noise = torch.randn((length - prefix, z1.shape[-1]),
                            device=device, dtype=z1.dtype, generator=generator)
        t[b, :prefix] = 1
        t[b, prefix:length] = local_t
        zt[b, :prefix] = z1[b, :prefix]
        zt[b, prefix:length] = ((1 - local_t[:, None]) * noise
                                 + local_t[:, None] * z1[b, prefix:length])
        target[b, prefix:length] = z1[b, prefix:length] - noise
        original_mask[b, :length] = False
        a_mask[b, prefix:length] = True

    return zt, t, target, ids, original_mask, a_mask, {
        'a_samples': a_count, 'original_samples': population - a_count,
        'a_prefix_frames': sum(prefixes),
        'a_target_frames': sum(int(lengths[b]) - p for b, p in zip(selected.tolist(), prefixes)),
        'a_fallback_samples': fallback,
        'a_long_reference_samples': sum(prefix > 125 for prefix in prefixes)}


def mixed_loss(prediction, target, original_mask, a_mask):
    error = (prediction.float() - target.float()).square()
    dim = target.shape[-1]
    pieces = []
    values = {}
    for name, mask in (('original', original_mask), ('a', a_mask)):
        count = int(mask.sum())
        if count:
            loss = (error * mask[..., None]).sum() / (count * dim)
            pieces.append(loss)
            values[name] = float(loss.detach())
        else:
            values[name] = None
    if not pieces:
        raise ValueError('mixed batch has no valid loss elements')
    return sum(pieces) / len(pieces), values

from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from export import EXP, InferenceSession, build_cache, build_dense_chunk_mask, export, refresh


def append(model, current, ids, text_c, duration, joint_mask, latent_mask, *state):
    cache, attn, conv = build_cache(model, None, text_c, None, duration)
    cache.prefix_len = state[0].shape[2]
    cache.attn_context = {mod: state[2*i:2*i+2] for i, mod in enumerate(attn)}
    cache.conv_context = dict(zip(conv, state[2*len(attn):]))
    cache.mask_key = (cache.prefix_len, cache.prefix_len + current.shape[1])
    cache.joint_mask = joint_mask
    cache.latent_mask = latent_mask

    new_kv = {}
    new_conv = {}

    def record_conv(module, args):
        # Registered before flow adds the pre-hook that prepends old context.
        new_conv[module] = args[0]

    with ExitStack() as hooks:
        for mod in conv:
            hooks.callback(mod.register_forward_pre_hook(record_conv).remove)
        for mod in cache.attns:
            original = mod.pre_attention

            def capture(x, rot, *, mod=mod, original=original):
                qkv = original(x, rot)
                new_kv[mod] = qkv[1:3]
                return qkv

            hooks.enter_context(patch.object(mod, "pre_attention", capture))
        cache.flow(current, torch.ones_like(current[..., 0]), ids)

    return tuple(t for mod in cache.attns for t in new_kv[mod]) + tuple(
        torch.cat((cache.conv_context[mod], new_conv[mod]), dim=1)[:, -mod.total_padding:]
        for mod in conv
    )


def args_for(prefix, current, ids, text_ids, text_c, duration, state):
    start = prefix.shape[1]
    end = ids.shape[1]
    tokens = text_ids.shape[1]
    joint_ids = torch.cat((text_ids, ids + 1), dim=1)
    joint_mask = build_dense_chunk_mask(joint_ids, end-start, tokens+end,
                                        current.device, current.dtype, q_start=tokens+start)
    latent_mask = build_dense_chunk_mask(ids, end-start, end, current.device,
                                         current.dtype, q_start=start)
    return (current, ids, text_c, duration, joint_mask, latent_mask, *state)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(193)
    branches = int(sys.argv[3])
    session = InferenceSession(Path(sys.argv[1]).resolve(), EXP / "config.yaml",
                               device="cpu", with_reference=False)
    model = session.model
    text = torch.randn(branches, 32, session.config["model"]["text_encoder_dim_for_gen"])
    lengths = torch.tensor([25, 1, 25] if branches == 3 else [25])
    if branches == 3:
        text[1].zero_()
    projected = model.preprocess_conditions(text, lengths)
    text_f, text_c = projected.text_f, projected.text_f_c
    text_ids = (torch.arange(text_f.shape[1])[None, :] < lengths[:, None]).long()
    duration = torch.full((branches,), 4.)
    cache, attn, conv = build_cache(model, text_f, text_c, lengths, duration)
    latent_count = 2 * len(cache.attns)
    attn_names = [f"kv_{i}_{k}" for i in range(len(attn)) for k in ("key", "value")]
    conv_names = [f"conv_{i}" for i in range(len(conv))]
    names = attn_names + conv_names
    updates = ["new_" + name for name in attn_names[:latent_count] + conv_names]
    axes = {
        "current": {1: "chunk"}, "ids": {1: "total"},
        "joint_mask": {2: "chunk", 3: "joint_total"},
        "latent_mask": {2: "chunk", 3: "total"},
        **{name: {2: "history" if i < latent_count else "tokens_n"}
           for i, name in enumerate(attn_names)},
        **{name: {1: name + "_history"} for name in conv_names},
        **{name: {2: "chunk"} for name in updates[:latent_count]},
        **{name: {1: name + "_history"} for name in updates[latent_count:]},
    }
    from sample_firstchunk import chunk_ids_first
    for reference_width, widths in ((31, (8, 32, 7)), (3, (8, 2))):
        prefix = torch.randn(branches, reference_width, model.latent_dim)
        if branches == 3:
            prefix[2].zero_()
        ids = chunk_ids_first(reference_width, reference_width + widths[0], 32, 8,
                              prefix.device).expand(branches, -1)
        state = refresh(model, prefix, ids, text_f, text_c, lengths, duration)
        initial_text = state[latent_count:len(attn_names)]
        for width in widths:
            current = torch.randn(1, width, model.latent_dim).repeat(branches, 1, 1)
            start = prefix.shape[1]
            ids = chunk_ids_first(reference_width, start + width, 32, 8,
                                  prefix.device).expand(branches, -1)
            args = args_for(prefix, current, ids, text_ids, text_c, duration, state)
            if reference_width == 31 and start == 31:
                run = export("cache_append", model, append, args,
                             ["current", "ids", "text_c", "duration", "joint_mask", "latent_mask"]
                             + names, updates, axes)
            updated = tuple(torch.from_numpy(value) for value in run(*args))
            state = tuple(torch.cat((old, new), dim=2)
                          for old, new in zip(state[:latent_count], updated[:latent_count]))
            # Text caches are independent of the latent stream.
            prefix = torch.cat((prefix, current), dim=1)
            expected = refresh(model, prefix, ids, text_f, text_c, lengths, duration)
            state += initial_text + updated[latent_count:]
            max_diff = max((a-b).abs().max().item() for a, b in zip(state, expected))
            for name, a, b in zip(names, state, expected):
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-4, msg=lambda m: f"{name}: {m}")
            print(f"reference={reference_width} chunk={width} prefix={start} max_abs={max_diff:.3g}",
                  flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()

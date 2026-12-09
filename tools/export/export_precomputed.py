from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from export import EXP, InferenceSession, build_cache, export, flow, refresh
from export_append import args_for


def embeddings(model, text_c, duration, step_times):
    global_c = model.global_cond_mlp(text_c)
    duration_c = model._duration_c(duration, text_c.shape[0], text_c.device, text_c.dtype)
    time_c = model.t_embed(step_times)
    return global_c, time_c, duration_c


def flow_precomputed(model, current, ids, global_c, step_c, duration_c,
                     joint_mask, latent_mask, *history):
    # Reuse the production cached flow. Supply the three conditions independently
    # so its addition order and broadcast semantics stay the same.
    with patch.object(model.global_cond_mlp, "forward", return_value=global_c), \
         patch.object(model.t_embed, "forward", return_value=step_c), \
         patch.object(model, "_duration_c", return_value=duration_c):
        return flow(model, current, None, ids, None, None, joint_mask, latent_mask, *history)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(193)
    branches, steps = (int(x) for x in sys.argv[3:5])
    session = InferenceSession(Path(sys.argv[1]).resolve(), EXP / "config.yaml",
                               device="cpu", with_reference=False)
    model = session.model
    if not model.use_duration_cond:
        raise ValueError("Expected a duration-conditioned checkpoint")
    text = torch.randn(branches, 32, session.config["model"]["text_encoder_dim_for_gen"])
    lengths = torch.tensor([25, 1, 25] if branches == 3 else [25])
    if branches == 3:
        text[1].zero_()
    projected = model.preprocess_conditions(text, lengths)
    text_f, text_c = projected.text_f, projected.text_f_c
    text_ids = (torch.arange(text_f.shape[1])[None, :] < lengths[:, None]).long()
    duration = torch.full((branches,), 4.)
    step_times = torch.arange(steps, dtype=torch.float32)[None, :].repeat(branches, 1) / steps
    cache, attn, conv = build_cache(model, text_f, text_c, lengths, duration)
    attn_names = [f"kv_{i}_{k}" for i in range(len(attn)) for k in ("key", "value")]
    conv_names = [f"conv_{i}" for i in range(len(conv))]
    names = attn_names + conv_names
    axes = {
        "current": {1: "chunk"}, "ids": {1: "total"},
        "joint_mask": {2: "chunk", 3: "joint_total"},
        "latent_mask": {2: "chunk", 3: "total"}, "flow": {1: "chunk"},
        **{name: {2: "history" if i < 2 * len(cache.attns) else "tokens_n"}
           for i, name in enumerate(attn_names)},
        **{name: {1: name + "_history"} for name in conv_names},
    }
    run_embeddings = export("sampling_conditions", model, embeddings,
                            (text_c, duration, step_times),
                            ["text_c", "duration", "step_times"],
                            ["global_c", "time_c", "duration_c"], {})
    global_c, time_c, duration_c = (
        torch.from_numpy(x) for x in run_embeddings(text_c, duration, step_times)
    )
    from sample_firstchunk import chunk_ids_first
    for ref, extra, width in ((31, 0, 8), (31, 8, 32), (3, 0, 5)):
        prefix = torch.randn(branches, ref + extra, model.latent_dim)
        if branches == 3:
            prefix[2, :ref].zero_()
        current = torch.randn(branches, width, model.latent_dim)
        ids = chunk_ids_first(ref, ref + extra + width, 32, 8, prefix.device).expand(branches, -1)
        state = refresh(model, prefix, ids, text_f, text_c, lengths, duration)
        _, _, _, _, joint, latent, *_ = args_for(
            prefix, current, ids, text_ids, text_c, duration, state)
        if extra == 0 and width == 8:
            run_flow = export("flow_precomputed", model, flow_precomputed,
                              (current, ids, global_c, time_c[:, :1], duration_c,
                               joint, latent, *state),
                              ["current", "ids", "global_c", "step_c", "duration_c",
                               "joint_mask", "latent_mask"] + names, ["flow"], axes)
        for i in (0, steps // 2, steps - 1):
            actual, = run_flow(current, ids, global_c, time_c[:, i:i+1], duration_c,
                               joint, latent, *state)
            expected = flow(model, current, step_times[:, i:i+1].expand(-1, width), ids,
                            text_c, duration, joint, latent, *state).numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
            print(f"reference={ref} width={width} step={i} max_abs={abs(actual-expected).max():.2g}",
                  flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()

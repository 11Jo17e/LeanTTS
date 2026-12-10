"""Attention and convolution caches for chunkwise PyTorch sampling."""
from contextlib import contextmanager

import torch

from .low_level import CausalChannelLastConv1d
from .rotary_embeddings import compute_rope_rotations
from .transformer_layers import (
    HAS_FLEX_ATTENTION, attention, build_dense_chunk_mask,
    create_mask_with_padding_exclusion,
)


class CachedChunkFlow:
    def __init__(self, model, text, text_len, duration, attention_mode='dense'):
        if attention_mode not in ('dense', 'flex'):
            raise ValueError('attention_mode must be dense or flex')
        self.model = model
        self.attention_mode = attention_mode
        self.conditions = model.preprocess_conditions(text, text_len)
        self.text_len = text_len
        self.duration = duration
        self.prefix_len = 0
        self.conv_context = {}
        self.attn_context = {}
        self.mask_key = None
        self.joint_mask = None
        self.latent_mask = None
        self.convs = [m for m in model.modules() if isinstance(m, CausalChannelLastConv1d)]
        self.attns = [b.latent_block.attn for b in model.joint_blocks]
        self.text_attns = [b.text_block.attn for b in model.joint_blocks]
        self.attns += [b.attn for b in model.fused_blocks]

    @contextmanager
    def _capture(self):
        handles = []
        originals = {}
        captured = {}

        def conv_hook(module, inputs):
            width = module.total_padding
            if width:
                self.conv_context[module] = inputs[0][:, -width:].detach().clone()

        try:
            for conv in self.convs:
                handles.append(conv.register_forward_pre_hook(conv_hook))
            for attn in self.attns + self.text_attns:
                original = attn.pre_attention
                originals[attn] = original

                def wrapped(x, rot, *, _attn=attn, _original=original):
                    result = _original(x, rot)
                    captured[_attn] = (result[1].detach().clone(), result[2].detach().clone())
                    return result

                attn.pre_attention = wrapped
            yield captured
        finally:
            for handle in handles:
                handle.remove()
            for attn, original in originals.items():
                attn.pre_attention = original

    @contextmanager
    def _use_conv_context(self):
        handles = []
        lengths = {}

        def pre_hook(module, inputs):
            x = inputs[0]
            lengths[module] = x.shape[1]
            history = self.conv_context.get(module)
            if history is not None:
                return (torch.cat((history, x), dim=1),)

        def post_hook(module, inputs, output):
            return output[:, -lengths[module]:]

        try:
            for conv in self.convs:
                handles.append(conv.register_forward_pre_hook(pre_hook))
                handles.append(conv.register_forward_hook(post_hook))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def refresh(self, prefix, ids, t=1.0):
        """Commit completed frames; t=1 matches the full-prefix sampler."""
        self.prefix_len = prefix.shape[1]
        times = torch.full(prefix.shape[:2], t, device=prefix.device, dtype=prefix.dtype)
        with self._capture() as captured:
            self.model.predict_flow(prefix, times, self.conditions, self.text_len,
                                    ids[:, :self.prefix_len], duration=self.duration)
        self.attn_context = captured

    def _rotations(self, start, end, device):
        if end <= self.model.latent_rot.shape[1]:
            return self.model.latent_rot[:, start:end].to(device=device)
        return compute_rope_rotations(end, self.model.hidden_dim // self.model.num_heads,
                                      10000, dtype=torch.float32, device=device)[:, start:end]

    def flow(self, current, t, ids):
        model = self.model
        start = self.prefix_len
        end = start + current.shape[1]
        if end > ids.shape[1]:
            raise ValueError('ids must cover the current chunk')
        if not self.attn_context:
            # Text K/V are independent of latent frames, so one warmup provides
            # them for the first chunk. No latent history is used at start=0.
            self.refresh(current, ids, t=0.0)
            self.prefix_len = 0
            self.conv_context.clear()
        text_f = self.conditions.text_f
        global_c = model.global_cond_mlp(self.conditions.text_f_c).unsqueeze(1)
        extended_c = model.t_embed(t) + global_c
        dur_c = model._duration_c(self.duration, current.shape[0], current.device, current.dtype)
        if dur_c is not None:
            extended_c = extended_c + dur_c
        rot = self._rotations(start, end, current.device)
        if self.mask_key != (start, end):
            joint_ids = torch.cat((
                torch.where(torch.arange(text_f.shape[1], device=current.device)[None, :]
                            < self.text_len[:, None], 1, 0), ids[:, :end] + 1), dim=1)
            if self.attention_mode == 'flex' and HAS_FLEX_ATTENTION and current.is_cuda:
                self.joint_mask = create_mask_with_padding_exclusion(
                    current.shape[0], model.num_heads, current.shape[1],
                    text_f.shape[1] + end, joint_ids, current.device,
                    q_start=text_f.shape[1] + start)
            else:
                self.joint_mask = build_dense_chunk_mask(
                    joint_ids, current.shape[1], text_f.shape[1] + end,
                    current.device, current.dtype, q_start=text_f.shape[1] + start)
            self.latent_mask = build_dense_chunk_mask(
                ids, current.shape[1], end, current.device, current.dtype,
                q_start=start)
            self.mask_key = (start, end)
        with self._use_conv_context():
            latent = model.audio_input_proj(current)
            for block in model.joint_blocks:
                qkv, mod = block.latent_block.pre_attention(latent, extended_c, rot)
                tk, tv = self.attn_context[block.text_block.attn]
                pk, pv = self.attn_context[block.latent_block.attn]
                k = torch.cat((tk, pk[:, :, :start], qkv[1]), dim=2)
                v = torch.cat((tv, pv[:, :, :start], qkv[2]), dim=2)
                latent = block.latent_block.post_attention(
                    latent, attention(qkv[0], k, v, self.joint_mask), mod)
            for block in model.fused_blocks:
                qkv, mod = block.pre_attention(latent, extended_c, rot)
                pk, pv = self.attn_context[block.attn]
                k = torch.cat((pk[:, :, :start], qkv[1]), dim=2)
                v = torch.cat((pv[:, :, :start], qkv[2]), dim=2)
                latent = block.post_attention(latent,
                                              attention(qkv[0], k, v, self.latent_mask), mod)
            return model.final_layer(latent, global_c)

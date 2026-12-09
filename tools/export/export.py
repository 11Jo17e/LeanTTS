from pathlib import Path
import os
import sys

import numpy as np
import onnxruntime as ort
import torch

HERE = Path(sys.argv[2]).resolve()
ROOT = Path(os.environ["LEAN_TTS_SOURCE_ROOT"]).resolve()
EXP = ROOT / "redae_repro/SIM-EXP/tiny_hanzi_w384_f5text_rawtext"
sys.path[:0] = [str(EXP), str(ROOT)]
from inference_session import InferenceSession
from redae_tta.kv_cache_test.cached_sampler import CachedChunkFlow
from VoxAudio.models.dfot_audio import PreprocessedConditions
from VoxAudio.models.transformer_layers import build_dense_chunk_mask
from unittest.mock import patch

class Graph(torch.nn.Module):
    def __init__(self, module, fn):
        super().__init__()
        self.module = module
        self.fn = fn

    def forward(self, *args):
        return self.fn(self.module, *args)

def text_forward(model, tokens, lengths, blank):
    mask = (torch.arange(tokens.shape[1])[None, :] < lengths[:, None]).unsqueeze(-1)
    x = (model.embedding(tokens) + model.freqs_cis[:tokens.shape[1]][None]) * mask
    for block in model.blocks:
        x = block(x, mask) * mask
    return x.masked_fill(blank[:, None, None], 0)

def project(model, text, lengths):
    c = model.preprocess_conditions(text, lengths)
    return c.text_f, c.text_f_c

def build_cache(model, text_f, text_c, lengths, duration):
    conditions = PreprocessedConditions(text_f=text_f, text_f_c=text_c, text_lens=lengths)
    with patch.object(model, "preprocess_conditions", return_value=conditions):
        cache = CachedChunkFlow(model, text_f, lengths, duration)
    return cache, cache.attns + cache.text_attns, [c for c in cache.convs if c.total_padding]

def refresh(model, prefix, ids, text_f, text_c, lengths, duration):
    cache, attn, conv = build_cache(model, text_f, text_c, lengths, duration)
    cache.refresh(prefix, ids)
    return tuple(t for mod in attn for t in cache.attn_context[mod]) + tuple(cache.conv_context[m] for m in conv)

def flow(model, current, times, ids, text_c, duration, joint_mask, latent_mask, *history):
    # No graph work depends on projected token features when masks and K/V are inputs.
    cache, attn, conv = build_cache(model, None, text_c, None, duration)
    cache.prefix_len = history[0].shape[2]
    for i, mod in enumerate(attn):
        cache.attn_context[mod] = history[2*i:2*i+2]
    cache.conv_context = dict(zip(conv, history[2*len(attn):]))
    cache.mask_key = (cache.prefix_len, cache.prefix_len + current.shape[1])
    cache.joint_mask = joint_mask
    cache.latent_mask = latent_mask
    return cache.flow(current, times, ids)

def export(name, module, fn, args, inputs, outputs, axes):
    path = HERE / (name + ".onnx")
    if not os.environ.get('ONNX_REUSE'):
        torch.onnx.export(Graph(module, fn).eval(), args, str(path), input_names=inputs,
                      output_names=outputs, opset_version=17, dynamic_axes=axes, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    print("exported", name, flush=True)
    def run(*args):
        data = {key: value.detach().numpy() if isinstance(value, torch.Tensor) else value
                for key, value in zip(inputs, args)}
        return session.run(None, {i.name: data[i.name] for i in session.get_inputs()})
    return run

def main():
    torch.set_num_threads(4)
    checkpoint = Path(sys.argv[1]).resolve()
    branches = int(sys.argv[3])
    model = InferenceSession(checkpoint, EXP / "config.yaml", device="cpu", with_reference=False)
    g = model.model
    tokens = torch.arange(20, dtype=torch.long)[None] + 3
    lengths_text = torch.tensor([tokens.shape[1]])
    blank = torch.tensor([False])
    text_model = model.text_encoder
    run_text = export("text_encoder", text_model, text_forward, (tokens, lengths_text, blank),
                      ["tokens", "lengths", "blank"], ["text"], {"tokens": {1: "tokens_n"}, "text": {1: "tokens_n"}})
    for width in (1, 31, 640):
        tokens = torch.full((1, width), 3, dtype=torch.long)
        lengths_text = torch.tensor([width])
        expected = text_forward(text_model, tokens, lengths_text, blank).numpy()
        np.testing.assert_allclose(run_text(tokens, lengths_text, blank)[0], expected, rtol=5e-4, atol=5e-4)
    text = torch.randn(branches,32, model.config["model"]["text_encoder_dim_for_gen"])
    lengths = torch.tensor([25,1,25] if branches==3 else [25])
    dur = torch.full((branches,), 4.)
    prefix = torch.randn(branches,32,g.latent_dim)
    current = torch.randn(branches,8,g.latent_dim)
    ids = torch.cat((torch.ones(branches,32), torch.full((branches,8),2)),1).long()
    times = torch.full((branches,8), .25)
    proj=export("condition",g,project,(text,lengths),["text","lengths"],["text_f","text_c"],
                {"text":{1:"tokens_n"},"text_f":{1:"tokens_n"}})
    tf,tc=project(g,text,lengths)
    _, attn, conv = build_cache(g,tf,tc,lengths,dur)
    names = [f"kv_{i}_{kind}" for i in range(len(attn)) for kind in ("key","value")] + [f"conv_{i}" for i in range(len(conv))]
    axes = {k:{2:"history" if i<len(attn)-len(g.joint_blocks) else "tokens_n"} for i in range(len(attn)) for k in names[2*i:2*i+2]}
    refresh_ort=export("cache_refresh",g,refresh,(prefix,ids,tf,tc,lengths,dur),
        ["prefix","ids","text_f","text_c","lengths","duration"], names,
        {"prefix":{1:"history"},"ids":{1:"total"},"text_f":{1:"tokens_n"},**axes})
    cache=refresh(g,prefix,ids,tf,tc,lengths,dur)
    start=prefix.shape[1]
    end=ids.shape[1]
    nt=text.shape[1]
    joint_ids=torch.cat((torch.where(torch.arange(nt)[None,:]<lengths[:,None],1,0),ids+1),1)
    jm=build_dense_chunk_mask(joint_ids,end-start,nt+end,current.device,current.dtype,q_start=nt+start)
    lm=build_dense_chunk_mask(ids,end-start,end,current.device,current.dtype,q_start=start)
    flow_ort=export("flow_cached", g, flow, (current,times,ids,tc,dur,jm,lm,*cache),
        ["current","times","ids","text_c","duration","joint_mask","latent_mask"]+names, ["flow"],
        {"current":{1:"chunk"},"times":{1:"chunk"},"ids":{1:"total"},"joint_mask":{2:"chunk",3:"joint_total"},
         "latent_mask":{2:"chunk",3:"total"},"flow":{1:"chunk"},**axes})
    expected=flow(g,current,times,ids,tc,dur,jm,lm,*cache).numpy()
    tf_o,tc_o=proj(text,lengths)
    kv=refresh_ort(prefix,ids,tf_o,tc_o,lengths,dur)
    got=flow_ort(current,times,ids,tc_o,dur,jm,lm,*kv)[0]
    np.testing.assert_allclose(got,expected,rtol=1e-4,atol=1e-4)
    print("condition, cache, flow single-block parity:",float(np.max(np.abs(got-expected))))

if __name__ == "__main__":
    with torch.no_grad():
        main()

"""Next-token logits from a Qwen3 checkpoint in fp32, one layer in memory at a time.

A 4B model in fp32 needs about 16 GB, and bf16 is several times slower on CPUs without AMX.
Every sequence goes through layer 1, then layer 2 and so on, so only one layer is ever loaded.
"""
from __future__ import annotations

import json
import os
import time


def batches_by_length(lengths: list[int], batch_tokens: int) -> list[list[int]]:
    out, cur = [], []
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        if cur and lengths[i] * (len(cur) + 1) > batch_tokens:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


def next_token_logits(path: str, seqs: list[list[int]], token_ids: list[int], threads: int = 4,
                      batch_tokens: int = 3000) -> list[list[float]]:
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

    torch.set_num_threads(threads)
    cfg = AutoConfig.from_pretrained(path)
    cfg._attn_implementation = "sdpa"
    with open(os.path.join(path, "model.safetensors.index.json")) as f:
        index = json.load(f)["weight_map"]

    def tensor(name):
        with safe_open(os.path.join(path, index[name]), "pt") as f:
            return f.get_tensor(name).float()

    embed = tensor("model.embed_tokens.weight")
    head = embed[token_ids] if cfg.tie_word_embeddings else tensor("lm_head.weight")[token_ids]
    rotary = Qwen3RotaryEmbedding(cfg)
    batches = batches_by_length([len(s) for s in seqs], batch_tokens)
    hidden = []
    for b in batches:
        ids = torch.zeros(len(b), max(len(seqs[i]) for i in b), dtype=torch.long)
        for r, i in enumerate(b):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
        hidden.append(embed[ids])
    del embed

    t0 = time.time()
    with torch.inference_mode():
        for n in range(cfg.num_hidden_layers):
            with torch.device("meta"):
                layer = Qwen3DecoderLayer(cfg, n)
            pre = f"model.layers.{n}."
            layer.load_state_dict({k[len(pre):]: tensor(k) for k in index if k.startswith(pre)}, assign=True)
            layer.eval()
            for j, h in enumerate(hidden):
                # Right padding with a causal mask: a real token never sees the padding.
                L = h.shape[1]
                mask = torch.ones(L, L, dtype=torch.bool).tril()[None, None]
                out = layer(h, attention_mask=mask, position_embeddings=rotary(h, torch.arange(L)[None]))
                hidden[j] = out[0] if isinstance(out, tuple) else out
            print(f"layer {n + 1}/{cfg.num_hidden_layers} {time.time() - t0:.0f}s", flush=True)
        norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        norm.weight.data = tensor("model.norm.weight")
        result = [None] * len(seqs)
        for b, h in zip(batches, hidden):
            for r, i in enumerate(b):
                result[i] = (norm(h[r, len(seqs[i]) - 1]) @ head.T).tolist()
    return result

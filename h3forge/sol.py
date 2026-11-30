"""Guidance at ComfyUI's native H3 Sol producer and output projection seams."""
from bisect import bisect_left
from inspect import getclosurevars
import sys
from types import SimpleNamespace

import torch

from .attention import feta_samples, sampled_feta_gain
from .layout import target_segments
from .nag import NAG_CHUNK, lite_delta, nag_combine, negative_text_inputs, negative_text_kv, text_segment


def _native_sparse_module(callback):
    # nodes.load_custom_node also imports comfy_extras files under their full
    # filesystem path, creating a distinct class from the package import.
    name = getattr(callback, "__module__", "")
    if name == "comfy_extras.nodes_sparse_attention" or name.replace("\\", "/").endswith("/comfy_extras/nodes_sparse_attention"):
        return sys.modules[name]
    return None


def native_sol_patch(callback):
    # Core exposes the registered block/attention callable, but does not publish
    # its configured SparseAttnPatch in transformer_options. Read only the
    # state of the two closures made by core's make_h3_block_patch.
    module = _native_sparse_module(callback)
    if module is None or not getattr(callback, "__qualname__", "").startswith("make_h3_block_patch.<locals>."):
        return None

    patch = getclosurevars(callback).nonlocals.get("patch")
    if not isinstance(patch, module.SparseAttnPatch):
        raise RuntimeError("unrecognized ComfyUI H3 sparse producer registration")
    return patch


def native_dense_backend(override, forge_override):
    # A native Sol installed after Forge wraps the Forge override itself.
    # For an explicitly dense Sol step, unwrap the native dispatcher so the
    # same NAG/FETA is not applied once in each override.
    if (_native_sparse_module(override) is not None
            and getattr(override, "__qualname__", "") == "make_attention_override.<locals>.override"):
        override = getclosurevars(override).nonlocals["previous"]
    return None if override is forge_override else override


def guided_sol(state, patch, h, rope, options, *, nag, feta):
    from comfy.model_management import cast_to
    from comfy.model_prefetch import pause_malloc_graph
    core = sys.modules[type(patch).__module__]

    if patch.vsa or patch.topk_ratio:
        raise ValueError("H3Forge guidance on the native sparse producer requires selection=sol-attn")
    attn = state.blocks[state.block_index].attn
    heads, dim = attn.heads, attn.head_dim
    cfg = state.nag
    seg = target_segments(state.layout)
    t0, t1 = text_segment(state.layout)
    if t0 != 0 or h.shape[0] != state.layout.seq_len:
        raise ValueError("Sol guidance requires native H3 packing with leading text")
    spans = ((seg.audio_start, seg.audio_stop, cfg.audio_strength),
             (seg.video_start, seg.video_stop, cfg.video_strength)) if nag else ()
    lite = nag and cfg.mode == "lite"
    deltas = []
    q_samples, k_samples = [], []
    if feta:
        # A CPU index plan lets each producer chunk take a contiguous slice of
        # the plan without a device nonzero()/sync inside the producer.
        rows, head_ids = feta_samples(state, heads, "cpu")
        sample_rows = rows.flatten().tolist()
        head_ids = head_ids.to(h.device)
    if nag:
        # Only the sidecar outlives this block's allocator recording scope.
        with pause_malloc_graph():
            if lite:
                neg_kv = negative_text_kv(state, cfg, state.block_index, heads=heads, head_dim=dim,
                                          device=h.device, dtype=h.dtype)
            else:
                neg_h, neg_rope = negative_text_inputs(state, cfg, state.block_index, h.device, h.dtype)
        if lite:
            pos_kv = tuple(h.new_empty(1, heads, t1, dim) for _ in range(2))

    weights = tuple(cast_to(norm.weight, device=h.device) for norm in (attn.q_norm, attn.k_norm))
    offset = 0

    def projection(x):
        nonlocal offset
        raw = attn.qkv_proj(x)
        if offset == h.shape[0]:
            return raw  # Sol bootstraps pooling in two passes; observe once.
        start, stop = offset, offset + x.shape[0]
        offset = stop
        packed = raw.view(x.shape[0], 3, heads, dim)
        freqs = rope[:, start:stop]
        if feta:
            a, b = bisect_left(sample_rows, start), bisect_left(sample_rows, stop)
            sites = torch.tensor(sample_rows[a:b], dtype=torch.long, device=h.device) - start
        if lite:
            q, k = (packed[:, j].unsqueeze(0).clone(memory_format=torch.contiguous_format) for j in (0, 1))
        elif feta and a < b:
            selected = packed[sites[:, None], :, head_ids[None, :]]
            q, k = (selected[:, :, j].unsqueeze(0).contiguous() for j in (0, 1))
            freqs = freqs[:, sites]
        else:
            return raw
        core.ck.rms_rope_split_half_(q, k, freqs, *weights, epsilon=attn.q_norm.eps, rot_dim=freqs.shape[-3] * 2)
        if feta and a < b:
            if lite:
                q_samples.append(q[0, sites[:, None], head_ids[None, :]])
                k_samples.append(k[0, sites[:, None], head_ids[None, :]])
            else:
                q_samples.append(q[0])
                k_samples.append(k[0])
        if lite:
            ntext = min(stop, t1) - start
            if ntext > 0:
                pos_kv[0][:, :, start:start+ntext].copy_(k[:, :ntext].transpose(1, 2))
                pos_kv[1][0, :, start:start+ntext].copy_(packed[:ntext, 2].transpose(0, 1))
            for lo, hi, strength in spans:
                if strength:
                    for i in range(max(lo, start), min(hi, stop), NAG_CHUNK):
                        j = min(i + NAG_CHUNK, hi, stop)
                        delta = lite_delta(q[:, i-start:j-start].transpose(1, 2), pos_kv, neg_kv, cfg)
                        deltas.append((i, j, strength, delta[0].transpose(0, 1)))
        return raw

    def producer(x, freqs, opts, project):
        # Core keeps ownership of its chunk size, bootstrap, quantization,
        # exact conditioning sinks and per-block/per-branch pooled statistics.
        view = SimpleNamespace(heads=heads, head_dim=dim, q_norm=attn.q_norm, k_norm=attn.k_norm,
                               qkv_proj=project, out_proj=lambda out: out.view(-1, heads, dim))
        return core.h3_sparse_attention(view, x, freqs, opts, patch, state.block_index)

    out = producer(h, rope, options, projection if lite or feta else attn.qkv_proj)
    if nag and not lite:
        # The square Sol kernel sees the negative prefix at its native length.
        # Move the suffix's rows together with their ORIGINAL rotary table.
        shift = neg_h.shape[0] - t1
        segments = [(0, t1 + shift, "text")] + [(lo + shift, hi + shift, kind)
                    for lo, hi, kind in state.layout.segments if kind != "text"]
        opts = {**options, "uuids": (*options.get("uuids", ()), "h3forge-negative"),
                "minimax_h3_layout": SimpleNamespace(segments=segments, seq_len=h.shape[0]+shift)}
        neg = producer(torch.cat((neg_h, h[t1:])), torch.cat((neg_rope, rope[:, t1:]), dim=1), opts, attn.qkv_proj)
        for lo, hi, strength in spans:
            if strength:
                for i in range(lo, hi, NAG_CHUNK):
                    j = min(i + NAG_CHUNK, hi)
                    pos = out[i:j]
                    delta = nag_combine(pos, neg[i+shift:j+shift], cfg.scale, cfg.tau, cfg.alpha) - pos
                    pos.add_(delta, alpha=strength)
    for i, j, strength, delta in deltas:
        out[i:j].add_(delta, alpha=strength)
    if nag:
        state.nag_calls += 1
    if feta:
        def sample(chunks):
            return torch.cat(chunks).view(*rows.shape, head_ids.numel(), dim).permute(2, 0, 1, 3).unsqueeze(0)
        gain = sampled_feta_gain(state.policy, sample(q_samples), sample(k_samples))
        out[seg.video_start:seg.video_stop].mul_(gain.to(out.dtype))
        state.feta_calls += 1
    return attn.out_proj(out.flatten(1))

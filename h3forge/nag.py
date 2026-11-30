from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .layout import target_segments
from .state import in_sigma_window, persistent_allocations

LOG = "[H3Forge]"

# H3 is a single-stream packed transformer: text, references, audio, and video
# share one self-attention per block, so faithful dual-branch NAG would cost
# close to a second full forward (the Flux case, not the Wan case). NAG-Lite
# instead adds a negative-text sidecar and guides only the text-conditioned
# contribution to the target audio/video rows. Two documented approximations:
# the sidecar text state is frozen at the refined embedding rather than
# re-evolved through earlier blocks, and standalone text attention does not
# share the packed softmax denominator (lite mode) — hence the name NAG-Lite,
# not "the official NAG implementation for H3".
NAG_MODES = ("lite", "faithful_selective")
NAG_CHUNK = 1024
# (index, count) of the prompt segment the current context window carries, set by the context wrapper.
PROMPT_WINDOW_KEY = "h3forge_prompt_window"


@dataclass
class NAGConfig:
    # None: the settings are in place and a caller supplies the negatives (nodes.nag_with_negatives).
    negative_context: torch.Tensor | None
    mode: str = "lite"
    scale: float = 3.0
    tau: float = 2.5
    alpha: float = 0.15
    sigma_end: float = 0.70
    first_block: int = 8
    last_block: int = 28
    video_strength: float = 1.0
    audio_strength: float = 0.5
    window: tuple[float, float] | None = None
    # One negative per prompt segment (None: that segment's windows run unguided). Empty means
    # negative_context guides every window.
    segments: tuple[torch.Tensor | None, ...] = ()
    # Set by a caller that samples part of a longer list of prompts (one take of a run, say): the index of
    # the segment its first window uses. Without it the segments must match the positive's one for one.
    first_segment: int | None = None

    def segment_for(self, options) -> tuple[int, torch.Tensor | None]:
        """The negative for the window being denoised, with its index as a cache key."""
        if not self.segments:
            return 0, self.negative_context
        window = (options or {}).get(PROMPT_WINDOW_KEY)
        first = self.first_segment
        if first is not None:
            index = first + (window[0] if window else 0)
            if index >= len(self.segments) or (window and first + window[1] > len(self.segments)):
                raise ValueError(f"{LOG} the NAG negative has {len(self.segments)} prompt segments, but this "
                                 f"sampling starts at segment {first + 1} and needs {window[1] if window else 1}")
            return index, self.segments[index]
        if window is None or window[1] != len(self.segments):
            raise ValueError(
                f"{LOG} the NAG negative has {len(self.segments)} prompt segments, so the context windows need "
                f"a positive pipe prompt with the same number of segments (got {window[1] if window else 'none'})")
        return window[0], self.segments[window[0]]

    def __post_init__(self):
        if self.mode not in NAG_MODES:
            raise ValueError(f"NAG mode must be one of {NAG_MODES}, got {self.mode!r}")
        if self.first_block > self.last_block:
            raise ValueError(f"first_block ({self.first_block}) must not exceed last_block ({self.last_block})")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError(f"nag_alpha must be within [0, 1], got {self.alpha}")
        if self.scale < 1.0:
            raise ValueError(f"nag_scale must be >= 1, got {self.scale}")
        if self.tau < 1.0:
            raise ValueError(f"nag_tau must be >= 1, got {self.tau}")
        for context in (self.negative_context, *self.segments):
            if context is None:
                continue
            if context.ndim != 3 or context.shape[0] != 1:
                raise ValueError(
                    f"negative conditioning must be a [1, tokens, channels] context, "
                    f"got {tuple(context.shape)}"
                )


@dataclass
class NAGRuntime:
    refined: dict[int, torch.Tensor] = field(default_factory=dict)  # by prompt segment
    kv_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    cache_key: tuple | None = None


def nag_combine(z_pos: torch.Tensor, z_neg: torch.Tensor, scale: float, tau: float, alpha: float) -> torch.Tensor:
    """Guide BHSD attention features with one L1 cap per token.

    Reducing over heads and channels is equivalent to concatenating the heads
    before applying the cap in the Wan/joint NAG reference processors.
    """
    dtype = z_pos.dtype
    pos = z_pos.float()
    guided = pos * scale - z_neg.float() * (scale - 1.0)
    norm_pos = pos.abs().sum(dim=(1, 3), keepdim=True)
    norm_guided = guided.abs().sum(dim=(1, 3), keepdim=True)
    multiplier = (tau * norm_pos / norm_guided.clamp_min(torch.finfo(guided.dtype).tiny)).clamp(max=1.0)
    guided = guided * multiplier
    return (guided * alpha + pos * (1.0 - alpha)).to(dtype)


def text_segment(layout) -> tuple[int, int]:
    text = [s for s in layout.segments if s[2] == "text"]
    if len(text) != 1:
        raise RuntimeError(f"expected one text segment in the packed layout, got {text}")
    return int(text[0][0]), int(text[0][1])


def nag_scheduled(state, options=None):
    cfg = state.nag
    return (cfg is not None and cfg.scale > 1 and cfg.alpha > 0
            and (cfg.negative_context is not None or any(s is not None for s in cfg.segments))
            and (cfg.video_strength != 0 or cfg.audio_strength != 0)
            and (state.current_sigma is None or state.current_sigma >= cfg.sigma_end)
            and in_sigma_window(cfg.window, state.current_sigma)
            and not any((options or {}).get("cond_or_uncond") or ()))


def nag_active(state, options=None):
    return (state.block_index is not None and nag_scheduled(state, options)
            and state.nag.first_block <= state.block_index <= state.nag.last_block
            and state.nag.segment_for(options)[1] is not None)


def lite_delta(q, positive_kv, negative_kv, cfg):
    """Text-only sidecar on at most NAG_CHUNK target queries."""
    pos = F.scaled_dot_product_attention(q, *positive_kv)
    neg = F.scaled_dot_product_attention(q, *negative_kv)
    return nag_combine(pos, neg, cfg.scale, cfg.tau, cfg.alpha) - pos


def negative_text_inputs(state, cfg, block_index, device, dtype, options=None):
    """Modulated text and its native rotary table, shared by both NAG backends."""
    from comfy.ldm.minimax.model import rope_rotation_table

    runtime = state.nag_runtime
    if runtime is None:
        runtime = state.nag_runtime = NAGRuntime()
    segment, context = cfg.segment_for(options)
    if segment not in runtime.refined:
        with persistent_allocations():
            runtime.refined[segment] = state.diffusion.preprocess_text_embeds(context.to(device=device, dtype=dtype))
    refined = runtime.refined[segment]
    block = state.blocks[block_index]
    args = state.block_args
    if args is None:
        raise RuntimeError("NAG requires the current native H3 block arguments")
    _, text_stop = text_segment(state.layout)
    text_row = next(row for a, _, row in args["mod_segments"]
                    if a < text_stop and isinstance(row, int) and row % 3 == 1)
    shift, scale, *_ = block.adaln_proj(args["t_emb"])
    hidden = block.norm1(refined[0])
    hidden = hidden * (1 + scale[text_row].to(hidden.dtype)) + shift[text_row].to(hidden.dtype)
    positions = torch.zeros(hidden.shape[0], 3, dtype=torch.float64)
    positions[:, 0] = torch.arange(hidden.shape[0], dtype=torch.float64)
    rope = rope_rotation_table(state.diffusion.rope_freqs(positions, device), dtype)
    return hidden, rope


@torch.no_grad()
def negative_text_kv(state, cfg: NAGConfig, block_index: int, *, heads: int, head_dim: int,
                     device, dtype, options=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Project and cache the negative text's normalized, rotary-positioned K/V."""
    key = (state.current_sigma, str(device), dtype)
    runtime = state.nag_runtime
    entry = (cfg.segment_for(options)[0], block_index)
    if runtime is not None and runtime.cache_key == key and entry in runtime.kv_cache:
        return runtime.kv_cache[entry]
    hidden, rope = negative_text_inputs(state, cfg, block_index, device, dtype, options)
    runtime = state.nag_runtime
    if key != runtime.cache_key:
        with persistent_allocations():
            runtime.kv_cache.clear()
        runtime.cache_key = key
    block = state.blocks[block_index]
    captured = []

    def capture(func, q, k, v, native_heads, *args, **kwargs):
        if k.shape[-1] != head_dim:
            raise RuntimeError("negative attention shape differs from the native positive stream")
        captured.append((k, v))
        # Native Attention owns Q/K norm, partial rotary layout, and quantized
        # projection semantics. Its normal output projection receives zeros;
        # there is no negative SxS attention or second DiT traversal here.
        return q.new_zeros((1, q.shape[2], native_heads * q.shape[-1]))

    with persistent_allocations():
        block.attn(hidden, rope_freqs=rope, transformer_options={"optimized_attention_override": capture})
        # A forward that attends in head groups hands the heads over in order.
        pair = captured[0] if len(captured) == 1 else tuple(torch.cat(part, dim=1) for part in zip(*captured))
    if not captured or pair[0].shape[1] != heads:
        raise RuntimeError("negative attention shape differs from the native positive stream")
    runtime.kv_cache[entry] = pair
    return pair


def head_group(state, heads: int) -> tuple[int, int]:
    """``(first head, all heads)`` for an attention call that carries ``heads`` heads.

    KJNodes' low-memory H3 attention (``attention_head_chunks`` above 1) calls the kernel once per
    group of heads, in order, with nothing in the call to say which group it is. The block's own
    head count tells a group from a whole call, and the groups are counted as they arrive; the
    count starts again at every block.
    """
    attn = getattr(state.blocks[state.block_index], "attn", None) if state.blocks is not None else None
    total = int(getattr(attn, "heads", heads))
    if heads >= total:
        state.nag_head_offset = 0
        return 0, heads
    first = state.nag_head_offset
    if first + heads > total:
        first = 0
    state.nag_head_offset = (first + heads) % total
    return first, total


def apply_nag(state, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, *,
              skip_output_reshape: bool, transformer_options: dict | None = None,
              attn_mask: torch.Tensor | None = None, packed_attention=None) -> torch.Tensor:
    """Inject the NAG text-guidance delta into target audio/video attention rows."""
    cfg = state.nag
    if state.layout is None or not nag_active(state, transformer_options):
        return out
    if attn_mask is not None:
        # The real attention excluded masked keys; a maskless sidecar delta
        # would be computed over keys the model's output never saw.
        raise ValueError("NAG cannot guide pre-masked H3 attention")
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[2] != state.layout.seq_len:
        raise ValueError("NAG requires native packed H3 queries")

    seg = target_segments(state.layout)
    t0, t1 = text_segment(state.layout)
    if t1 <= t0:
        return out
    heads, head_dim = int(q.shape[1]), int(q.shape[-1])
    # With attention in head groups this call holds some of the heads: guide them with the same
    # heads of the negative. The L1 cap then spans the group's heads, not all of them.
    first, total = head_group(state, heads)
    k_neg, v_neg = negative_text_kv(state, cfg, state.block_index, heads=total, head_dim=head_dim,
                                    device=q.device, dtype=q.dtype, options=transformer_options)
    if total != heads:
        k_neg, v_neg = k_neg[:, first:first + heads], v_neg[:, first:first + heads]
    positive = out if skip_output_reshape else out.reshape(1, q.shape[2], heads, head_dim).transpose(1, 2)
    negative = None
    if cfg.mode == "faithful_selective":
        k_neg_all = torch.cat([k[:, :, :t0], k_neg, k[:, :, t1:]], dim=2)
        v_neg_all = torch.cat([v[:, :, :t0], v_neg, v[:, :, t1:]], dim=2)
        if packed_attention is None:
            raise ValueError("packed NAG requires the selected attention backend")
        negative = packed_attention(q, k_neg_all, v_neg_all, k_neg.shape[2])

    out = out.clone()
    for start, stop, strength in ((seg.audio_start, seg.audio_stop, cfg.audio_strength),
                                  (seg.video_start, seg.video_stop, cfg.video_strength)):
        if strength == 0.0 or stop <= start:
            continue
        for lo in range(start, stop, NAG_CHUNK):
            hi = min(lo + NAG_CHUNK, stop)
            if negative is None:
                delta = lite_delta(q[:, :, lo:hi], (k[:, :, t0:t1], v[:, :, t0:t1]), (k_neg, v_neg), cfg)
            else:
                pos = positive[:, :, lo:hi]
                delta = nag_combine(pos, negative[:, :, lo:hi], cfg.scale, cfg.tau, cfg.alpha) - pos
            if skip_output_reshape:
                out[:, :, lo:hi].add_(delta, alpha=strength)
            else:
                out[:, lo:hi].add_(delta.transpose(1, 2).flatten(2), alpha=strength)
    state.nag_calls += 1
    return out

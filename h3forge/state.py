from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any

import torch


def sigma_window(model, start_percent, end_percent):
    if not 0 <= start_percent <= end_percent <= 1:
        raise ValueError("expected 0 <= start_percent <= end_percent <= 1")
    if (start_percent, end_percent) == (0, 1):
        return None
    sampling = model.get_model_object("model_sampling")
    return float(sampling.percent_to_sigma(end_percent)), float(sampling.percent_to_sigma(start_percent))


def in_sigma_window(window, sigma):
    if window is None:
        return True
    if sigma is None:
        raise ValueError("a scheduled H3 guidance node needs the current sampler sigma")
    return window[0] <= sigma <= window[1]


def persistent_allocations():
    """Core's allocation scope for buffers that survive the current block."""
    try:
        from comfy.model_prefetch import pause_malloc_graph
    except ImportError:
        # Older cores use the per-model recorder rejected by require_eager_allocations.
        return nullcontext()
    return pause_malloc_graph()


def require_eager_allocations(diffusion):
    """Reject the native allocation recorder before custom window/guidance work.

    With the pinned core, asynchronous allocator capture and Forge's persistent
    sparse/guidance buffers can abort the process in cudaFreeAsync. A Python
    exception cannot recover that crash. Use core's explicit compiler opt-out.
    """
    if getattr(diffusion, "_comfy_malloc_graph", None) is not None:
        raise RuntimeError(
            "[H3Forge] ComfyUI's model allocation compiler is incompatible with Forge. "
            "Restart ComfyUI with --disable-comfy-compiler. Sparse FlexAttention compilation remains enabled."
        )


@dataclass
class AttentionPolicy:
    mode: str = "flex_sliding"
    temporal_window: float = 40.0
    spatial_radius: float = 8.0
    bridge_stride: int = 40
    first_dense_layers: int = 2
    first_dense_fraction: float = 0.15
    feta_enabled: bool = False
    feta_strength: float = -1.0  # Automatic H3 weight, resolved from the active layout.
    feta_weight_per_frame: float = 0.0  # Above 0: weight = this * window latent frames, overriding feta_strength.
    feta_max_gain: float = 1.15
    feta_first_layer: int = 6
    feta_last_layer: int = 42
    feta_max_spatial_samples: int = 128
    feta_max_heads: int = 8
    feta_window: tuple[float, float] | None = None

    def __post_init__(self):
        if self.feta_first_layer > self.feta_last_layer:
            raise ValueError(
                f"feta_first_layer ({self.feta_first_layer}) must not exceed "
                f"feta_last_layer ({self.feta_last_layer})"
            )


@dataclass
class RuntimeState:
    policy: AttentionPolicy
    default_policy: AttentionPolicy | None = None
    layout: Any = None
    block_index: int | None = None
    block_args: Any = None
    step_index: int | None = None
    total_steps: int | None = None
    current_sigma: float | None = None
    in_run: bool = False
    bypass_guidance: bool = False
    nag: Any = None
    nag_runtime: Any = None
    nag_head_offset: int = 0  # heads already guided in this block, when attention arrives in head groups
    feta_sample_cache: tuple | None = None
    diffusion: Any = None
    blocks: Any = None
    mask_cache: OrderedDict = field(default_factory=OrderedDict)
    mask_cache_limit: int = 32
    mask_hits: int = 0
    mask_misses: int = 0
    mask_evictions: int = 0
    dense_calls: int = 0
    sparse_calls: int = 0
    feta_calls: int = 0
    feta_gain_totals: dict[torch.device, torch.Tensor] = field(default_factory=dict)
    nag_calls: int = 0
    declines: dict[str, int] = field(default_factory=dict)

    def note_decline(self, reason: str) -> None:
        self.declines[reason] = self.declines.get(reason, 0) + 1

    def apply_feta_gain(self, video_rows, raw_gain):
        applied = raw_gain.clamp(1.0, self.policy.feta_max_gain)
        # The FP32 operand keeps multiplication in FP32. Only its result rounds
        # to the video dtype, with no persistent FP32 copy of the video rows.
        video_rows.mul_(applied.reshape(1))
        self.feta_calls += 1
        if not self.in_run:
            return
        totals = self.feta_gain_totals.get(applied.device)
        if totals is None:
            with persistent_allocations():
                totals = torch.zeros(6, device=applied.device, dtype=torch.float32)
                totals[4].fill_(float("inf"))
            self.feta_gain_totals[applied.device] = totals
        totals[0].add_(applied)
        torch.maximum(totals[1], applied, out=totals[1])
        totals[2].add_(applied > 1)
        totals[3].add_(raw_gain)
        torch.minimum(totals[4], raw_gain, out=totals[4])
        torch.maximum(totals[5], raw_gain, out=totals[5])

    def begin_run(self) -> None:
        self.in_run = True
        self.layout = None
        self.block_index = None
        self.block_args = None
        self.step_index = None
        self.total_steps = None
        self.current_sigma = None
        # Config is re-resolved from the sampled clone's transformer_options on
        # every forward; resetting here keeps a stale config from surviving a
        # run whose forwards never resolve (e.g. an aborted sample).
        self.nag = None
        self.nag_runtime = None
        self.nag_head_offset = 0
        self.feta_sample_cache = None
        if self.default_policy is not None:
            self.policy = self.default_policy
        self.dense_calls = 0
        self.sparse_calls = 0
        self.feta_calls = 0
        self.feta_gain_totals.clear()
        self.nag_calls = 0
        self.mask_hits = 0
        self.mask_misses = 0
        self.mask_evictions = 0
        self.declines.clear()

    def stats(self, *, include_gains=True) -> str:
        bits = [f"sparse={self.sparse_calls}", f"dense={self.dense_calls}", f"feta={self.feta_calls}"]
        if self.nag_calls:
            bits.append(f"nag={self.nag_calls}")
        if self.mask_hits or self.mask_misses:
            bits.append(f"masks=hit:{self.mask_hits},miss:{self.mask_misses},evict:{self.mask_evictions}")
        if self.declines:
            bits.append("declines=" + ",".join(f"{k}:{v}" for k, v in sorted(self.declines.items())))
        if include_gains and self.feta_gain_totals:
            # One host read per device after a completed run.
            totals = [t.tolist() for t in self.feta_gain_totals.values()]
            mean = sum(t[0] for t in totals) / self.feta_calls
            peak = max(t[1] for t in totals)
            amplified = int(sum(t[2] for t in totals))
            raw_mean = sum(t[3] for t in totals) / self.feta_calls
            bits.extend((f"feta_gain_mean={mean:.6f}", f"feta_gain_max={peak:.6f}",
                         f"feta_gain_gt1={amplified}/{self.feta_calls}",
                         f"feta_raw_mean={raw_mean:.6f}", f"feta_raw_min={min(t[4] for t in totals):.6f}",
                         f"feta_raw_max={max(t[5] for t in totals):.6f}"))
        return " ".join(bits)


def resolve_step(transformer_options: dict, sigma: float | None = None) -> tuple[int | None, int | None]:
    """Best-effort sampler step resolution from ComfyUI transformer_options.

    Callers that already resolved the current sigma pass it in so the sigmas
    tensor is read (one GPU→CPU sync) once per forward, not once per resolver.
    """
    sample_sigmas = transformer_options.get("sample_sigmas")
    if sample_sigmas is None:
        return None, None
    total = max(int(sample_sigmas.shape[0]) - 1, 0)
    if sigma is None:
        sigma = resolve_sigma(transformer_options)
    if sigma is None:
        return None, total
    try:
        vals = sample_sigmas.detach().float().flatten()
        idx = int((vals - sigma).abs().argmin())
        return min(idx, total), total
    except Exception:
        return None, total


def resolve_sigma(transformer_options: dict) -> float | None:
    """Best-effort current-sigma resolution, independent of the full schedule."""
    current = transformer_options.get("sigmas")
    if current is None or getattr(current, "numel", lambda: 0)() == 0:
        return None
    try:
        return float(current.flatten()[0])
    except Exception:
        return None

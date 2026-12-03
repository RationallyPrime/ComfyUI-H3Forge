from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import torch

from comfy.patcher_extension import WrappersMP

from .attention import LOG, feta_active, feta_scheduled, make_attention_override, prune_run_caches
from .beat_refs import BEAT_REFS_KEY, parse_beat_refs
from .context import (
    AUDIO_CONTEXT_MODES,
    HANDOFF_MODES,
    SEGMENT_SEAMS,
    ContextPolicy,
    make_context_wrapper,
    make_freenoise_wrapper,
)
from .layout import padded_spatial_shape
from .nag import NAG_MODES, NAGConfig, nag_active, nag_scheduled
from .sol import guided_sol, native_dense_backend, native_sol_patch
from . import renoise
from .prompt import (
    combine_conditioning_segments,
    compose_segment_prompts,
    encode_pipe_prompt,
    make_segmented_extra_conds,
    parse_segment_durations,
    split_pipe_prompt,
)
from .refpacks import encode_refpack_pipe_prompt
from . import refx
from .state import AttentionPolicy, RuntimeState, require_eager_allocations, resolve_sigma, resolve_step, sigma_window
from .timeline import (
    DEFAULT_DURATION_SECONDS,
    DURATION_CHOICES,
    MIN_CAP_SECONDS,
    TRAINED_MAX_SECONDS,
    av_latent_length,
    cap_latents_for_seconds,
    frames_for_latents,
    frames_for_seconds,
    plan_for_seconds,
    plan_windows,
)

ATTN_KEY = "h3forge_attention"
CTX_KEY = "h3forge_context"
STAMP = "h3forge_block"
STATE_GETTER = "h3forge_state_getter"
POLICY_KEY = "h3forge_attention_policy"
NAG_KEY = "h3forge_nag"
FETA_KEY = "h3forge_feta"
REFERENCE_INPUTS = (
    ("ref_images", "ref_image", "IMAGE", 9),
    ("ref_videos", "ref_video", "IMAGE", 3),
    ("ref_video_audios", "ref_video_audio", "AUDIO", 3),
    ("ref_audios", "ref_audio", "AUDIO", 3),
)


def _require_h3(model):
    diffusion = getattr(getattr(model, "model", None), "diffusion_model", None)
    if diffusion is None or type(diffusion).__name__ != "MiniMaxH3Model":
        raise ValueError(f"{LOG} MiniMax-H3 required; got {type(diffusion).__name__}")
    return diffusion


def _acquire_runtime(model, diffusion):
    """Clone the model and return (clone, transformer_options of the clone).

    The override, wrappers, and block stamps are installed once, whichever
    H3Forge node runs first; the shared RuntimeState behind them carries only
    caches and per-forward transients. Node configuration (attention policy,
    NAG config) is stored in the clone's transformer_options — deep-copied per
    ModelPatcher.clone(), so sibling branches and cached upstream outputs keep
    their own configuration — and resolved into the state at each forward.
    """
    patched = model.clone()
    opts = patched.model_options.setdefault("transformer_options", {})
    if opts.get(STATE_GETTER) is not None:
        state = opts[STATE_GETTER]()
        _bind_forward_config(patched, state, opts)
        return patched, opts

    state = RuntimeState(AttentionPolicy(mode="dense", feta_enabled=False))
    state.default_policy = state.policy
    state.diffusion = diffusion
    state.blocks = diffusion.blocks
    state.override = make_attention_override(state)
    opts.setdefault("optimized_attention_override", state.override)
    opts[STATE_GETTER] = lambda: state
    patched.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, ATTN_KEY, _run_wrapper(state))
    for i in range(len(diffusion.blocks)):
        replacements = patched.model_options["transformer_options"].get("patches_replace", {}).get("dit", {})
        previous = replacements.get(("double_block", i))
        patched.set_model_patch_replace(_BlockStamp(state, i, previous), "dit", "double_block", i)
    # Core replaces transformer_options when installing each block patch.
    # Node settings and the forward binding must both use the final live dict.
    opts = patched.model_options["transformer_options"]
    _bind_forward_config(patched, state, opts)
    return patched, opts


def _bind_forward_config(patched, state, configured_options):
    """Bind one model clone's H3Forge configuration to its forward wrapper.

    ComfyUI reconstructs the transformer-options dictionary for conditioned
    model calls. Wrappers and attention overrides are explicitly propagated,
    but arbitrary custom keys are not guaranteed to survive that path. Capture
    this clone's options in the wrapper that ComfyUI does preserve, and replace
    the inherited binding whenever another H3Forge config node creates a new
    branch. This keeps sibling branches isolated without depending on runtime
    option passthrough.
    """
    patched.remove_wrappers_with_key(WrappersMP.DIFFUSION_MODEL, ATTN_KEY)
    patched.add_wrapper_with_key(
        WrappersMP.DIFFUSION_MODEL,
        ATTN_KEY,
        _forward_wrapper(state, configured_options),
    )


def _schedule_inputs():
    return {key: ("FLOAT", {"default": value, "min": 0.0, "max": 1.0, "step": 0.01})
            for key, value in (("start_percent", 0.0), ("end_percent", 1.0))}


def _feta_per_frame_input():
    # Appended last so positional widget values of saved workflows stay valid.
    return {"feta_weight_per_frame": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 8.0, "step": 0.01,
             "tooltip": "When above 0, the FETA weight is this value times the latent frame count T of the "
             "current window, so one setting works at any window length (0.5 gives T/2, 42 at T=85). "
             "Overrides the fixed weight; zero weight still disables FETA."})}


def _legacy_strict_and_schedule():
    # Older workflows serialize widget values by position. Keep this hidden
    # Boolean before the two percentages; API prompts may omit it.
    return {"strict": ("BOOLEAN", {"default": False, "hidden": True}), **_schedule_inputs()}


class H3ForgeAttention:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "mode": (["flex_sliding", "dense"], {"default": "flex_sliding"}),
            "temporal_window": ("FLOAT", {"default": 40.0, "min": 1.0, "max": 256.0, "step": 1.0}),
            "spatial_radius": ("FLOAT", {"default": 8.0, "min": 0.25, "max": 64.0, "step": 0.25}),
            "bridge_stride": ("INT", {"default": 40, "min": 0, "max": 256}),
            "first_dense_layers": ("INT", {"default": 2, "min": 0, "max": 50}),
            "first_dense_fraction": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
            "feta_enabled": ("BOOLEAN", {"default": False}),
            "feta_strength": ("FLOAT", {"default": AttentionPolicy.feta_strength, "min": -1.0, "max": 256.0,
                                        "step": 0.05, "tooltip": "Negative selects automatic H3 weighting for the "
                                        "current latent frame count (T/4). Zero disables FETA. Positive values set a "
                                        "fixed Enhance-A-Video weight; about T/2 (42 for 85-frame windows) lets most "
                                        "calls rise above 1."}),
            "feta_max_gain": ("FLOAT", {"default": 1.15, "min": 1.0, "max": 2.0, "step": 0.01}),
            "feta_first_layer": ("INT", {"default": 6, "min": 0, "max": 49}),
            "feta_last_layer": ("INT", {"default": 42, "min": 0, "max": 49}),
        }, "optional": {**_legacy_strict_and_schedule(), **_feta_per_frame_input()}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"
    DESCRIPTION = "H3-native sliding/radial sparse attention plus optional video-only FETA-style enrichment."

    def patch(self, model, mode, temporal_window, spatial_radius, bridge_stride,
              first_dense_layers, first_dense_fraction, feta_enabled, feta_strength,
              feta_max_gain, feta_first_layer, feta_last_layer, strict=None, start_percent=0.0, end_percent=1.0,
              feta_weight_per_frame=0.0):
        diffusion = _require_h3(model)
        try:
            policy = AttentionPolicy(
                mode=mode, temporal_window=temporal_window, spatial_radius=spatial_radius,
                bridge_stride=bridge_stride, first_dense_layers=first_dense_layers,
                first_dense_fraction=first_dense_fraction,
                feta_enabled=feta_enabled, feta_strength=feta_strength,
                feta_weight_per_frame=feta_weight_per_frame, feta_max_gain=feta_max_gain, feta_first_layer=feta_first_layer,
                feta_last_layer=feta_last_layer,
                feta_window=sigma_window(model, start_percent, end_percent),
            )
        except ValueError as exc:
            raise ValueError(f"{LOG} {exc}") from exc
        patched, opts = _acquire_runtime(model, diffusion)
        opts[POLICY_KEY] = policy
        return (patched,)


class H3ForgeFETA:
    @classmethod
    def INPUT_TYPES(cls):
        fields = H3ForgeAttention.INPUT_TYPES()["required"]
        return {"required": {"model": ("MODEL",), "feta_weight": fields["feta_strength"],
                             **{k: fields[k] for k in ("feta_max_gain", "feta_first_layer", "feta_last_layer")},
                             **_schedule_inputs()},
                "optional": _feta_per_frame_input()}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/attention"
    # Kept so saved graphs load; H3 Forge — Guidance holds FETA with Sol and NAG.
    DEPRECATED = True
    DESCRIPTION = ("Scale target video using same-site temporal Q/K similarity on the selected attention backend. "
                   "Replaced by H3 Forge — Guidance, which holds FETA with Sol and NAG.")

    def patch(self, model, feta_weight, feta_max_gain, feta_first_layer, feta_last_layer,
              start_percent=0.0, end_percent=1.0, feta_weight_per_frame=0.0):
        diffusion = _require_h3(model)
        window = sigma_window(model, start_percent, end_percent)
        if feta_first_layer > feta_last_layer:
            raise ValueError("feta_first_layer must not exceed feta_last_layer")
        if (not feta_weight or feta_max_gain == 1) and STATE_GETTER not in model.model_options.get(
                "transformer_options", {}):
            return (model,)
        patched, opts = _acquire_runtime(model, diffusion)
        opts[FETA_KEY] = dict(feta_enabled=feta_weight != 0, feta_strength=feta_weight,
                              feta_weight_per_frame=feta_weight_per_frame, feta_max_gain=feta_max_gain,
                              feta_first_layer=feta_first_layer, feta_last_layer=feta_last_layer, feta_window=window)
        return (patched,)


class H3ForgeNAG:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "mode": (list(NAG_MODES), {"default": "lite"}),
            "nag_scale": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 20.0, "step": 0.1}),
            "nag_tau": ("FLOAT", {"default": 2.5, "min": 1.0, "max": 10.0, "step": 0.1,
                                  "tooltip": "Maximum guided-to-positive L1 norm ratio per target token, across all heads."}),
            "nag_alpha": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01}),
            "nag_sigma_end": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.01}),
            "first_block": ("INT", {"default": 8, "min": 0, "max": 49}),
            "last_block": ("INT", {"default": 28, "min": 0, "max": 49}),
            "video_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            "audio_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05}),
        }, "optional": {
            **_legacy_strict_and_schedule(),
            # A socket, after the widgets so saved positional widget values keep their places.
            "negative": ("CONDITIONING", {"tooltip": (
                "The negative prompt. Leave it unconnected when the sampling node supplies the negatives "
                "itself (the MMH3 cockpit does, one per shot): this node then only holds the settings.")})}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/guidance"
    EXPERIMENTAL = True
    DESCRIPTION = (
        "Experimental negative-prompt guidance on target H3 video and audio at CFG 1. Lite guides "
        "the text contribution. Faithful selective evaluates a second packed attention on selected "
        "blocks. Both apply one L1 cap per target token across all heads. A pipe-prompt negative guides "
        "each context window with its own segment. Without a negative the node holds the settings for "
        "a sampling node that supplies its own."
    )

    def patch(self, model, negative=None, mode="lite", nag_scale=3.0, nag_tau=2.5, nag_alpha=0.15,
              nag_sigma_end=0.70, first_block=8, last_block=28, video_strength=1.0, audio_strength=0.5,
              strict=None, start_percent=0.0, end_percent=1.0):
        diffusion = _require_h3(model)
        context, segments = None, ()
        if negative is not None:
            if len(negative) != 1:
                raise ValueError(f"{LOG} NAG expects exactly one negative conditioning entry, got {len(negative)}")
            # A pipe-prompt negative guides each window with its own segment; h3forge_nag_off names
            # segments that have none.
            context, meta = negative[0][0], negative[0][1]
            off = set(meta.get("h3forge_nag_off", ()))
            segments = tuple(None if i in off else s
                             for i, s in enumerate(meta.get("h3forge_prompt_segments", ())))
            if segments and all(s is None for s in segments):
                return (model,)
            if len(segments) == 1:
                segments = ()
        try:
            config = NAGConfig(
                negative_context=context, segments=segments, mode=mode, scale=nag_scale, tau=nag_tau,
                alpha=nag_alpha, sigma_end=nag_sigma_end, first_block=first_block,
                last_block=last_block, video_strength=video_strength,
                audio_strength=audio_strength,
                window=sigma_window(model, start_percent, end_percent),
            )
        except ValueError as exc:
            raise ValueError(f"{LOG} {exc}") from exc
        if ((nag_scale == 1 or not nag_alpha or not (video_strength or audio_strength))
                and NAG_KEY not in model.model_options.get("transformer_options", {})):
            return (model,)
        patched, opts = _acquire_runtime(model, diffusion)
        opts[NAG_KEY] = config
        return (patched,)


def nag_settings(model):
    """The NAG settings on this model's line, or None when no H3 Forge NAG node is on it."""
    return model.model_options.get("transformer_options", {}).get(NAG_KEY)


def nag_with_negatives(model, negatives):
    """The model with its NAG node guided by ``negatives``: one ``[1, tokens, channels]`` context per
    prompt segment of the sampling that follows, in order, or None where a segment has none.

    For a sampling node that pairs each positive with its own negative: the NAG node on the model
    line holds the settings and this supplies the text. A segment without a negative falls back to
    the negative wired into the NAG node, if it has a plain one. Raises ValueError when the model
    carries no NAG settings.
    """
    config = nag_settings(model)
    if config is None:
        raise ValueError(f"{LOG} no H3 Forge NAG node is on this model's line (or its scale is 1)")
    own = None if config.segments else config.negative_context
    negatives = tuple(own if negative is None else negative for negative in negatives)
    if not negatives:
        raise ValueError(f"{LOG} nag_with_negatives needs one entry per prompt segment")
    patched, opts = _acquire_runtime(model, _require_h3(model))
    try:
        opts[NAG_KEY] = replace(config, negative_context=next((n for n in negatives if n is not None), None),
                                segments=negatives if len(negatives) > 1 else (), first_segment=None)
    except ValueError as exc:
        raise ValueError(f"{LOG} {exc}") from exc
    return patched


def nag_from_segment(model, first):
    """The model with its per-segment NAG negatives read from segment ``first`` on (0-based).

    For a caller that samples part of a longer list of prompts: the first context window, or a
    single unwindowed pass, then uses segment ``first`` instead of segment 0. A model without
    per-segment NAG is returned as it is.
    """
    config = model.model_options.get("transformer_options", {}).get(NAG_KEY)
    if config is None or not config.segments:
        return model
    patched, opts = _acquire_runtime(model, _require_h3(model))
    opts[NAG_KEY] = replace(config, first_segment=int(first))
    return patched


def _base_hook(hook):
    # Fun ControlNet runs before/after its preserved base hook. An outer
    # stamp wraps original_block, so guidance is scoped to the base call.
    while type(hook).__name__ == "MiniMaxH3FunControlBlockPatch":
        hook = hook.previous
    return hook


def _legacy_sol(hook, qualname):
    return getattr(hook, "__qualname__", "") == qualname and "sol" in hook.__module__.lower()


class _BlockStamp:
    def __init__(self, state, index, previous=None):
        self.state, self.index, self.previous = state, index, previous
        self.sol = native_sol_patch(_base_hook(previous))

    def __call__(self, args, extra):
        if self.state.bypass_guidance:
            return self.previous(args, extra) if self.previous is not None else extra["original_block"](args)
        def original(block_args):
            self.state.block_index = self.index
            self.state.block_args = block_args
            self.state.nag_head_offset = 0
            opts = block_args["transformer_options"]
            opts[STAMP] = self.index
            try:
                state = self.state
                if block_args.get("layout") is not None:
                    state.layout = block_args["layout"]
                producer = block_args.get("attention")
                sol = self.sol or native_sol_patch(producer)
                if sol is not None:
                    if state.policy.mode == "flex_sliding":
                        raise ValueError("Select one sparse kernel: Model Sparse Attention or Forge Flex")
                    if producer is None:
                        reason = sol.dense_reason(opts, state.layout.seq_len, self.index)
                        if reason is None:
                            raise RuntimeError("native Sol declined the H3 producer inside its configured sparse window")
                        upstream = native_dense_backend(opts.get("optimized_attention_override"), state.override)
                        block_args = {**block_args, "transformer_options": {
                            **opts, "optimized_attention_override": make_attention_override(state, upstream)}}
                        return extra["original_block"](block_args)
                    else:
                        nag, feta = nag_active(state, opts), feta_active(state)
                        if nag or feta:
                            def attention(h, rope_freqs, transformer_options):
                                return guided_sol(state, sol, h, rope_freqs, transformer_options, nag=nag, feta=feta)
                            block_args = {**block_args, "attention": attention}
                        state.sparse_calls += 1
                        return extra["original_block"](block_args)
                elif producer is not None and (nag_active(state, opts) or feta_active(state) or state.policy.mode == "flex_sliding"):
                    raise RuntimeError("the installed H3 attention producer does not expose a Forge guidance seam")

                previous = opts.get("optimized_attention_override")
                if previous is not None and previous is not getattr(state, "override", None):
                    legacy = _legacy_sol(previous, "make_override.<locals>.override")
                    if legacy and state.policy.mode == "flex_sliding":
                        raise ValueError("Select one sparse kernel: SolAttnH3 or Forge Flex")
                    if state.policy.mode == "flex_sliding" or nag_active(state, opts) or feta_active(state):
                        local = {**opts, "optimized_attention_override": make_attention_override(state, previous, legacy_sol=legacy)}
                        block_args = {**block_args, "transformer_options": local}
                return extra["original_block"](block_args)
            finally:
                # A previous hook may run ControlNet after the base block.
                # Its attention must not use the base block's guidance state.
                self.state.block_index = None
                self.state.block_args = None
        if self.previous is not None:
            return self.previous(args, {**extra, "original_block": original})
        return original(args)

    def to(self, device_or_dtype):
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def cleanup(self):
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()

    def models(self):
        return self.previous.models() if hasattr(self.previous, "models") else []


def _run_wrapper(state):
    def wrapper(executor, *args, **kwargs):
        state.begin_run()
        completed = False
        try:
            result = executor(*args, **kwargs)
            completed = True
            return result
        finally:
            # Free the NAG sidecar K/V cache when sampling ends; holding it
            # until the next H3Forge run would pin its VRAM through decoding.
            state.nag_runtime = None
            state.feta_sample_cache = None
            state.in_run = False
            try:
                prune_run_caches(state)
                if state.sparse_calls or state.dense_calls:
                    print(f"{LOG} {state.stats(include_gains=completed)}", flush=True)
            finally:
                state.feta_gain_totals.clear()
    return wrapper


def _forward_wrapper(state, configured_options=None):
    def wrapper(executor, x, timestep, context, transformer_options, **kwargs):
        # Resolve configuration from the model clone whose wrapper ComfyUI
        # preserved. Fall back to runtime options for direct/unit-test callers.
        # A sibling branch therefore cannot inherit whatever another branch
        # most recently wrote into the shared runtime state.
        config = configured_options if configured_options is not None else transformer_options
        state.policy = config.get(POLICY_KEY, state.default_policy or state.policy)
        if FETA_KEY in config:
            state.policy = replace(state.policy, **config[FETA_KEY])
        state.nag = config.get(NAG_KEY)
        # The token refiner can call optimized_attention before the first stamped
        # DiT block. Never let the previous forward's final block index make that
        # call look like block 49 (which can incorrectly activate FETA).
        state.block_index = None
        state.current_sigma = None
        if state.nag is not None or state.policy.feta_window or state.policy.mode == "flex_sliding":
            state.current_sigma = resolve_sigma(transformer_options)
            if state.current_sigma is None and timestep is not None:
                state.current_sigma = float(timestep.flatten()[0]) / 1000
        if state.policy.mode == "dense" and not (nag_scheduled(state, transformer_options) or feta_scheduled(state)):
            # A guidance-only clone outside both windows runs the original
            # backend. No layout preparation, hook rebinding, or sidecars.
            state.bypass_guidance = True
            try:
                return executor(x, timestep, context, transformer_options, **kwargs)
            finally:
                state.bypass_guidance = False
        require_eager_allocations(state.diffusion)
        payload = kwargs.get("minimax_payload") or {}
        layout = payload.get("layout")
        if layout is None:
            from comfy.ldm.minimax.model import PackedLayout
            model = executor.class_obj
            padded_h, padded_w = padded_spatial_shape(x[0].shape[3], x[0].shape[4], model.patch_size)
            layout = PackedLayout(context.shape[1], x[0].shape[2], padded_h, padded_w, x[1].shape[-1],
                                  keyframes=payload.get("keyframes"), refs=payload.get("refs"))
        state.layout = layout
        if state.policy.mode == "flex_sliding":
            state.step_index, state.total_steps = resolve_step(transformer_options, sigma=state.current_sigma)
        # Sol nodes applied downstream replace the block hooks at graph build
        # time. Compose with the live clone's hooks for this forward only.
        replacements = transformer_options.get("patches_replace", {})
        dit = replacements.get("dit", {})
        rebound = {}
        for key, fn in dit.items():
            base = _base_hook(fn)
            if key[0] == "double_block" and (native_sol_patch(base) is not None
                                             or _legacy_sol(base, "_make_stamp.<locals>.stamp")):
                rebound[key] = _BlockStamp(state, key[1], fn)
        if rebound:
            transformer_options = {**transformer_options, "patches_replace": {**replacements, "dit": {**dit, **rebound}}}
        sentinel = object()
        previous_layout = transformer_options.get("h3forge_active_layout", sentinel)
        if layout is not None:
            transformer_options["h3forge_active_layout"] = layout
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            state.block_index = None
            if previous_layout is sentinel:
                transformer_options.pop("h3forge_active_layout", None)
            else:
                transformer_options["h3forge_active_layout"] = previous_layout
    return wrapper


def _context_behaviour_inputs():
    """The context inputs shared by the manual and the timeline node."""
    return {
            "stagger": ("BOOLEAN", {"default": True}),
            "blend": (["pyramid", "overlap-linear", "flat"], {"default": "pyramid"}),
            "segment_seams": (list(SEGMENT_SEAMS), {
                "default": "blend",
                "tooltip": (
                    "Pipe-prompt boundaries. blend: uniform staggered windows each carry the prompt of the "
                    "beat they mostly cover and overlap-blend across the boundary (WanVideoWrapper style); "
                    "a beat shorter than the stride still gets one window of its own. exclusive: every beat "
                    "writes only its own interval, a hard cut at the same latent on every step."
                ),
            }),
            "freenoise": ("BOOLEAN", {
                "default": True,
                "tooltip": "FreeNoise: later video windows start from a seeded shuffle of the first window's "
                           "noise so windows agree in their overlaps. Audio noise is left untouched.",
            }),
    }


def _context_optional_inputs():
    """Optional context behavior inputs kept out of required so saved API graphs stay valid."""
    return {
            "audio_context": (list(AUDIO_CONTEXT_MODES), {
                "default": "auto",
                "tooltip": (
                    "Audio input passed to each window. auto: full clip audio for a single prompt or when any beat "
                    "spans more than one window, so later windows of that prompt hear earlier lines and do not "
                    "repeat them; windowed audio on pipe timelines where every beat fits in a single window, "
                    "bounding cross-beat audio visibility to the window span (adjacent beats still share overlaps). "
                    "window: always slice audio to the window. full: always pass the full clip audio."
                ),
            }),
            "handoff": (list(HANDOFF_MODES), {
                "default": "off",
                "tooltip": "Video overlap owner. Earlier or later selects that window. Lead also gives the "
                           "following window a cleaner view of the earlier window's prediction.",
            }),
            "lead": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                               "tooltip": "Fraction of overlap noise retained in lead mode. Zero feeds the "
                                          "clean estimate. One keeps the original noisy input."}),
    }


def _install_context(model, window_frames, overlap_frames, stagger, blend, segment_seams, freenoise,
                     audio_context="auto", handoff="off", lead=0.5):
    """Validate a context policy and return the model clone carrying its wrappers."""
    diffusion = _require_h3(model)
    if overlap_frames >= window_frames:
        raise ValueError("overlap_frames must be smaller than window_frames")
    if stagger and window_frames - overlap_frames < 3:
        raise ValueError("stagger requires a window stride of at least 3")
    try:
        policy = ContextPolicy(window_frames=window_frames, overlap_frames=overlap_frames,
                               stagger=stagger, blend=blend,
                               segment_seams=segment_seams, freenoise=freenoise,
                               audio_context=audio_context, handoff=handoff, lead=lead)
    except ValueError as exc:
        raise ValueError(f"{LOG} {exc}") from exc
    patched = model.clone()
    base_model = patched.model
    base_extra_conds = patched.get_model_object("extra_conds")
    patched.add_object_patch(
        "extra_conds",
        make_segmented_extra_conds(base_extra_conds, base_model, diffusion),
    )
    patched.add_wrapper_with_key(WrappersMP.DIFFUSION_MODEL, CTX_KEY, make_context_wrapper(policy))
    patched.add_wrapper_with_key(WrappersMP.SAMPLER_SAMPLE, CTX_KEY, make_freenoise_wrapper(policy))
    return patched


class H3ForgeContextWindows:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "window_frames": ("INT", {"default": 25, "min": 2, "max": 512}),
            "overlap_frames": ("INT", {"default": 8, "min": 0, "max": 256}),
            **_context_behaviour_inputs(),
        }, "optional": _context_optional_inputs()}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/context"
    DESCRIPTION = "Synchronized MiniMax-H3 audio/video overlap-add context windows with absolute RoPE preservation."

    def patch(self, model, window_frames, overlap_frames, stagger, blend,
              segment_seams="blend", freenoise=True, audio_context="auto", handoff="off", lead=0.5):
        return (_install_context(model, window_frames, overlap_frames, stagger, blend,
                                 segment_seams, freenoise, audio_context, handoff, lead),)


class H3ForgeTimelineContextWindows:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "width": ("INT", {"default": 1344, "min": 32, "max": 16384, "step": 32}),
            "height": ("INT", {"default": 768, "min": 32, "max": 16384, "step": 32}),
            "duration_seconds": (list(DURATION_CHOICES), {
                "default": DEFAULT_DURATION_SECONDS,
                "tooltip": (
                    "Clip length at 24 fps, snapped up to H3's 17k+5 frame grid, so the clip runs a little "
                    "past the length picked. Every length is planned the same way, so the windows and their "
                    "overlap follow from this and max_window_seconds. For a length that is not on this list, "
                    "allocate it with Empty MiniMax H3 AV Latent and connect that to the latent input, which "
                    "makes this choice moot."
                ),
            }),
            "max_window_seconds": ("FLOAT", {
                "default": TRAINED_MAX_SECONDS, "min": MIN_CAP_SECONDS, "max": 30.0, "step": 0.5,
                "tooltip": (
                    "Longest context window the plan may use, rounded down to the frame grid. The default "
                    "admits 362 frames, the top of H3's trained range. Lower it on a card that runs out of "
                    "memory; the node prints the plan it chose."
                ),
            }),
            **_context_behaviour_inputs(),
        }, "optional": {
            "latent": ("LATENT", {
                "tooltip": (
                    "An existing MiniMax H3 AV latent: from MiniMax H3 Image to Video (I2VA/FL2VA), "
                    "Reference Pipe Timeline Prompt (Ref2VA), or Empty MiniMax H3 AV Latent. When connected, "
                    "the windows are planned from its length and it passes through unchanged; width, height "
                    "and duration_seconds are ignored. Leave unconnected for text-to-video."
                ),
            }),
            **_context_optional_inputs(),
        }}

    RETURN_TYPES = ("MODEL", "LATENT")
    RETURN_NAMES = ("model", "latent")
    FUNCTION = "patch"
    CATEGORY = "model_patches/context"
    DESCRIPTION = (
        "Context windows sized from the clip length: the fewest windows under max_window_seconds, spread "
        "evenly and snapped to the latent cadence, overlap 12% of the cap within 8-16 latents. Allocates the "
        "empty AV latent for text-to-video, or plans from a connected latent (Image to Video, Reference Pipe) "
        "and passes it through. A clip that fits one window runs unwindowed."
    )

    def patch(self, model, width, height, duration_seconds, max_window_seconds, stagger, blend,
              segment_seams="blend", freenoise=True, latent=None, audio_context="auto", handoff="off", lead=0.5):
        _require_h3(model)  # before allocating anything on a wrong model
        try:
            if latent is not None:
                # I2VA / FL2VA / Ref2VA: the prompt node already made the latent and
                # anchored its keyframes or references to this length. Plan from it.
                latent_t = av_latent_length(latent)
                frame_count = frames_for_latents(latent_t)
                plan = plan_windows(latent_t, cap_latents_for_seconds(max_window_seconds))
                source = "connected latent"
            else:
                from comfy_extras.nodes_minimax_h3 import _empty_av_latent

                seconds = float(duration_seconds)  # the choices are whole seconds; the plan is not
                plan = plan_for_seconds(seconds, max_window_seconds)
                frames = frames_for_seconds(seconds)
                latent, frame_count = _empty_av_latent(width, height, frames)
                if frame_count != frames:
                    raise RuntimeError(f"native latent snapped {frames} frames to {frame_count}; plan is stale")
                source = f"{width}x{height} text-to-video latent"
        except ValueError as exc:
            raise ValueError(f"{LOG} {exc}") from exc
        if plan.windowed:
            window, overlap = plan.window, plan.overlap
            summary = f"{plan.count} windows of {window}/{overlap}"
        else:
            # One window covers the clip: nothing to overlap or stagger.
            window, overlap, stagger = plan.latent_t, 0, False
            summary = "unwindowed"
        print(f"{LOG} timeline {source}: {frame_count} frames ({frame_count / 24:.2f}s) -> {plan.latent_t} latents; "
              f"cap {cap_latents_for_seconds(max_window_seconds)} latents -> {summary}", flush=True)
        patched = _install_context(model, window, overlap, stagger, blend, segment_seams, freenoise,
                                   audio_context, handoff, lead)
        return (patched, latent)


class H3ForgePipePrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            },
            "optional": {
                "global_prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "",
                    "tooltip": "Optional anchor repeated inside every independently encoded segment.",
                }),
                "segment_durations": ("STRING", {
                    "default": "",
                    "tooltip": "One positive number per segment, comma-separated. Empty means equal time.",
                }),
                "delimiter": ("STRING", {
                    "default": "|",
                    "tooltip": (
                        "Segment separator. Defaults to | for existing workflows; ||| or %%% "
                        "read more clearly in prompts that carry MiniMax <|...|> tokens. Text "
                        "inside <|...|> is never split whatever you choose."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "conditioning/minimax"
    DESCRIPTION = (
        "Encode delimiter-separated MiniMax-H3 prompts independently at their native lengths. "
        "Each segment owns an output interval on the native video-token grid; the context plan logs "
        "its decoded-frame cuts. Optional segment_durations assigns unequal spans (for example "
        "2,18,40); global_prompt repeats a shared anchor in every encoding. "
        "Escape a literal delimiter with a backslash; "
        "MiniMax's own <|cutoff|>-style tokens are never split."
    )

    def encode(self, clip, prompt, global_prompt="", segment_durations="", delimiter="|"):
        try:
            return (encode_pipe_prompt(clip, prompt, global_prompt, segment_durations, delimiter),)
        except ValueError as exc:
            raise ValueError(f"{LOG} {exc}") from exc


class H3ForgeReferencePipePrompt:
    @classmethod
    def INPUT_TYPES(cls):
        optional = {
            "vae": ("VAE",),
            "audio_vae": ("VAE",),
            "global_prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
            "segment_durations": ("STRING", {"default": "", "tooltip": "Positive relative duration per segment."}),
            "delimiter": ("STRING", {"default": "|"}),
        }
        for _, prefix, kind, count in REFERENCE_INPUTS:
            optional.update({f"{prefix}_{i}": (kind,) for i in range(1, count + 1)})
        return {"required": {
            "clip": ("CLIP",),
            "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
            "width": ("INT", {"default": 1344, "min": 32, "max": 16384, "step": 32}),
            "height": ("INT", {"default": 768, "min": 32, "max": 16384, "step": 32}),
            "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17}),
            "ref_image_size": (["match", "max"], {"default": "match"}),
        }, "optional": optional}

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "LATENT")
    FUNCTION = "encode"
    CATEGORY = "conditioning/minimax"
    DESCRIPTION = (
        "Independent timeline prompts with shared native H3 image, video, and voice references. "
        "Video soundtracks pair by reference number. Connect video VAE for images/videos and "
        "audio VAE for audio. Reference preparation runs once; each text is encoded independently."
    )

    def encode(self, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
               global_prompt="", segment_durations="", delimiter="|", **references):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

        texts = split_pipe_prompt(prompt, delimiter)
        durations = parse_segment_durations(segment_durations, len(texts))
        texts = compose_segment_prompts(texts, global_prompt)
        groups = {}
        for name, prefix, _, count in REFERENCE_INPUTS:
            groups[name] = {f"{prefix}_{i}": references[f"{prefix}_{i}"] for i in range(1, count + 1)
                            if references.get(f"{prefix}_{i}") is not None}
        if (groups["ref_images"] or groups["ref_videos"]) and vae is None:
            raise ValueError("reference images/videos require the video VAE")
        if (groups["ref_audios"] or groups["ref_video_audios"]) and audio_vae is None:
            raise ValueError("voice/soundtrack references require the audio VAE")
        for key in groups["ref_video_audios"]:
            if key.replace("ref_video_audio_", "ref_video_") not in groups["ref_videos"]:
                raise ValueError(f"{key} needs its matching reference video")

        presentation = {}

        def tokenize(text, **kwargs):
            presentation.update(kwargs)
            return clip.tokenize(text, **kwargs)

        # Let native core own resizing, multimodal labels, VAE preparation and
        # target allocation. Capture its prepared Qwen presentation for reuse.
        first, latent = MiniMaxH3ReferenceToVideo.execute(
            clip=SimpleNamespace(tokenize=tokenize, encode_from_tokens_scheduled=clip.encode_from_tokens_scheduled),
            vae=vae, audio_vae=audio_vae, prompt=texts[0], width=width, height=height,
            length=length, ref_image_size=ref_image_size, **groups)
        conditionings = [first]
        shared_refs = first[0][1].get("minimax_refs")
        for text in texts[1:]:
            conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(text, **presentation))
            if shared_refs is not None:
                conditioning = [[c, {**meta, "minimax_refs": shared_refs}] for c, meta in conditioning]
            conditionings.append(conditioning)
        return combine_conditioning_segments(conditionings, durations), latent


class H3ForgeRefPackPipePrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "references": ("BEXPLAINS_REFERENCES",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True}),
                "width": ("INT", {"default": 1344, "min": 64, "max": 16384, "step": CANVAS_MULTIPLE}),
                "height": ("INT", {"default": 768, "min": 64, "max": 16384, "step": CANVAS_MULTIPLE}),
                "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17}),
            },
            "optional": {
                "global_prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": True,
                    "default": "",
                    "tooltip": "Optional anchor repeated inside every independently encoded segment before RefPacks assembly.",
                }),
                "segment_durations": ("STRING", {
                    "default": "",
                    "tooltip": "One positive number per segment, comma-separated. Empty means equal time.",
                }),
                "delimiter": ("STRING", {
                    "default": "|",
                    "tooltip": (
                        "Segment separator. Defaults to | for existing workflows; ||| or %%% "
                        "read more clearly in prompts that carry MiniMax <|...|> tokens. Text "
                        "inside <|...|> is never split whatever you choose."
                    ),
                }),
                "auto_outfit": ("BOOLEAN", {"default": True}),
                "compress_motion": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Off: slice video references to the leading window capped at output length, matching native H3. "
                        "On: present complete source video clips even for shorter outputs."
                    ),
                }),
                "allow_raw_prompt": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "Pass structured 6-section H3 prompts (including dialogue/overall_soundscape and "
                        "non_diegetic_music) verbatim per beat without RefPacks section wrapping."
                    ),
                }),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("positive", "LATENT", "reference_map")
    FUNCTION = "encode"
    CATEGORY = "conditioning/minimax"
    DESCRIPTION = (
        "Independent pipe-delimited timeline prompts against one shared pre-encoded BExplains RefPacks "
        "reference set (images, videos, and audio) with zero VAE calls. Requires ComfyUI-RefPacks and "
        "ComfyUI-MiniMax-H3-RefPacks at execution time. Enable allow_raw_prompt for structured H3 beats "
        "carrying dialogue (overall_soundscape) or score (non_diegetic_music)."
    )

    def encode(
        self,
        clip,
        references,
        prompt,
        width,
        height,
        length,
        global_prompt="",
        segment_durations="",
        delimiter="|",
        auto_outfit=True,
        compress_motion=False,
        allow_raw_prompt=False,
    ):
        try:
            return encode_refpack_pipe_prompt(
                clip=clip,
                references=references,
                prompt=prompt,
                width=width,
                height=height,
                length=length,
                global_prompt=global_prompt,
                segment_durations=segment_durations,
                delimiter=delimiter,
                auto_outfit=auto_outfit,
                compress_motion=compress_motion,
                allow_raw_prompt=allow_raw_prompt,
            )
        except ValueError as exc:
            msg = str(exc)
            raise ValueError(msg if msg.startswith(LOG) else f"{LOG} {msg}") from exc


RENOISE_PLAN = "H3FORGE_RENOISE"
CANVAS_MULTIPLE = 32


class H3ForgeRenoiseWindow:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The existing clip's frames at 24 fps, e.g. from Load Video."}),
            "vae": ("VAE", {"tooltip": "MiniMax H3 video VAE."}),
            "frame_start": ("INT", {"default": 0, "min": -9999, "max": 9999,
                                    "tooltip": "First frame to renoise at full strength. Negative counts from the end."}),
            "frame_end": ("INT", {"default": 48, "min": -9999, "max": 9999,
                                  "tooltip": "Last frame to renoise at full strength (inclusive). Negative counts from the end."}),
            "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": (
                "Multiplier on the sampler's sigma inside the mask: native H3 runs a row with mask value m at "
                "sigma = m * sigma. Leave at 1.0 and set the strength with the sampler's denoise, as in the face "
                "pass; lower it to weaken the masked region against that.")}),
            "ramp_frames": ("INT", {"default": 12, "min": 0, "max": 240, "tooltip": (
                "Frames on each side of the range over which the renoise fades in and out (smoothstep), so the "
                "fixed stretch joins the untouched clip without a seam. 0 is a hard cut.")}),
            "context_frames": ("INT", {"default": 17, "min": 0, "max": 480, "tooltip": (
                "Clean frames kept on each side of the ramp inside the sampled window. They are pinned to the "
                "source and give the model the motion to continue.")}),
            "crop_to_window": ("BOOLEAN", {"default": True, "tooltip": (
                "Sample only the window around the range (aligned to H3's 17-frame cycle) instead of the whole "
                "clip. The stitch pastes it back.")}),
            "mask_grow": ("INT", {"default": 8, "min": 0, "max": 256, "tooltip": "Grow the mask by this many pixels."}),
            "mask_feather": ("INT", {"default": 16, "min": 0, "max": 256,
                                     "tooltip": "Soften the mask edge over this many pixels."}),
        }, "optional": {
            "mask": ("MASK", {"tooltip": (
                "Region to renoise: one static mask, one per clip frame, or one per frame of the range. "
                "Unconnected renoises the whole frame.")}),
            "audio": ("AUDIO", {"tooltip": "The clip's soundtrack. Kept as is unless renoise_audio is on."}),
            "audio_vae": ("VAE", {"tooltip": "MiniMax H3 audio VAE, needed with audio."}),
            "renoise_audio": ("BOOLEAN", {"default": False,
                                          "tooltip": "Also renoise the soundtrack over the range and its ramps."}),
            "inpainted_frames": ("IMAGE", {"tooltip": (
                "Fixed frames (e.g. an inpainted keyframe) pasted over the source through the mask before "
                "encoding, so the renoise starts from the fix. To anchor it as well, connect the same image to "
                "Add Guide for MiniMax H3 with frame_idx from guide_frame_idx (window-relative).")}),
            "inpainted_frame_idx": ("INT", {"default": 0, "min": -9999, "max": 9999,
                                            "tooltip": "Clip frame where the first inpainted frame goes."}),
        }}

    RETURN_TYPES = ("LATENT", RENOISE_PLAN, "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("latent", "plan", "width", "height", "length", "guide_frame_idx")
    FUNCTION = "plan"
    CATEGORY = "latent/minimax"
    DESCRIPTION = (
        "Renoise one region over one stretch of an existing MiniMax H3 clip and keep the rest. Encodes the "
        "window around the frame range into an AV latent whose noise mask is the (grown, feathered) mask times "
        "a ramped interval weight; everything outside is pinned to the source. Feed the latent to a sampler "
        "with conditioning sized by width/height/length, decode, and paste back with Renoise Stitch."
    )

    def plan(self, images, vae, frame_start, frame_end, denoise, ramp_frames, context_frames, crop_to_window,
             mask_grow, mask_feather, mask=None, audio=None, audio_vae=None, renoise_audio=False,
             inpainted_frames=None, inpainted_frame_idx=0):
        import comfy.nested_tensor
        from comfy_extras.nodes_minimax_h3 import _encode_ref_audio, temporal_shape

        source_frames, height, width = images.shape[0], images.shape[1], images.shape[2]
        if height % CANVAS_MULTIPLE or width % CANVAS_MULTIPLE:
            raise ValueError(f"{LOG} frames are {width}x{height}; H3 needs sides that are multiples of 32 "
                             "(its 2x2 latent patches), so scale or crop the clip first")
        if audio is not None and audio_vae is None:
            raise ValueError(f"{LOG} the audio input needs the audio_vae input")
        try:
            cover = first = None
            if inpainted_frames is not None:
                first = inpainted_frame_idx if inpainted_frame_idx >= 0 else source_frames + inpainted_frame_idx
                # The window holds the whole guide clip Add Guide will anchor, so its offset is usable.
                cover = (first, first + renoise.guide_frame_count(inpainted_frames.shape[0]) - 1)
                if cover[0] < 0 or cover[1] >= source_frames:
                    raise ValueError(f"inpainted frames {cover[0]}-{cover[1]} do not fit in the clip's "
                                     f"{source_frames} frames")
            window = renoise.plan_window(source_frames, frame_start, frame_end, ramp_frames, context_frames,
                                         crop_to_window, cover)
            # The splice only feeds the encoder; the stitch pastes onto the untouched clip.
            encoded = images
            guide = window.interval[0]
            if inpainted_frames is not None:
                guide = first
                frames = torch.arange(first, first + inpainted_frames.shape[0])
                region = None if mask is None else renoise.spatial_masks(
                    mask, frames, source_frames, window.interval, height, width, mask_grow, mask_feather)
                encoded = renoise.splice(images, inpainted_frames, first, region)
            spatial = renoise.spatial_masks(mask, renoise.window_indices(window), source_frames, window.interval,
                                            height, width, mask_grow, mask_feather)
        except ValueError as exc:
            raise ValueError(f"{LOG} {exc}") from exc
        blend = renoise.blend_masks(spatial, window)
        video = vae.encode(renoise.window_frames(encoded, window)[..., :3])
        frame_count, latent_t, audio_t = temporal_shape(window.length)
        if frame_count != window.length or video.shape[2] != latent_t:
            raise RuntimeError(f"{LOG} {window.length} frames encoded to {video.shape[2]} latents, expected {latent_t}")
        video_mask = renoise.video_noise_mask(blend, window, denoise).to(video.device)
        if audio is not None:
            encoded, _ = _encode_ref_audio(audio_vae, renoise.audio_slice(audio, window))
            audio_latent = renoise.fit_audio_latent(encoded, audio_t).to(video.device)
            audio_mask = renoise.audio_noise_mask(audio_t, window, denoise, renoise_audio)
        else:
            # Nothing to keep: let the sampler write a soundtrack, and mux the clip's own afterwards.
            audio_latent = torch.zeros(1, 32, 2, audio_t, device=video.device)
            audio_mask = torch.ones(1, 1, 2, audio_t)
        latent = {
            "samples": comfy.nested_tensor.NestedTensor((video, audio_latent)),
            "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask.to(video.device))),
        }
        a, b = window.interval
        touched = int((video_mask.amax(dim=(0, 1, 3, 4)) > 0).sum())
        print(f"{LOG} renoise frames {a}-{b} (ramp {window.ramp}) in window {window.start}-"
              f"{window.start + window.length - 1} ({window.length} frames, {latent_t} latents, "
              f"{touched} renoised); denoise x{denoise:.2f}; audio "
              f"{'renoised' if audio is not None and renoise_audio else 'kept' if audio is not None else 'free'}",
              flush=True)
        plan = {"window": window, "source": images, "blend": blend}
        return (latent, plan, width, height, window.length, guide - window.start)


class H3ForgeRenoiseStitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "plan": (RENOISE_PLAN,),
            "renoised_images": ("IMAGE", {"tooltip": "The decoded window from the sampler."}),
        }, "optional": {
            "source_images": ("IMAGE", {"tooltip": (
                "Clip to paste into instead of the one the plan was made from (same length and size).")}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "blend_mask")
    FUNCTION = "stitch"
    CATEGORY = "latent/minimax"
    DESCRIPTION = (
        "Paste a renoised window back into the full clip through the plan's pixel mask (mask x ramped interval). "
        "Every frame and pixel outside it stays bit-identical to the source. blend_mask is the full-clip paste "
        "weight, for checking the region."
    )

    def stitch(self, plan, renoised_images, source_images=None):
        window, blend = plan["window"], plan["blend"]
        source = plan["source"] if source_images is None else source_images
        if source.shape[0] < window.start + window.valid:
            raise ValueError(f"{LOG} source clip has {source.shape[0]} frames; the plan needs "
                             f"{window.start + window.valid}")
        try:
            images = renoise.stitch(source, window, blend, renoised_images)
        except ValueError as exc:
            raise ValueError(f"{LOG} {exc}") from exc
        full = torch.zeros(source.shape[0], *blend.shape[1:])
        full[window.start:window.start + window.valid] = blend[:window.valid]
        return (images, full)


class H3ForgeBeatRefMods:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "The model line after the Continuum RefMod Bridge."}),
            "mods": ("H3_REF_MODS", {"tooltip": "The same loaded mods the RefMod bridge uses (its 'mods' output)."}),
            "beats": ("STRING", {"default": "", "multiline": True, "tooltip": (
                "Which RefMods each beat of the pipe prompt sees. One group per beat, separated by | or a new "
                "line; names separated by commas. A name matches a loaded mod by its name or file name, in full "
                "or in part. * = every mod, none = no mod. Example: tairn, sgaeyl, lake | tairn, sgaeyl, hall. "
                "Empty = every beat sees every mod.")}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "model_patches/context"
    EXPERIMENTAL = True
    DESCRIPTION = (
        "Gives each beat of a pipe-prompt take its own set of RefMods, so a long take can change location "
        "(or cast) between beats while shared references stay in every beat. Place it on the model line after "
        "the Continuum RefMod Bridge, with the bridge's scramble_seed at -1. Needs H3 Forge context windows; "
        "without them the take sees every mod, as before."
    )

    def patch(self, model, mods, beats):
        spec = parse_beat_refs(beats, mods)
        patched = model.clone()
        opts = patched.model_options.setdefault("transformer_options", {})
        if spec is None:
            opts.pop(BEAT_REFS_KEY, None)
        else:
            opts[BEAT_REFS_KEY] = spec
            print(f"{LOG} per-beat RefMods set: {spec.describe()}", flush=True)
        return (patched,)


class H3ForgeRefX:
    """Load a RefPack set or a RefMod that concept-studio already built, and route it."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "reference": (refx.list_choices(), {"tooltip": (
                "A saved RefPack set (models/refpacks/references) or RefMod (models/refmods) built in the "
                "concept-studio app. RefPacks go to the RefPack Pipe Prompt, RefMods to the Continuum RefMod Bridge.")}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": (
                "RefMod only. 1.0 = full reference, the best in our tests; lower blurs it toward a softened copy.")}),
            "copies": ("INT", {"default": 1, "min": 1, "max": refx.MAX_COPIES, "tooltip": (
                "RefMod only. Repeats the same mod; each copy costs its full tokens in every block. One copy is the default.")}),
        }, "optional": {
            "references": ("BEXPLAINS_REFERENCES", {"tooltip": "RefPack only: sets from other RefX nodes to merge this one into."}),
        }}

    RETURN_TYPES = ("BEXPLAINS_REFERENCES", "H3_REF_MODS", "STRING", "STRING")
    RETURN_NAMES = ("references", "mods", "prompt_hint", "preview")
    FUNCTION = "load"
    CATEGORY = "H3 Forge"
    # Kept so saved graphs load; the MMH3 cockpit's MMH3 • References holds the whole cast.
    DEPRECATED = True
    DESCRIPTION = (
        "Replaced by MMH3 • References in the cockpit. "
        "Picks a reference that was built in the concept-studio app and uses it: a RefPack set fills `references` "
        "(wire it to the RefPack Pipe Prompt), a RefMod fills `mods` (wire it to the Continuum RefMod Bridge). Only "
        "the matching output is filled. RefX does not build or encode anything. Needs ComfyUI-RefPacks (RefPack) or "
        "ComfyUI-MiniMaxH3Mod (RefMod) at run time."
    )

    @classmethod
    def VALIDATE_INPUTS(cls, reference=None, **kwargs):
        try:
            refx.parse_choice(reference)
        except ValueError as exc:
            return str(exc)
        return True

    def load(self, reference, strength=1.0, copies=1, references=None):
        kind, name = refx.parse_choice(reference)
        if kind == "none":
            raise ValueError("Pick a saved RefPack set or RefMod in H3 Forge — RefX.")
        if kind == "refpack":
            loader = refx.require_node("BExplainsLoadRefPacksReferences", "ComfyUI-RefPacks")
            loaded = loader().load(name)[0]
            if references is not None:
                merge = refx.require_node("BExplainsMergeRefPackBundles", "ComfyUI-RefPacks")
                loaded = merge().merge(references, loaded)[0]
            preview = refx.describe_references(loaded)
            print(f"{LOG} RefX loaded RefPack set {name}", flush=True)
            return (loaded, [], "", preview)
        loader = refx.require_node("MiniMaxH3RefModsLoader", "ComfyUI-MiniMaxH3Mod")
        base, hint = loader().load(show_info=False, mod_1=name, strength_1=1.0, copies_1=1)
        mods = refx.with_strength_and_copies(base, strength, copies)
        preview = refx.describe_mods(name, base, strength, copies)
        print(f"{LOG} RefX loaded RefMod {name}", flush=True)
        return (references if references is not None else {"target": "h3", "groups": []}, mods, hint or "", preview)


def _native_node_output(output):
    """The first result of a ComfyUI node, V3 (NodeOutput.args) or V1 (a tuple)."""
    args = getattr(output, "args", None)
    return args[0] if args is not None else output[0]


def apply_sol(model, tau, start_percent, end_percent, min_tokens, extra_tokens, sink_conditioning):
    """ComfyUI's own Sol sparse attention (core BlockSparseAttention, method sol-attn) on the model line."""
    import nodes as comfy_nodes
    sol = comfy_nodes.NODE_CLASS_MAPPINGS.get("BlockSparseAttention")
    if sol is None:
        raise ValueError(f"{LOG} Sol sparse attention needs ComfyUI's BlockSparseAttention node (ComfyUI 0.46 or later).")
    return _native_node_output(sol.execute(
        model, {"selection": "sol-attn", "tau": tau}, start_percent, end_percent, dense_blocks="",
        min_tokens=min_tokens, extra_tokens=extra_tokens, sink_conditioning=sink_conditioning))


class H3ForgeGuidance:
    """Sol sparse attention, FETA and NAG on one node, applied in one fixed order."""

    @classmethod
    def INPUT_TYPES(cls):
        nag = H3ForgeNAG.INPUT_TYPES()["required"]
        feta = H3ForgeAttention.INPUT_TYPES()["required"]
        fraction = {"min": 0.0, "max": 1.0, "step": 0.01}
        return {"required": {
            "model": ("MODEL",),
            "sparse_attention": (["sol-attn", "off"], {"default": "sol-attn", "tooltip": (
                "ComfyUI's Sol block-sparse attention. Renders use it; off is dense attention.")}),
            "sol_tau": ("FLOAT", {"default": 1.3, "min": 0.0, "max": 4.0, "step": 0.05}),
            "sol_start_percent": ("FLOAT", {"default": 0.2, **fraction, "tooltip": "Dense before this share of the steps."}),
            "sol_end_percent": ("FLOAT", {"default": 1.0, **fraction}),
            "sol_min_tokens": ("INT", {"default": 12288, "min": 0, "max": 1 << 20, "step": 512}),
            "sol_extra_tokens": ("INT", {"default": 256, "min": 0, "max": 256, "step": 64}),
            "sol_sink_conditioning": (["exact_kv", "exact_kv_and_rows", "off"], {"default": "exact_kv_and_rows"}),
            "feta": ("BOOLEAN", {"default": True, "tooltip": "Enhance-A-Video on the target video."}),
            "feta_weight_per_frame": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 8.0, "step": 0.01, "tooltip": (
                "Weight = this × the latent frames of the current window (0.25 gives T/4, 21 at T=85), so it holds at "
                "any window length. 0.5 made one takes cut at the end of a context window (new hair, new framing) on two "
                "seeds in a Dec 3 2026 test; 0.25 kept them continuous and still changed the picture. 0 uses "
                "feta_weight instead.")}),
            "feta_weight": ("FLOAT", {**feta["feta_strength"][1], "default": -1.0, "tooltip": (
                "Fixed weight, used only when feta_weight_per_frame is 0. -1 is automatic (T/4).")}),
            "feta_max_gain": ("FLOAT", {**feta["feta_max_gain"][1], "default": 1.3}),
            "feta_first_layer": feta["feta_first_layer"],
            "feta_last_layer": feta["feta_last_layer"],
            "feta_start_percent": ("FLOAT", {"default": 0.0, **fraction}),
            "feta_end_percent": ("FLOAT", {"default": 1.0, **fraction}),
            "nag": ("BOOLEAN", {"default": True, "tooltip": (
                "Negative prompts through NAG (H3 samples at CFG 1, so a negative acts only through it). The "
                "negatives are typed per shot on MMH3 • Shot prompts.")}),
            "nag_mode": nag["mode"],
            "nag_scale": nag["nag_scale"],
            "nag_tau": nag["nag_tau"],
            "nag_alpha": nag["nag_alpha"],
            "nag_sigma_end": nag["nag_sigma_end"],
            "nag_first_block": nag["first_block"],
            "nag_last_block": nag["last_block"],
            "nag_video_strength": nag["video_strength"],
            "nag_audio_strength": nag["audio_strength"],
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "summary")
    FUNCTION = "patch"
    CATEGORY = "model_patches/guidance"
    DESCRIPTION = (
        "Every attention and guidance setting of an H3 render on one node: Sol sparse attention, FETA "
        "(Enhance-A-Video) and NAG (negative prompts), each with its own switch. It replaces a chain of the Sol, FETA "
        "and NAG nodes and applies them in one order. Negatives come from the sampling node (the MMH3 cockpit's "
        "Shot prompts), so there is no negative socket here."
    )

    def patch(self, model, sparse_attention="sol-attn", sol_tau=1.3, sol_start_percent=0.2, sol_end_percent=1.0,
              sol_min_tokens=12288, sol_extra_tokens=256, sol_sink_conditioning="exact_kv_and_rows", feta=True,
              feta_weight_per_frame=0.25, feta_weight=-1.0, feta_max_gain=1.3, feta_first_layer=6, feta_last_layer=42,
              feta_start_percent=0.0, feta_end_percent=1.0, nag=True, nag_mode="lite", nag_scale=3.0, nag_tau=2.5,
              nag_alpha=0.15, nag_sigma_end=0.70, nag_first_block=8, nag_last_block=28, nag_video_strength=1.0,
              nag_audio_strength=0.5):
        _require_h3(model)
        lines = []
        if sparse_attention == "sol-attn":
            model = apply_sol(model, sol_tau, sol_start_percent, sol_end_percent, sol_min_tokens, sol_extra_tokens,
                              sol_sink_conditioning)
            lines.append(f"Sol sparse attention: tau {sol_tau:g}, steps {sol_start_percent:g}-{sol_end_percent:g}.")
        else:
            lines.append("Dense attention.")
        if feta:
            # A per-frame weight overrides the fixed one, which only has to be non-zero to keep FETA on.
            weight = -1.0 if feta_weight_per_frame > 0 else feta_weight
            model = H3ForgeFETA().patch(model, weight, feta_max_gain, feta_first_layer, feta_last_layer,
                                        feta_start_percent, feta_end_percent, feta_weight_per_frame)[0]
            amount = (f"{feta_weight_per_frame:g} × frames" if feta_weight_per_frame > 0
                      else "automatic" if weight < 0 else f"{weight:g}")
            lines.append(f"FETA: weight {amount}, max gain {feta_max_gain:g}, layers {feta_first_layer}-{feta_last_layer}.")
        if nag:
            model = H3ForgeNAG().patch(model, None, nag_mode, nag_scale, nag_tau, nag_alpha, nag_sigma_end,
                                       nag_first_block, nag_last_block, nag_video_strength, nag_audio_strength)[0]
            lines.append(f"NAG ({nag_mode}): scale {nag_scale:g}, alpha {nag_alpha:g}, blocks "
                         f"{nag_first_block}-{nag_last_block}; negatives from the shots.")
        summary = "\n".join(lines)
        return {"ui": {"text": [summary]}, "result": (model, summary)}


NODE_CLASS_MAPPINGS = {
    "H3ForgeGuidance": H3ForgeGuidance,
    "H3ForgeAttention": H3ForgeAttention,
    "H3ForgeFETA": H3ForgeFETA,
    "H3ForgeContextWindows": H3ForgeContextWindows,
    "H3ForgeTimelineContextWindows": H3ForgeTimelineContextWindows,
    "H3ForgePipePrompt": H3ForgePipePrompt,
    "H3ForgeReferencePipePrompt": H3ForgeReferencePipePrompt,
    "H3ForgeRefPackPipePrompt": H3ForgeRefPackPipePrompt,
    "H3ForgeNAG": H3ForgeNAG,
    "H3ForgeBeatRefMods": H3ForgeBeatRefMods,
    "H3ForgeRefX": H3ForgeRefX,
    "H3ForgeRenoiseWindow": H3ForgeRenoiseWindow,
    "H3ForgeRenoiseStitch": H3ForgeRenoiseStitch,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3ForgeGuidance": "H3 Forge — Guidance (Sol, FETA, NAG)",
    "H3ForgeAttention": "H3 Forge — Sliding Attention + FETA",
    "H3ForgeFETA": "H3 Forge — Enhance-A-Video (FETA)",
    "H3ForgeContextWindows": "H3 Forge — Chained A/V Context Windows",
    "H3ForgeTimelineContextWindows": "H3 Forge — Timeline Context Windows",
    "H3ForgePipePrompt": "H3 Forge — Pipe Timeline Prompt",
    "H3ForgeReferencePipePrompt": "H3 Forge — Reference Pipe Timeline Prompt",
    "H3ForgeRefPackPipePrompt": "H3 Forge — RefPack Pipe Timeline Prompt",
    "H3ForgeNAG": "H3 Forge — Normalized Attention Guidance",
    "H3ForgeBeatRefMods": "H3 Forge — RefMods Per Beat",
    "H3ForgeRefX": "H3 Forge — RefX Reference",
    "H3ForgeRenoiseWindow": "H3 Forge — Masked Interval Renoise",
    "H3ForgeRenoiseStitch": "H3 Forge — Renoise Stitch",
}

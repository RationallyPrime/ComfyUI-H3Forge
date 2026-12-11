"""Synchronize native H3 Fun ControlNet with a Forge video window, and give each beat its own control.

Native Fun ControlNet has one control video, one strength and one step range for the whole sampling. A
sampling node that plays several shots as the beats of one take (the MMH3 cockpit) calls ``shot_control`` around
its sampling to lay a take-wide control video into the patches already on the model line and to give each beat
its own strength and step range. A beat is a prompt segment, so the context wrapper's window index names it.
"""
from contextlib import contextmanager
from dataclasses import dataclass

from .nag import PROMPT_WINDOW_KEY

LOG = "[H3Forge]"
PATCH_CLASS = "MiniMaxH3FunControlPatch"
SHOTS_ATTR = "_h3forge_shot_control"


@dataclass(frozen=True)
class BeatControl:
    """One beat's control: a multiplier on the patch's own strength (0 switches the beat off) and an optional
    step range as fractions of the schedule, like the native node's start_percent and end_percent."""
    strength: float = 1.0
    start_percent: float | None = None
    end_percent: float | None = None


@dataclass(frozen=True)
class _Resolved:
    strength: float
    sigma_start: float
    sigma_end: float


def control_patches(model):
    """The native Fun ControlNet patches on a model line, found through the wrappers that core registers."""
    found = {}
    wrappers = getattr(model, "wrappers", None) or {}
    options = (getattr(model, "model_options", None) or {}).get("transformer_options", {}).get("wrappers", {})
    for table in (wrappers, options):
        for by_key in (table.get("diffusion_model") or {}).values():
            for wrapper in by_key:
                patch = getattr(wrapper, "__self__", None)
                if type(patch).__name__ == PATCH_CLASS:
                    found[id(patch)] = patch
    return list(found.values())


@contextmanager
def shot_control(model, video, beats):
    """Run a sampling with ``video`` as the control of every Fun ControlNet on ``model``'s line, and ``beats``
    (one BeatControl per prompt segment, in order) as their per-beat strength and step range.

    ``video`` is a take-wide ComfyUI IMAGE batch ``[frames, height, width, 3]``; the patch fits it to the latent
    as core does. The patches are restored on exit, so the model line can serve the next sampling. Raises
    ValueError when the line carries no Fun ControlNet (the control would silently do nothing)."""
    patches = control_patches(model)
    if not patches:
        raise ValueError(f"{LOG} a shot has a control clip, but no Apply MiniMax H3 Fun ControlNet node is on the "
                         "model line into this node. Add it before this node (any placeholder clip as its "
                         "control_video) or clear the shot's control clip.")
    beats = tuple(beats)
    if not beats:
        raise ValueError(f"{LOG} shot_control needs one BeatControl per prompt segment")
    sampling = model.get_model_object("model_sampling")
    saved = []
    try:
        for patch in patches:
            saved.append((patch, patch.control_video, patch.strength, patch.sigma_start, patch.sigma_end,
                          patch.control_latent, patch.control_latent_shape))
            # A beat at strength 0 gets an empty sigma range, so core skips its control blocks outright.
            resolved = tuple(_Resolved(
                patch.strength * beat.strength,
                float("-inf") if not beat.strength else patch.sigma_start if beat.start_percent is None
                else float(sampling.percent_to_sigma(beat.start_percent)),
                patch.sigma_end if beat.end_percent is None else float(sampling.percent_to_sigma(beat.end_percent)),
            ) for beat in beats)
            patch.control_video = video[..., :3].movedim(-1, 1)
            patch.control_latent = patch.control_latent_shape = None
            patch.control_stream = patch.pristine_stream = None
            setattr(patch, SHOTS_ATTR, resolved)
            if len(resolved) == 1:
                # No context windows on a one-beat sampling, so nothing else picks the beat.
                patch.strength, patch.sigma_start, patch.sigma_end = (
                    resolved[0].strength, resolved[0].sigma_start, resolved[0].sigma_end)
        yield
    finally:
        for patch, control_video, strength, sigma_start, sigma_end, latent, shape in saved:
            patch.control_video, patch.strength = control_video, strength
            patch.sigma_start, patch.sigma_end = sigma_start, sigma_end
            patch.control_latent, patch.control_latent_shape = latent, shape
            patch.control_stream = patch.pristine_stream = None
            patch.__dict__.pop(SHOTS_ATTR, None)


@contextmanager
def control_window(executor, full_shape, video_range, timestep, options):
    """Keep the native cache in full-clip coordinates between local forwards.

    Core exposes its controls as bound DIFFUSION_MODEL wrappers. Looking through
    the executor's complete wrapper list works with controls before or after
    Forge; a matching local cache prevents core from re-encoding a VAE-invalid
    fragment or replaying the first control clip at every window.
    """
    patches = {id(p): p for w in getattr(executor, "wrappers", ())
               if type(p := getattr(w, "__self__", None)).__name__ == "MiniMaxH3FunControlPatch"}
    if not patches:
        yield
        return
    sigmas = options.get("sigmas")
    sigma = float(sigmas[0]) if sigmas is not None else float(timestep.flatten()[0]) / 1000
    window = options.get(PROMPT_WINDOW_KEY)
    saved = []
    try:
        for patch in patches.values():
            beats = getattr(patch, SHOTS_ATTR, None)
            if beats is not None:
                # This window's beat decides how strongly, and over which steps, control acts in it. The
                # native wrapper may already have run (controls outside Forge), so set the switch here too.
                beat = beats[min(window[0] if window else 0, len(beats) - 1)]
                saved.append((patch, patch.strength, patch.sigma_start, patch.sigma_end, patch.active))
                patch.strength, patch.sigma_start, patch.sigma_end = beat.strength, beat.sigma_start, beat.sigma_end
                patch.active = patch.sigma_end <= sigma <= patch.sigma_start
            if not patch.sigma_end <= sigma <= patch.sigma_start or (beats is not None and not patch.active):
                continue
            patch.prepare_control_latent(full_shape)
            saved.append((patch, patch.control_latent, patch.control_latent_shape))
            v0, v1 = video_range
            patch.control_latent = patch.control_latent[:, :, v0:v1]
            patch.control_latent_shape = (*full_shape[:2], v1 - v0, *full_shape[3:])
            patch.control_stream = patch.pristine_stream = None
        yield
    finally:
        for entry in reversed(saved):
            patch = entry[0]
            if len(entry) == 5:
                patch.strength, patch.sigma_start, patch.sigma_end, patch.active = entry[1:]
                continue
            patch.control_latent, patch.control_latent_shape = entry[1:]
            patch.control_stream = patch.pristine_stream = None

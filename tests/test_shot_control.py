from types import SimpleNamespace
from typing import Callable

import pytest
import torch

from core_source import definitions
from h3forge.context import ContextPolicy, make_context_wrapper
from h3forge.control import BeatControl, shot_control
from test_audit_repairs import _context_inputs


def _patch():
    cls = definitions("comfy_extras/nodes_minimax_h3.py", ["MiniMaxH3FunControlPatch"],
                      {"torch": torch})["MiniMaxH3FunControlPatch"]
    patch = cls(None, None, torch.zeros(1, 3, 4, 4), None, None, 2., 0.9, 0.1)

    def prepare(shape):
        shape = tuple(shape)
        if patch.control_latent is not None and patch.control_latent_shape == shape:
            return
        patch.control_latent = torch.arange(shape[2]).view(1, 1, -1, 1, 1).expand(shape)
        patch.control_latent_shape = shape
    patch.prepare_control_latent = prepare
    return patch


def _model(patch):
    sampling = SimpleNamespace(percent_to_sigma=lambda percent: 1.0 - percent)
    return SimpleNamespace(wrappers={"diffusion_model": {None: [patch.diffusion_model_wrapper]}},
                           model_options={}, get_model_object=lambda name: sampling)


def _run(patch, beats, control_first, video=None):
    executor = definitions("comfy/patcher_extension.py", ["WrapperExecutor"],
                           {"Callable": Callable})["WrapperExecutor"]
    x, context, payload = _context_inputs(67, text_lengths=(3, 3))
    payload["h3forge_prompt_segment_durations"] = (1, 1)
    seen = []

    def forward(local_x, timestep, text, options, **kwargs):
        seen.append((options["h3forge_prompt_window"][0], patch.strength, patch.active, patch.sigma_start,
                     patch.control_video.shape))
        return local_x

    window = make_context_wrapper(ContextPolicy(40, 8, False, "pyramid"))
    wrappers = [patch.diffusion_model_wrapper, window] if control_first else [window, patch.diffusion_model_wrapper]
    video = torch.ones(7, 4, 4, 3) if video is None else video
    with shot_control(_model(patch), video, beats):
        executor.new_class_executor(forward, SimpleNamespace(patch_size=(1, 2, 2)), wrappers).execute(
            x, torch.tensor([500.]), context, {"sigmas": torch.tensor([.5])}, minimax_payload=payload)
    return seen


@pytest.mark.parametrize("control_first", [True, False])
def test_each_window_gets_its_own_beats_control(control_first):
    patch = _patch()
    seen = _run(patch, [BeatControl(0.5), BeatControl(0.0)], control_first)
    assert {index for index, *_ in seen} == {0, 1}
    for index, strength, active, _, shape in seen:
        assert shape == (7, 3, 4, 4)  # the take's control video replaced the placeholder
        # Beat 1 runs at half the patch's strength of 2; beat 2 is switched off.
        assert (strength, active) == ((1.0, True) if index == 0 else (0.0, False))


@pytest.mark.parametrize("control_first", [True, False])
def test_step_range_is_per_beat_and_everything_is_restored(control_first):
    patch = _patch()
    original = (patch.control_video, patch.strength, patch.sigma_start, patch.sigma_end)
    # The test model maps percent to sigma as 1 - percent and the sampling runs at sigma 0.5:
    # beat 1's steps (0 to 30%) are over, beat 2's (40 to 80%) are running.
    seen = _run(patch, [BeatControl(1.0, 0.0, 0.3), BeatControl(1.0, 0.4, 0.8)], control_first)
    assert {index: active for index, _, active, _, _ in seen} == {0: False, 1: True}
    assert (patch.control_video, patch.strength, patch.sigma_start, patch.sigma_end) == original
    assert not hasattr(patch, "_h3forge_shot_control")


def test_a_one_beat_sampling_uses_that_beats_settings():
    patch = _patch()
    with shot_control(_model(patch), torch.ones(5, 4, 4, 3), [BeatControl(0.25, 0.0, 0.5)]):
        assert (patch.strength, patch.sigma_start, patch.sigma_end) == (0.5, 1.0, 0.5)
    assert (patch.strength, patch.sigma_start, patch.sigma_end) == (2., 0.9, 0.1)


def test_a_model_line_without_control_is_an_error():
    model = SimpleNamespace(wrappers={}, model_options={})
    with pytest.raises(ValueError, match="Fun ControlNet"):
        with shot_control(model, torch.zeros(5, 4, 4, 3), [BeatControl()]):
            pass

import importlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch


def _import_nodes(monkeypatch):
    comfy = types.ModuleType("comfy")
    patcher_extension = types.ModuleType("comfy.patcher_extension")

    class WrappersMP:
        OUTER_SAMPLE = "outer"
        DIFFUSION_MODEL = "diffusion"
        SAMPLER_SAMPLE = "sampler_sample"

    patcher_extension.WrappersMP = WrappersMP
    comfy.patcher_extension = patcher_extension
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.patcher_extension", patcher_extension)
    return importlib.import_module("h3forge.nodes")


class FakePatcher:
    def __init__(self):
        self.model_options = {}
        self.wrappers = []
        self.replacements = {}
        self.model = None

    def clone(self):
        clone = FakePatcher()
        # Mirrors ComfyUI's ModelPatcher.clone: model_options are deep-copied
        # (functions survive as themselves), patches are carried over.
        def copy_options(value):
            if isinstance(value, dict):
                return {k: copy_options(v) for k, v in value.items()}
            if isinstance(value, list):
                return [copy_options(v) for v in value]
            return value
        clone.model_options = copy_options(self.model_options)
        clone.wrappers = list(self.wrappers)
        clone.replacements = dict(self.replacements)
        clone.model = self.model
        return clone

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.wrappers.append((kind, key, wrapper))

    def remove_wrappers_with_key(self, kind, key):
        self.wrappers = [entry for entry in self.wrappers if entry[:2] != (kind, key)]

    def set_model_patch_replace(self, fn, *keys):
        self.replacements[keys] = fn
        name, block, index = keys
        opts = self.model_options.setdefault("transformer_options", {}).copy()
        opts["patches_replace"] = opts.get("patches_replace", {}).copy()
        opts["patches_replace"][name] = opts["patches_replace"].get(name, {}).copy()
        opts["patches_replace"][name][(block, index)] = fn
        self.model_options["transformer_options"] = opts


def test_h3forge_nodes_share_one_runtime_regardless_of_order(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    diffusion = SimpleNamespace(blocks=[object(), object(), object()])
    base = FakePatcher()

    first, first_opts = nodes._acquire_runtime(base, diffusion)
    second, second_opts = nodes._acquire_runtime(first, diffusion)
    state_a = first_opts[nodes.STATE_GETTER]()
    state_b = second_opts[nodes.STATE_GETTER]()
    assert state_a is state_b
    assert state_a.blocks is diffusion.blocks
    assert state_a.default_policy is not None
    # Machinery is installed exactly once; the second clone inherits it.
    assert len(first.replacements) == 3
    assert len(second.replacements) == 3
    assert len(second.wrappers) == 2
    assert (second.model_options["transformer_options"]["optimized_attention_override"]
            is first.model_options["transformer_options"]["optimized_attention_override"])
    # The upstream model remains unpatched.
    assert base.model_options == {}


def test_context_node_exposes_core_parity_defaults(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    inputs = nodes.H3ForgeContextWindows.INPUT_TYPES()
    required = inputs["required"]
    optional = inputs["optional"]
    assert required["overlap_frames"][1]["default"] == 8
    assert required["blend"][0] == ["pyramid", "overlap-linear", "flat"]
    assert required["blend"][1]["default"] == "pyramid"
    assert required["segment_seams"][0] == ["blend", "exclusive"]
    assert required["segment_seams"][1]["default"] == "blend"
    assert required["freenoise"][1]["default"] is True
    assert "audio_context" not in required  # optional so saved API graphs without it stay valid
    assert optional["audio_context"][0] == ["auto", "window", "full"]
    assert optional["audio_context"][1]["default"] == "auto"
    timeline_optional = nodes.H3ForgeTimelineContextWindows.INPUT_TYPES()["optional"]
    assert timeline_optional["audio_context"][0] == ["auto", "window", "full"]
    assert timeline_optional["audio_context"][1]["default"] == "auto"
    for inputs in (optional, timeline_optional):
        assert inputs["handoff"][0] == ["off", "earlier", "later", "lead"]
        assert inputs["handoff"][1]["default"] == "off"
        kind, bounds = inputs["lead"]
        assert (kind, bounds["default"], bounds["min"], bounds["max"]) == ("FLOAT", .5, 0., 1.)


def test_context_node_installs_freenoise_sampler_wrapper_and_rejects_bad_seams(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    monkeypatch.setattr(nodes, "_require_h3", lambda model: object())

    class MinimalPatcher:
        model = object()

        def __init__(self):
            self.wrappers = []

        def clone(self):
            return self

        def get_model_object(self, name):
            return lambda **kwargs: {}

        def add_object_patch(self, name, value):
            pass

        def add_wrapper_with_key(self, kind, key, wrapper):
            self.wrappers.append((kind, key))

    policies = []
    monkeypatch.setattr(nodes, "make_context_wrapper", lambda policy: policies.append(policy))
    patched, = nodes.H3ForgeContextWindows().patch(MinimalPatcher(), 25, 8, True, "pyramid", handoff="later", lead=.25)
    assert (policies[0].handoff, policies[0].lead) == ("later", .25)
    assert ("sampler_sample", nodes.CTX_KEY) in patched.wrappers
    assert ("diffusion", nodes.CTX_KEY) in patched.wrappers
    with pytest.raises(ValueError, match="segment_seams"):
        nodes.H3ForgeContextWindows().patch(MinimalPatcher(), 25, 8, True, "pyramid", segment_seams="soft")
    for invalid in ({"handoff": "bad"}, {"lead": -.01}, {"lead": 1.01}):
        with pytest.raises(ValueError, match=next(iter(invalid))):
            nodes.H3ForgeContextWindows().patch(MinimalPatcher(), 25, 8, True, "pyramid", **invalid)
    with pytest.raises(ValueError, match="audio_context"):
        nodes.H3ForgeContextWindows().patch(MinimalPatcher(), 25, 8, True, "pyramid", audio_context="bad")


@pytest.mark.parametrize("stride", [1, 2])
def test_context_node_rejects_too_small_a_stride_for_stagger(monkeypatch, stride):
    nodes = _import_nodes(monkeypatch)
    monkeypatch.setattr(nodes, "_require_h3", lambda model: object())
    with pytest.raises(ValueError, match="stride of at least 3"):
        nodes.H3ForgeContextWindows().patch(
            object(), 25, 25 - stride, True, "pyramid",
        )


def test_context_node_allows_small_stride_when_stagger_is_off(monkeypatch):
    nodes = _import_nodes(monkeypatch)

    class MinimalPatcher:
        model = object()

        def clone(self):
            return self

        @staticmethod
        def get_model_object(name):
            assert name == "extra_conds"
            return lambda **kwargs: kwargs

        @staticmethod
        def add_object_patch(name, value):
            assert name == "extra_conds"
            assert callable(value)

        @staticmethod
        def add_wrapper_with_key(kind, key, wrapper):
            assert kind in ("diffusion", "sampler_sample")
            assert key == nodes.CTX_KEY
            assert callable(wrapper)

    monkeypatch.setattr(nodes, "_require_h3", lambda model: object())
    model = MinimalPatcher()
    assert nodes.H3ForgeContextWindows().patch(
        model, 25, 23, False, "pyramid",
    ) == (model,)
    assert nodes.H3ForgeContextWindows().patch(
        model, 25, 22, True, "pyramid",
    ) == (model,)


def test_nag_and_attention_configs_stay_per_branch(monkeypatch):
    nodes = _import_nodes(monkeypatch)

    class MiniMaxH3Model:
        def __init__(self):
            self.blocks = [object()] * 4

    model = FakePatcher()
    model.model = SimpleNamespace(diffusion_model=MiniMaxH3Model())

    negative = [[torch.zeros(1, 5, 8), {}]]
    (nag_only,) = nodes.H3ForgeNAG().patch(
        model, negative, "lite", 3.0, 2.5, 0.15, 0.70, 8, 28, 1.0, 0.5, False)
    (with_both,) = nodes.H3ForgeAttention().patch(
        nag_only, "flex_sliding", 40.0, 8.0, 40, 2, 0.15, False, 2.0, 1.15, 6, 42, False)

    nag_opts = nag_only.model_options["transformer_options"]
    both_opts = with_both.model_options["transformer_options"]
    state = nag_opts[nodes.STATE_GETTER]()
    assert state is both_opts[nodes.STATE_GETTER]()
    # Configuration is per model clone: applying the attention node downstream
    # must not leak a policy back into the NAG-only branch's options.
    assert nodes.POLICY_KEY not in nag_opts
    assert both_opts[nodes.POLICY_KEY].mode == "flex_sliding"
    assert nag_opts[nodes.NAG_KEY].scale == 3.0
    assert both_opts[nodes.NAG_KEY].scale == 3.0


def test_forward_wrapper_resolves_config_from_the_sampled_clone(monkeypatch):
    nodes = _import_nodes(monkeypatch)

    class MiniMaxH3Model:
        def __init__(self):
            self.blocks = [object()] * 4

    model = FakePatcher()
    model.model = SimpleNamespace(diffusion_model=MiniMaxH3Model())

    negative = [[torch.zeros(1, 5, 8), {}]]
    (nag_only,) = nodes.H3ForgeNAG().patch(
        model, negative, "lite", 3.0, 2.5, 0.15, 0.70, 8, 28, 1.0, 0.5, False)
    (with_both,) = nodes.H3ForgeAttention().patch(
        nag_only, "flex_sliding", 40.0, 8.0, 40, 2, 0.15, False, 2.0, 1.15, 6, 42, False)
    nag_opts = nag_only.model_options["transformer_options"]
    both_opts = with_both.model_options["transformer_options"]
    state = nag_opts[nodes.STATE_GETTER]()

    wrapper = nodes._forward_wrapper(state)
    layout = object()

    def executor(x, timestep, context, transformer_options, **kwargs):
        return (state.policy.mode, state.nag is not None)

    def run(options):
        return wrapper(executor, [None, None], None, None, dict(options),
                       minimax_payload={"layout": layout})

    assert run(both_opts) == ("flex_sliding", True)
    # The NAG-only branch runs with the dense default policy, not with a policy
    # a sibling node applied elsewhere.
    assert run(nag_opts) == ("dense", True)
    # A clone whose options carry no NAG key (e.g. the NAG node was bypassed and
    # ComfyUI reused a cached upstream output) must not inherit stale NAG state.
    plain = {key: value for key, value in both_opts.items() if key != nodes.NAG_KEY}
    assert run(plain) == ("flex_sliding", False)


def test_bound_forward_wrapper_survives_runtime_option_reconstruction(monkeypatch):
    nodes = _import_nodes(monkeypatch)

    class MiniMaxH3Model:
        def __init__(self):
            self.blocks = [object()] * 4

    model = FakePatcher()
    model.model = SimpleNamespace(diffusion_model=MiniMaxH3Model())

    negative = [[torch.zeros(1, 5, 8), {}]]
    (nag_only,) = nodes.H3ForgeNAG().patch(
        model, negative, "lite", 3.0, 2.5, 0.15, 0.70, 8, 28, 1.0, 0.5, False)
    (with_both,) = nodes.H3ForgeAttention().patch(
        nag_only, "flex_sliding", 40.0, 8.0, 40, 2, 0.15,
        False, 2.0, 1.15, 6, 42, False)

    state = with_both.model_options["transformer_options"][nodes.STATE_GETTER]()
    layout = object()

    def run(patcher):
        wrappers = [
            wrapper for kind, key, wrapper in patcher.wrappers
            if kind == "diffusion" and key == nodes.ATTN_KEY
        ]
        assert len(wrappers) == 1

        def executor(x, timestep, context, transformer_options, **kwargs):
            return state.policy.mode, state.nag is not None

        # Mirrors ComfyUI's conditioned runtime path: machinery such as the
        # wrapper survives, while arbitrary H3Forge config keys may be absent.
        return wrappers[0](
            executor,
            [None, None],
            None,
            None,
            {},
            minimax_payload={"layout": layout},
        )

    assert run(with_both) == ("flex_sliding", True)
    assert run(nag_only) == ("dense", True)


def test_reference_pipe_node_prepares_native_refs_once(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    core = types.ModuleType("comfy_extras.nodes_minimax_h3")
    calls, texts = [], []
    shared = [{"kind": "image", "latent": torch.ones(1)}]

    class Clip:
        def tokenize(self, text, **kwargs):
            texts.append((text, kwargs))
            return text

        def encode_from_tokens_scheduled(self, text):
            count = len(text.split())
            return [[torch.ones(1, count, 3), {"minimax_token_tags": torch.ones(count, dtype=torch.long)}]]

    class MiniMaxH3ReferenceToVideo:
        @classmethod
        def execute(cls, **kwargs):
            calls.append(kwargs)
            tokens = kwargs["clip"].tokenize(kwargs["prompt"], minimax_ref_items=["prepared image and voice"])
            conditioning = kwargs["clip"].encode_from_tokens_scheduled(tokens)
            conditioning[0][1]["minimax_refs"] = shared
            return conditioning, {"samples": "native-latent"}

    core.MiniMaxH3ReferenceToVideo = MiniMaxH3ReferenceToVideo
    monkeypatch.setitem(sys.modules, "comfy_extras", types.ModuleType("comfy_extras"))
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", core)
    image, voice, video = object(), object(), object()
    conditioning, latent = nodes.H3ForgeReferencePipePrompt().encode(
        clip=Clip(), vae=object(), audio_vae=object(), ref_image_1=image,
        ref_audio_1=voice, ref_video_2=video, ref_video_audio_2=voice,
        prompt="short segment | a deliberately longer segment", width=864, height=480, length=124,
        global_prompt="same woman and red coat", segment_durations="2,8")
    assert len(calls) == 1
    assert calls[0]["ref_images"] == {"ref_image_1": image}
    assert calls[0]["ref_audios"] == {"ref_audio_1": voice}
    assert calls[0]["ref_videos"] == {"ref_video_2": video}
    assert calls[0]["ref_video_audios"] == {"ref_video_audio_2": voice}
    assert [text for text, _ in texts] == ["same woman and red coat\n\nshort segment",
                                           "same woman and red coat\n\na deliberately longer segment"]
    assert texts[0][1] == texts[1][1]
    assert conditioning[0][1]["minimax_refs"] is shared
    assert conditioning[0][1]["h3forge_prompt_segment_durations"] == (2, 8)
    assert latent == {"samples": "native-latent"}


@pytest.mark.parametrize("seconds,windows,window,overlap,latents", [
    (20, 2, 80, 13, 142), (5, 1, 37, 0, 37), (35, 3, 95, 13, 252), (45, 4, 95, 13, 322), (20.0, 2, 80, 13, 142),
])
def test_timeline_node_allocates_the_latent_and_sizes_the_windows(monkeypatch, capsys, seconds, windows, window,
                                                                  overlap, latents):
    nodes = _import_nodes(monkeypatch)
    monkeypatch.setattr(nodes, "_require_h3", lambda model: object())
    core = types.ModuleType("comfy_extras.nodes_minimax_h3")
    allocations = []

    def _empty_av_latent(width, height, length):
        frames = length
        while frames % 17 != 5:
            frames += 1
        allocations.append((width, height, length, frames))
        return {"samples": f"latent-{frames}"}, frames

    core._empty_av_latent = _empty_av_latent
    monkeypatch.setitem(sys.modules, "comfy_extras", types.ModuleType("comfy_extras"))
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", core)
    policies = []
    monkeypatch.setattr(nodes, "make_context_wrapper", lambda policy: policies.append(policy) or "ctx")
    monkeypatch.setattr(nodes, "make_freenoise_wrapper", lambda policy: "noise")

    class MinimalPatcher:
        model = object()

        def __init__(self):
            self.wrappers = []

        def clone(self):
            return self

        def get_model_object(self, name):
            return lambda **kwargs: {}

        def add_object_patch(self, name, value):
            pass

        def add_wrapper_with_key(self, kind, key, wrapper):
            self.wrappers.append((kind, key, wrapper))

    patched, latent = nodes.H3ForgeTimelineContextWindows().patch(
        MinimalPatcher(), 1344, 768, seconds, 15.5, True, "pyramid")
    required = nodes.H3ForgeTimelineContextWindows.INPUT_TYPES()["required"]
    assert required["max_window_seconds"][1]["min"] == 2.5
    # The duration is picked from every multiple of five up to a minute, not typed.
    assert required["duration_seconds"][0] == list(range(5, 61, 5))
    assert required["duration_seconds"][1]["default"] in required["duration_seconds"][0]
    frames = allocations[0][3]
    assert allocations == [(1344, 768, frames, frames)]
    assert latent == {"samples": f"latent-{frames}"}
    assert (frames - 5) // 17 * 5 + 2 == latents
    policy, = policies
    assert (policy.window_frames, policy.overlap_frames) == (window, overlap)
    assert policy.stagger == (windows > 1)
    assert ("sampler_sample", nodes.CTX_KEY, "noise") in patched.wrappers
    log = capsys.readouterr().out
    assert f"-> {latents} latents" in log
    assert (f"{windows} windows of {window}/{overlap}" in log) if windows > 1 else ("unwindowed" in log)

    # A wrong model is rejected before any latent is allocated.
    monkeypatch.setattr(nodes, "_require_h3", lambda model: (_ for _ in ()).throw(ValueError("not H3")))
    allocations.clear()
    with pytest.raises(ValueError, match="not H3"):
        nodes.H3ForgeTimelineContextWindows().patch(MinimalPatcher(), 1344, 768, seconds, 15.5, True, "pyramid")
    assert allocations == []


def test_timeline_node_plans_from_a_connected_latent_and_passes_it_through(monkeypatch, capsys):
    from types import SimpleNamespace as NS
    nodes = _import_nodes(monkeypatch)
    monkeypatch.setattr(nodes, "_require_h3", lambda model: object())
    # No comfy_extras stub: a connected latent must not touch the native allocator at all.
    monkeypatch.delitem(sys.modules, "comfy_extras.nodes_minimax_h3", raising=False)
    policies = []
    monkeypatch.setattr(nodes, "make_context_wrapper", lambda policy: policies.append(policy) or "ctx")
    monkeypatch.setattr(nodes, "make_freenoise_wrapper", lambda policy: "noise")

    class MinimalPatcher:
        model = object()
        wrappers = []

        def clone(self):
            return self

        def get_model_object(self, name):
            return lambda **kwargs: {}

        def add_object_patch(self, name, value):
            pass

        def add_wrapper_with_key(self, kind, key, wrapper):
            pass

    # 142 video latents (481 frames, 20.04 s) as an Image to Video node would allocate them.
    video, audio = torch.zeros(1, 24, 142, 48, 84), torch.zeros(1, 32, 2, 802)
    supplied = {"samples": NS(tensors=[video, audio], is_nested=True)}
    _patched, latent = nodes.H3ForgeTimelineContextWindows().patch(
        MinimalPatcher(), 32, 32, 3.0, 15.5, True, "pyramid", latent=supplied, audio_context="window", handoff="lead", lead=.75)
    assert latent is supplied  # passed through untouched, keyframe anchors stay valid
    policy, = policies
    assert (policy.window_frames, policy.overlap_frames, policy.stagger) == (80, 13, True)
    assert (policy.audio_context, policy.handoff, policy.lead) == ("window", "lead", .75)
    log = capsys.readouterr().out
    assert "connected latent: 481 frames" in log and "2 windows of 80/13" in log

    with pytest.raises(ValueError, match="AV latent"):
        nodes.H3ForgeTimelineContextWindows().patch(
            MinimalPatcher(), 32, 32, 3.0, 15.5, True, "pyramid", latent={"samples": torch.zeros(1, 24, 142, 4, 4)})


def test_nag_takes_one_negative_per_prompt_segment(monkeypatch):
    nodes = _import_nodes(monkeypatch)

    class MiniMaxH3Model:
        def __init__(self):
            self.blocks = [object()] * 4

    model = FakePatcher()
    model.model = SimpleNamespace(diffusion_model=MiniMaxH3Model())
    knobs = ("lite", 3.0, 2.5, 0.15, 0.70, 8, 28, 1.0, 0.5, False)
    a, b, c = (torch.full((1, 5, 8), float(n)) for n in range(3))

    def patch(off):
        negative = [[a, {"h3forge_prompt_segments": (a, b, c), "h3forge_nag_off": off}]]
        return nodes.H3ForgeNAG().patch(model, negative, *knobs)[0]

    config = patch((1,)).model_options["transformer_options"][nodes.NAG_KEY]
    assert config.segments[0] is a and config.segments[1] is None and config.segments[2] is c
    # Nothing to guide with: no negative at all, or every segment switched off.
    assert patch((0, 1, 2)) is model

    later = nodes.nag_from_segment(patch(()), 2)
    assert later.model_options["transformer_options"][nodes.NAG_KEY].first_segment == 2
    assert nodes.nag_from_segment(model, 2) is model
    plain = nodes.H3ForgeNAG().patch(model, [[a, {}]], *knobs)[0]
    assert nodes.nag_from_segment(plain, 2) is plain


def test_a_sampling_node_can_supply_the_negatives_to_the_nag_settings(monkeypatch):
    nodes = _import_nodes(monkeypatch)

    class MiniMaxH3Model:
        def __init__(self):
            self.blocks = [object()] * 4

    model = FakePatcher()
    model.model = SimpleNamespace(diffusion_model=MiniMaxH3Model())
    a, b, wired = (torch.full((1, 5, 8), float(n)) for n in range(3))

    # No negative connected: the node holds its settings and guides nothing by itself.
    (settings,) = nodes.H3ForgeNAG().patch(model, nag_scale=4.5)
    held = nodes.nag_settings(settings)
    assert held.negative_context is None and held.scale == 4.5
    state = SimpleNamespace(nag=held, current_sigma=1.0)
    assert not nodes.nag_scheduled(state)

    both = nodes.nag_settings(nodes.nag_with_negatives(settings, [a, None, b]))
    assert both.scale == 4.5 and both.negative_context is a
    assert both.segments[0] is a and both.segments[1] is None and both.segments[2] is b
    assert nodes.nag_scheduled(SimpleNamespace(nag=both, current_sigma=1.0))
    # The settings node itself is untouched, so the next take starts clean.
    assert nodes.nag_settings(settings).negative_context is None

    one = nodes.nag_settings(nodes.nag_with_negatives(settings, [b]))
    assert one.negative_context is b and one.segments == ()
    none = nodes.nag_settings(nodes.nag_with_negatives(settings, [None]))
    assert none.negative_context is None

    # A negative wired into the node covers the segments the caller leaves empty.
    (with_own,) = nodes.H3ForgeNAG().patch(model, [[wired, {}]])
    mixed = nodes.nag_settings(nodes.nag_with_negatives(with_own, [a, None]))
    assert mixed.segments[0] is a and mixed.segments[1] is wired

    with pytest.raises(ValueError, match="no H3 Forge NAG node"):
        nodes.nag_with_negatives(model, [a])

import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace, ModuleType

import pytest
import torch

import h3forge.attention as att
import h3forge.nag as nag
import h3forge.sol as sol
from fake_minimax import PackedLayout
from h3forge.layout import target_segments
from h3forge.state import AttentionPolicy, RuntimeState, sigma_window
from test_nodes import FakePatcher, _import_nodes
from test_nag import _make_state


def state_for(mode="lite", frames=5):
    state = RuntimeState(AttentionPolicy(first_dense_layers=0, first_dense_fraction=0,
                                         feta_enabled=True, feta_first_layer=0, feta_last_layer=49,
                                         feta_strength=4, feta_max_gain=1.3))
    state.layout = PackedLayout(3, frames, 4, 4, 3, refs=[{"kind": "audio", "ref_audio_t": 2}])
    state.block_index = 1
    state.current_sigma = .8
    state.nag = nag.NAGConfig(torch.ones(1, 5, 16), mode=mode, first_block=0, audio_strength=0)
    return state


def forbidden(*args, **kwargs):
    raise AssertionError("unexpected dense dispatch or inactive guidance computation")


@pytest.mark.parametrize("flat", [False, True])
@pytest.mark.parametrize("mode", ["lite", "faithful_selective"])
def test_flex_features_compose_and_keep_nonvideo_rows(monkeypatch, mode, flat):
    state = state_for(mode)
    torch.manual_seed(16)
    q, k, v = torch.randn(3, 1, 2, state.layout.seq_len, 8, dtype=torch.bfloat16)
    kn, vn = torch.randn(2, 1, 2, 5, 8, dtype=q.dtype)
    calls = []
    def sparse(st, qs, ks, vs, negative_text_len=None):
        calls.append((qs.shape[2], ks.shape[2], negative_text_len))
        # A sparse synthetic kernel: each row sees its own value and the text sink.
        text = negative_text_len or 3
        return vs[:, :, (torch.arange(qs.shape[2]) + text - 3).clamp_min(0)] + vs[:, :, :text].mean(2, keepdim=True)
    monkeypatch.setattr(att, "_run_flex", sparse)
    monkeypatch.setattr(nag, "negative_text_kv", lambda *a, **kw: (kn, vn))
    run = att.make_attention_override(state)
    opts = dict(skip_reshape=True, skip_output_reshape=not flat)
    results = {}
    cfg = state.nag
    for do_nag, do_feta in ((False, False), (True, False), (False, True), (True, True)):
        state.nag = cfg if do_nag else None
        state.policy.feta_enabled = do_feta
        calls.clear()
        out = run(forbidden, q, k, v, 2, **opts)
        assert out.dtype == q.dtype and torch.isfinite(out).all()
        assert out.shape == ((1, q.shape[2], 16) if flat else q.shape)
        assert len(calls) == 1 + int(do_nag and mode == "faithful_selective")
        results[do_nag, do_feta] = out.reshape(1, -1, 2, 8).transpose(1, 2) if flat else out
    start = target_segments(state.layout).video_start
    base = results[False, False]
    for flags in ((True, False), (False, True), (True, True)):
        assert torch.equal(base[:, :, :start], results[flags][:, :, :start])
        assert not torch.equal(base[:, :, start:], results[flags][:, :, start:])
    gain = att.feta_raw_gain(state, q, k).clamp(1, state.policy.feta_max_gain)
    expected = (results[True, False][:, :, start:].float() * gain).to(q.dtype)
    assert torch.equal(results[True, True][:, :, start:], expected)


@pytest.mark.parametrize("disabled", ["zero", "outside", "unconditional"])
def test_flex_noop_never_computes_sidecars(monkeypatch, disabled):
    s = state_for()
    q = torch.randn(1, 2, s.layout.seq_len, 8)
    opts = {}
    if disabled == "zero":
        s.policy.feta_strength = 0
        s.nag.scale = 1
    elif disabled == "outside":
        s.nag.window = s.policy.feta_window = (0.1, 0.5)
    else:
        opts["cond_or_uncond"] = [1]
        s.policy.feta_enabled = False
    monkeypatch.setattr(att, "_run_flex", lambda *a: q)
    monkeypatch.setattr(nag, "negative_text_kv", forbidden)
    monkeypatch.setattr(att, "feta_samples", forbidden)
    assert att.make_attention_override(s)(forbidden, q, q, q, 2, skip_reshape=True,
           skip_output_reshape=True, transformer_options=opts) is q
    assert (s.sparse_calls, s.dense_calls, s.nag_calls, s.feta_calls) == (1, 0, 0, 0)


@pytest.mark.parametrize("frames", [3, 65])
def test_feta_estimator_against_same_site_reference(frames, monkeypatch):
    state = state_for(frames=frames)
    torch.manual_seed(42)
    q, k = torch.randn(2, 1, 2, state.layout.seq_len, 8)
    def check_size(eq, queries, keys):
        assert queries.shape[2] <= 32 and keys.shape[2] == frames
        return einsum(eq, queries, keys)
    einsum = torch.einsum
    monkeypatch.setattr(torch, "einsum", check_size)
    got = att.feta_raw_gain(state, q, k)
    start = target_segments(state.layout).video_start
    qv, kv = (x[:, :, start:].reshape(1, 2, frames, 4, 8).transpose(2, 3) for x in (q, k))
    prob = (qv @ kv.transpose(-2, -1) / 8**.5).softmax(-1)
    query_rows = torch.linspace(0, frames-1, min(frames, 32)).round().long()
    expected = (1-prob.diagonal(dim1=-2, dim2=-1)[..., query_rows]).mean() * (frames+4)/(frames-1)
    torch.testing.assert_close(got, expected)
    q[:, :, :start] = float("nan")
    k[:, :, :start] = float("nan")
    torch.testing.assert_close(att.feta_raw_gain(state, q, k), got)


@pytest.mark.parametrize("frames", [12, 32, 67])
def test_automatic_feta_uses_the_current_window_length(frames):
    policy = AttentionPolicy(feta_enabled=True)
    samples = torch.zeros(1, 1, frames, 1, 8)  # Uniform attention across key frames.
    auto = att.sampled_feta_raw_gain(policy, samples, samples)
    torch.testing.assert_close(auto, torch.tensor(1.25))
    policy.feta_strength = 2
    fixed = att.sampled_feta_raw_gain(policy, samples, samples)
    torch.testing.assert_close(fixed, torch.tensor(1 + 2/frames))


def test_automatic_feta_preserves_video_when_attention_stays_in_frame():
    s = state_for()
    s.policy.feta_strength = -1
    samples = (torch.eye(8) * 20).reshape(1, 1, 8, 1, 8)
    raw = att.sampled_feta_raw_gain(s.policy, samples, samples)
    assert raw < 1
    rows = torch.randn(8, 4, dtype=torch.bfloat16)
    original = rows.clone()
    s.apply_feta_gain(rows, raw)
    assert torch.equal(rows, original)


def test_equal_length_negative_reuses_blockmask(monkeypatch):
    from test_attention_math import _fake_mask_factory
    s = state_for()
    calls = []
    _fake_mask_factory(monkeypatch, calls)
    q = torch.zeros(1, 2, s.layout.seq_len, 8)
    pos = att._make_block_mask(s, q, device=q.device)
    assert att._make_block_mask(s, q, device=q.device, negative_text_len=3) is pos
    assert len(calls) == 1


def test_window_uses_model_schedule_and_validates_order():
    model = SimpleNamespace(get_model_object=lambda _: SimpleNamespace(percent_to_sigma=lambda p: (1-p)**2))
    assert sigma_window(model, .25, .5) == (.25, .5625)
    assert sigma_window(model, 0, 1) is None
    with pytest.raises(ValueError, match="start_percent"):
        sigma_window(model, .7, .1)


def test_run_reports_raw_and_applied_feta_gains_and_releases_them(monkeypatch, capsys):
    nodes = _import_nodes(monkeypatch)
    s = state_for()
    s.policy.feta_max_gain = 1.125
    sample = nodes._run_wrapper(s)
    def render(*raw):
        s.sparse_calls = len(raw) or 1
        for value in raw:
            rows = torch.tensor([1., 1.875, 2.], dtype=torch.bfloat16)
            expected = (rows.float() * min(max(1, value), s.policy.feta_max_gain)).to(rows.dtype)
            s.apply_feta_gain(rows, torch.tensor(value))
            assert torch.equal(rows, expected)
    sample(render, .75, 1.003, 1.25)
    log = capsys.readouterr().out
    assert "feta=3" in log and "feta_gain_mean=1.042667 feta_gain_max=1.125000 feta_gain_gt1=2/3" in log
    assert "feta_raw_mean=1.001000 feta_raw_min=0.750000 feta_raw_max=1.250000" in log
    assert not s.feta_gain_totals
    sample(render)
    log = capsys.readouterr().out
    assert "feta=0" in log and "feta_gain_" not in log
    def aborted():
        render(1.125)
        raise ValueError("sampling interrupted")
    with pytest.raises(ValueError, match="sampling interrupted"):
        sample(aborted)
    assert not s.feta_gain_totals and "feta_gain_" not in capsys.readouterr().out


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA BF16 arithmetic"))])
def test_feta_rounds_the_product_once(device):
    s = state_for()
    raw = torch.tensor(1.003, device=device)
    rows = torch.tensor([1., 1.875, 2.], dtype=torch.bfloat16, device=device)
    assert raw.to(rows.dtype).item() == 1
    expected = (rows.float() * raw).to(rows.dtype)
    assert not torch.equal(rows, expected)
    s.apply_feta_gain(rows, raw)
    assert torch.equal(rows, expected)


@pytest.mark.parametrize("node_name, schedule_attr", [("H3ForgeAttention", "feta_window"), ("H3ForgeNAG", "window")])
def test_legacy_strict_slot_is_hidden_and_optional(monkeypatch, node_name, schedule_attr):
    nodes = _import_nodes(monkeypatch)
    node = getattr(nodes, node_name)()
    inputs = node.INPUT_TYPES()
    assert "strict" not in inputs["required"]
    assert list(inputs["optional"])[:3] == ["strict", "start_percent", "end_percent"]
    assert inputs["optional"]["strict"][1]["hidden"]
    model = FakePatcher()
    model.model = SimpleNamespace(diffusion_model=type("MiniMaxH3Model", (), {"blocks": []})())
    model.get_model_object = lambda name: SimpleNamespace(percent_to_sigma=lambda p: 1-p)
    args = {name: spec[1]["default"] for name, spec in inputs["required"].items() if len(spec) > 1}
    if "negative" in inputs.get("optional", {}):
        args["negative"] = [[torch.ones(1, 3, 16), {}]]
    for legacy in ({}, {"strict": False}, {"strict": True}):
        patched, = node.patch(model, **args, **legacy, start_percent=.25, end_percent=.75)
        opts = patched.model_options["transformer_options"]
        config = opts[nodes.POLICY_KEY if node_name == "H3ForgeAttention" else nodes.NAG_KEY]
        assert getattr(config, schedule_attr) == (.25, .75)


def test_negative_cache_allocations_leave_the_block_recorder(monkeypatch):
    state = _make_state()
    paused = False
    @contextmanager
    def pause():
        nonlocal paused
        assert not paused
        paused = True
        try:
            yield
        finally:
            paused = False
    monkeypatch.setattr(nag, "persistent_allocations", pause)
    refine = state.diffusion.preprocess_text_embeds
    def checked_refine(x):
        assert paused
        return refine(x)
    state.diffusion.preprocess_text_embeds = checked_refine
    counts = []
    state.blocks[state.block_index].attn.qkv_proj.register_forward_pre_hook(lambda *args: counts.append(paused))
    for sigma in (1, 1, .8):
        state.current_sigma = sigma
        nag.negative_text_kv(state, state.nag, state.block_index, heads=2, head_dim=8, device="cpu", dtype=torch.float32)
    assert counts == [True, True] and not paused


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the compiled CUDA FlexAttention kernel")
@torch.inference_mode()
def test_cuda_flex_dispatch_noop_and_both_nag_modes(monkeypatch):
    s = state_for(frames=9)
    # Multiple mask tiles, distinct prompt lengths, and a tight video band.
    s.layout = PackedLayout(7, 9, 12, 12, 4, refs=[{"kind": "audio", "ref_audio_t": 2}])
    s.policy.temporal_window = 1
    s.policy.spatial_radius = .25
    s.policy.bridge_stride = 0
    torch.manual_seed(2026)
    q, k, v = torch.randn(3, 1, 2, s.layout.seq_len, 32, device="cuda", dtype=torch.bfloat16)
    neg = tuple(torch.randn(1, 2, 11, 32, device=q.device, dtype=q.dtype) for _ in range(2))
    monkeypatch.setattr(nag, "negative_text_kv", lambda *a, **kw: neg)
    run = att.make_attention_override(s)
    opts = dict(skip_reshape=True, skip_output_reshape=True)
    cfg = s.nag
    s.nag, s.policy.feta_enabled = None, False
    baseline = run(forbidden, q, k, v, 2, **opts)
    s.nag, s.policy.feta_enabled = cfg, True
    cfg.window = s.policy.feta_window = (.1, .2)
    assert torch.equal(run(forbidden, q, k, v, 2, **opts), baseline)
    cfg.window = s.policy.feta_window = None
    start = target_segments(s.layout).video_start
    for cfg.mode in nag.NAG_MODES:
        out = run(forbidden, q, k, v, 2, **opts)
        assert torch.isfinite(out).all() and out.shape == baseline.shape and out.dtype == baseline.dtype
        assert torch.equal(out[:, :, :start], baseline[:, :, :start])
        assert not torch.equal(out[:, :, start:], baseline[:, :, start:])
    assert (s.sparse_calls, s.dense_calls, s.nag_calls, s.feta_calls) == (4, 0, 2, 2)
    assert len(s.mask_cache) == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Flex and native comfy-kitchen Sol")
@torch.inference_mode()
def test_cuda_sol_and_flex_lite_delta_on_identical_projected_tokens(monkeypatch):
    core = pytest.importorskip("comfy_extras.nodes_sparse_attention")
    device, dtype = torch.device("cuda:0"), torch.bfloat16
    if not core.ck.sol_attn_is_available(device):
        pytest.skip("no native Sol kernel for this GPU")
    # Cross the real 4096-row Sol producer boundary in the target video.
    s = state_for()
    s.layout = PackedLayout(19, 17, 32, 32, 7, refs=[{"kind": "audio", "ref_audio_t": 3}])
    s.policy.feta_enabled = False
    s.nag.audio_strength = .5
    s.nag.tau = 1.1
    n, heads, dim = s.layout.seq_len, 2, 128
    gen = torch.Generator(device=device).manual_seed(4102)
    packed = torch.randn((n, 3*heads*dim), generator=gen, device=device, dtype=dtype)
    neg_kv = tuple(torch.randn((1, heads, 11, dim), generator=gen, device=device, dtype=dtype) for _ in range(2))
    for module in (nag, sol):
        monkeypatch.setattr(module, "negative_text_kv", lambda *args, **kwargs: neg_kv)
    norm = SimpleNamespace(weight=torch.linspace(.5, 1.5, dim, device=device, dtype=dtype), eps=1.e-5)
    a = SimpleNamespace(heads=heads, head_dim=dim, qkv_proj=lambda x: x, out_proj=lambda x: x, q_norm=norm, k_norm=norm)
    s.blocks = {s.block_index: SimpleNamespace(attn=a)}
    phase = torch.randn((1, n, 1, 32), device=device, generator=gen)
    c, sn = phase.cos(), phase.sin()
    rope = torch.stack((c, -sn, sn, c), dim=-1).unflatten(-1, (2, 2)).to(dtype)
    raw = packed.view(n, 3, heads, dim)
    q, k = (raw[:, j].unsqueeze(0).clone(memory_format=torch.contiguous_format) for j in (0, 1))
    core.ck.rms_rope_split_half_(q, k, rope, norm.weight, norm.weight, epsilon=norm.eps, rot_dim=64)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), raw[:, 2].transpose(0, 1).unsqueeze(0)
    patch = core.SparseAttnPatch(tau=1.3, topk_ratio=0., vsa=False, sigma_start=1., sigma_end=0.,
                                 min_tokens=0, dense_blocks=set(), sink_conditioning="exact_kv_and_rows",
                                 extra_tokens=0, verbose=False)
    opts = {"minimax_h3_layout": s.layout}

    def observe(module, name):
        original, outputs = getattr(module, name), []
        def capture(*args, **kwargs):
            result = original(*args, **kwargs)
            outputs.append(result.clone())
            return result
        monkeypatch.setattr(module, name, capture)
        return outputs

    flex_base, sol_base = observe(att, "_run_flex"), observe(core, "h3_sparse_attention")
    flex_deltas, sol_deltas = observe(nag, "lite_delta"), observe(sol, "lite_delta")
    flex_out = att.make_attention_override(s)(forbidden, q, k, v, heads, skip_reshape=True, skip_output_reshape=True)
    sol_out = sol.guided_sol(s, patch, packed, rope, opts, nag=True, feta=False)
    delta = torch.cat(flex_deltas, dim=2)
    torch.testing.assert_close(torch.cat(sol_deltas, dim=2), delta, rtol=.008, atol=.001)
    assert delta.abs().max() > .01 and len(flex_base) == len(sol_base) == 1
    seg = target_segments(s.layout)
    for base, output, chunks in ((flex_base[0], flex_out, flex_deltas),
                                 (sol_base[0].transpose(0, 1)[None], sol_out.view(n, heads, dim).transpose(0, 1)[None], sol_deltas)):
        expected = base.clone()
        corrections = torch.cat(chunks, dim=2)
        audio = seg.audio_stop - seg.audio_start
        expected[:, :, seg.audio_start:seg.audio_stop].add_(corrections[:, :, :audio], alpha=s.nag.audio_strength)
        expected[:, :, seg.video_start:seg.video_stop].add_(corrections[:, :, audio:], alpha=s.nag.video_strength)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


def install_sol_mock(monkeypatch, name="comfy_extras.nodes_sparse_attention"):
    core = ModuleType(name)
    monkeypatch.setitem(sys.modules, core.__name__, core)
    monkeypatch.setitem(sys.modules, "comfy.model_prefetch", SimpleNamespace(pause_malloc_graph=nullcontext))
    monkeypatch.setitem(sys.modules, "comfy.model_management", SimpleNamespace(cast_to=lambda w, device: w.to(device)))
    core.ck = SimpleNamespace(rms_rope_split_half_=lambda *a, **kw: None)
    core.calls = []
    # The same registration seam as comfy_extras.nodes_sparse_attention.
    exec("""
class SparseAttnPatch:
    vsa = False
    topk_ratio = 0

def make_h3_block_patch(block, i, patch):
    def attention(h, rope_freqs, transformer_options):
        return h3_sparse_attention(block.attn, h, rope_freqs, transformer_options, patch, i)
    def block_patch(args, extra):
        if patch is not None:
            args = {**args, "attention": attention}
        return extra["original_block"](args)
    return block_patch
""", core.__dict__)
    def producer(view, h, freqs, options, patch, index):
        core.calls.append((h.shape[0], options["minimax_h3_layout"].segments, options.get("uuids")))
        for _ in range(2):  # Exercise bootstrap replay and chunks crossing text/audio/video.
            proj = torch.cat([view.qkv_proj(x) for x in h.split(4)])
        vals = proj.view(-1, 3, 2, 8)[:, 2]
        ntext = options["minimax_h3_layout"].segments[0][1]
        return view.out_proj((vals + vals[:ntext].mean(0)).flatten(1))
    core.h3_sparse_attention = producer
    return core


@pytest.mark.parametrize("sol_first", [True, False])
def test_legacy_sol_keeps_exact_prefix_and_rejects_full_dense_fallback(monkeypatch, sol_first):
    nodes = _import_nodes(monkeypatch)
    s = state_for()
    layout = s.layout
    model = FakePatcher()
    model.model = SimpleNamespace(diffusion_model=type("MiniMaxH3Model", (), {"blocks": [object()]})())
    q, k, v = torch.randn(3, 1, 2, layout.seq_len, 8)
    neg = tuple(torch.randn(1, 2, 4, 8) for _ in range(2))
    monkeypatch.setattr(nag, "negative_text_kv", lambda *args, **kw: neg)
    declined = False
    sparse_calls, exact_rows = [], []
    def make_override():
        def override(func, q, k, v, heads, **kw):
            assert kw["transformer_options"]["solattn_block"] == 0
            if declined:
                return func(q, k, v, heads, **kw)
            sparse_calls.append(q.shape[2])
            out = v.clone()
            out[:, :, :3] = func(q[:, :, :3], k, v, heads, skip_reshape=True, skip_output_reshape=True)
            return out
        override.__qualname__ = "make_override.<locals>.override"
        override.__module__ = "ComfyUI-SolAttn-H3.attention"
        return override
    def add_sol(m):
        m = m.clone()
        m.model_options.setdefault("transformer_options", {})["optimized_attention_override"] = make_override()
        def stamp(args, extra):
            args["transformer_options"]["solattn_block"] = 0
            return extra["original_block"](args)
        stamp.__qualname__ = "_make_stamp.<locals>.stamp"
        stamp.__module__ = "ComfyUI-SolAttn-H3.nodes"
        m.set_model_patch_replace(stamp, "dit", "double_block", 0)
        return m
    m = add_sol(model) if sol_first else model
    m, = nodes.H3ForgeFETA().patch(m, 4, 1.3, 0, 0)
    m, = nodes.H3ForgeNAG().patch(m, [[torch.zeros(1, 4, 16), {}]], "lite", 3, 2.5, .15, .7, 0, 0, 1, 0, True)
    if not sol_first:
        m = add_sol(m)
    opts = {**m.model_options["transformer_options"], "sigmas": torch.tensor([.8])}
    def dense(q, k, v, heads, **kwargs):
        exact_rows.append(q.shape[2])
        assert q.shape[2] == 3
        return torch.zeros_like(q)
    def forward(x, t, ctx, options, **kw):
        def native(args):
            to = args["transformer_options"]
            return to["optimized_attention_override"](dense, q, k, v, 2, skip_reshape=True,
                                                      skip_output_reshape=True, transformer_options=to)
        return options["patches_replace"]["dit"]["double_block", 0]({"transformer_options": options},
                                                                    {"original_block": native})
    wrapper = next(fn for kind, _, fn in m.wrappers if kind == "diffusion")
    def run():
        return wrapper(forward, None, None, None, opts, minimax_payload={"layout": layout})
    out = run()
    state = opts[nodes.STATE_GETTER]()
    assert (state.sparse_calls, state.dense_calls, state.nag_calls, state.feta_calls) == (1, 0, 1, 1)
    assert sparse_calls == [layout.seq_len] and exact_rows == [3]
    assert not torch.equal(out[:, :, target_segments(layout).video_start:], v[:, :, target_segments(layout).video_start:])
    declined = True
    with pytest.raises(RuntimeError, match="SolAttnH3 declined packed attention"):
        run()


@pytest.mark.parametrize("sol_first", [True, False])
@pytest.mark.parametrize("mode", ["lite", "faithful_selective"])
@pytest.mark.parametrize("with_control", [False, True])
def test_native_sol_wiring_schedules_modalities_and_bootstrap(monkeypatch, sol_first, mode, with_control):
    nodes = _import_nodes(monkeypatch)
    core = install_sol_mock(monkeypatch, "/opt/ComfyUI/comfy_extras/nodes_sparse_attention" if sol_first
                            else "comfy_extras.nodes_sparse_attention")
    st = state_for(mode)
    layout = st.layout
    torch.manual_seed(123)
    w = torch.randn(16, 48)
    norm = SimpleNamespace(eps=1.e-5, weight=torch.ones(8))
    a = SimpleNamespace(heads=2, head_dim=8, q_norm=norm, k_norm=norm, qkv_proj=lambda h: h @ w,
                        out_proj=lambda out: out * 2)
    block = SimpleNamespace(attn=a)
    model = FakePatcher()
    model.model = SimpleNamespace(diffusion_model=type("MiniMaxH3Model", (), {"blocks": [block]})())
    def sparse(m):
        m = m.clone()
        m.set_model_patch_replace(core.make_h3_block_patch(block, 0, core.SparseAttnPatch()), "dit", "double_block", 0)
        return m
    h, negative = torch.randn(layout.seq_len, 16), torch.randn(5, 16)
    rope = torch.zeros(1, h.shape[0], 1, 2, 2, 2)
    neg_kv = (negative @ w).view(-1, 3, 2, 8)
    monkeypatch.setattr(sol, "negative_text_kv", lambda *args, **kw: tuple(
        neg_kv[:, i].transpose(0, 1).unsqueeze(0) for i in (1, 2)))
    monkeypatch.setattr(sol, "negative_text_inputs", lambda *args: (negative, rope[:, :5]))

    def run(use_nag, use_feta, sigma=.8):
        m = sparse(model) if sol_first else model
        if use_nag:
            m, = nodes.H3ForgeNAG().patch(m, [[negative[None], {}]], mode, 3, 1.1, .15, .7, 0, 0, 1, 0, True)
        if use_feta:
            m, = nodes.H3ForgeFETA().patch(m, 4, 1.3, 0, 0)
            m.model_options["transformer_options"][nodes.FETA_KEY]["feta_window"] = (.7, 1.)
        if not sol_first:
            m = sparse(m)
        if with_control:
            from core_source import definitions
            control = SimpleNamespace(before_block=lambda *a: None, after_block=lambda i, args, out: out)
            guard = definitions("comfy_extras/nodes_minimax_h3.py", ["MiniMaxH3FunControlBlockPatch"],
                                {"comfy": SimpleNamespace(model_prefetch=SimpleNamespace(pause_malloc_graph=nullcontext))})
            previous = m.model_options["transformer_options"]["patches_replace"]["dit"]["double_block", 0]
            wrapped = guard["MiniMaxH3FunControlBlockPatch"](control, 0, previous)
            m.set_model_patch_replace(wrapped, "dit", "double_block", 0)
        opts = {**m.model_options["transformer_options"], "minimax_h3_layout": layout, "sigmas": torch.tensor([sigma])}
        def forward(x, t, ctx, options, **kw):
            def original(args):
                return args["attention"](h, rope, args["transformer_options"])
            return options["patches_replace"]["dit"]["double_block", 0](
                {"transformer_options": options, "layout": layout}, {"original_block": original})
        core.calls.clear()
        wrapper = next((fn for kind, _, fn in m.wrappers if kind == "diffusion"), None)
        result = (wrapper(forward, None, None, None, opts, minimax_payload={"layout": layout}) if wrapper
                  else forward(None, None, None, opts))
        assert result.shape == h.shape and result.dtype == h.dtype and torch.isfinite(result).all()
        assert len(core.calls) == 1 + int(use_nag and sigma >= .7 and mode == "faithful_selective")
        if len(core.calls) == 2:
            assert core.calls[1][0] == h.shape[0]+2 and core.calls[1][1][0] == (0, 5, "text")
            assert core.calls[1][2] != core.calls[0][2]
        return result
    baseline = run(False, False)
    start = target_segments(layout).video_start
    for feature in ((True, False), (False, True), (True, True)):
        result = run(*feature)
        assert torch.equal(result[:start], baseline[:start])
        assert not torch.equal(result[start:], baseline[start:])
        if mode == "faithful_selective" and feature == (True, False):
            # Independent full-width reference for the native Sol [rows, heads, channels] result.
            pos = baseline[start:] / 2  # undo the toy block's output projection
            suffix_v = (h[start:] @ w).view(-1, 3, 2, 8)[:, 2]
            neg = (suffix_v + neg_kv[:, 2].mean(0)).flatten(1)
            extrapolated = 3 * pos - 2 * neg
            factor = (1.1 * pos.norm(p=1, dim=1, keepdim=True) / extrapolated.norm(p=1, dim=1, keepdim=True))
            assert (factor < 1).any()
            expected = .85 * pos + .15 * extrapolated * factor.clamp(max=1)
            torch.testing.assert_close(result[start:], 2 * expected)
        assert torch.equal(run(*feature, sigma=.4), baseline)


def test_feta_weight_per_frame_scales_with_window_length():
    policy = AttentionPolicy(feta_enabled=True, feta_weight_per_frame=0.5)
    for frames in (12, 85):
        samples = torch.zeros(1, 1, frames, 1, 8)
        raw = att.sampled_feta_raw_gain(policy, samples, samples)
        torch.testing.assert_close(raw, torch.tensor(1.5))


def test_feta_weight_accepts_large_fixed_values():
    from h3forge.nodes import H3ForgeFETA
    assert H3ForgeFETA.INPUT_TYPES()["required"]["feta_weight"][1]["max"] >= 128
    policy = AttentionPolicy(feta_enabled=True, feta_strength=42)
    samples = torch.zeros(1, 1, 85, 1, 8)
    torch.testing.assert_close(att.sampled_feta_raw_gain(policy, samples, samples), torch.tensor(1 + 42 / 85))


def test_per_frame_input_only_on_feta_capable_nodes():
    from h3forge.nodes import H3ForgeAttention, H3ForgeFETA, H3ForgeNAG
    for node in (H3ForgeAttention, H3ForgeFETA):
        assert "feta_weight_per_frame" in node.INPUT_TYPES()["optional"]
    assert "feta_weight_per_frame" not in H3ForgeNAG.INPUT_TYPES().get("optional", {})

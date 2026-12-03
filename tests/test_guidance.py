"""H3 Forge — Guidance: Sol sparse attention, FETA and NAG from one node, in one order."""
import sys
import types
from types import SimpleNamespace

import pytest

from test_nodes import FakePatcher, _import_nodes


class MiniMaxH3Model:
    def __init__(self):
        self.blocks = [object()] * 4


def h3_model():
    model = FakePatcher()
    model.model = SimpleNamespace(diffusion_model=MiniMaxH3Model())
    return model


class FakeSol:
    seen = None

    @classmethod
    def execute(cls, model, selection, start_percent, end_percent, **kwargs):
        FakeSol.seen = (selection, start_percent, end_percent, kwargs)
        patched = model.clone()
        patched.model_options["sol"] = True
        return SimpleNamespace(args=(patched,))


def comfy_nodes(monkeypatch, mappings):
    monkeypatch.setitem(sys.modules, "nodes", types.SimpleNamespace(NODE_CLASS_MAPPINGS=mappings))


def test_all_three_land_on_the_model_line(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    comfy_nodes(monkeypatch, {"BlockSparseAttention": FakeSol})
    out = nodes.H3ForgeGuidance().patch(h3_model(), nag_scale=4.0, feta_weight_per_frame=0.5, feta_max_gain=1.3)
    model, summary = out["result"]
    selection, start, end, kwargs = FakeSol.seen
    assert selection == {"selection": "sol-attn", "tau": 1.3} and (start, end) == (0.2, 1.0)
    assert kwargs["sink_conditioning"] == "exact_kv_and_rows" and kwargs["min_tokens"] == 12288
    assert model.model_options["sol"] is True
    opts = model.model_options["transformer_options"]
    feta = opts[nodes.FETA_KEY]
    assert feta["feta_enabled"] and feta["feta_weight_per_frame"] == 0.5 and feta["feta_max_gain"] == 1.3
    assert nodes.nag_settings(model).scale == 4.0
    assert "Sol" in summary and "FETA" in summary and "NAG" in summary


def test_switches_leave_out_what_is_off(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    comfy_nodes(monkeypatch, {})
    base = h3_model()
    model, summary = nodes.H3ForgeGuidance().patch(base, sparse_attention="off", feta=False, nag=False)["result"]
    assert model is base and summary == "Dense attention."


def test_a_fixed_feta_weight_applies_without_a_per_frame_one(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    comfy_nodes(monkeypatch, {})
    model, _ = nodes.H3ForgeGuidance().patch(h3_model(), sparse_attention="off", nag=False,
                                             feta_weight_per_frame=0.0, feta_weight=16.0, feta_max_gain=2.0)["result"]
    feta = model.model_options["transformer_options"][nodes.FETA_KEY]
    assert feta["feta_strength"] == 16.0 and feta["feta_weight_per_frame"] == 0.0


def test_missing_sol_is_named(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    comfy_nodes(monkeypatch, {})
    with pytest.raises(ValueError, match="BlockSparseAttention"):
        nodes.H3ForgeGuidance().patch(h3_model())


def test_old_nodes_stay_registered_but_deprecated(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    for name in ("H3ForgeFETA", "H3ForgeRefX"):
        assert nodes.NODE_CLASS_MAPPINGS[name].DEPRECATED is True
    assert "H3ForgeGuidance" in nodes.NODE_DISPLAY_NAME_MAPPINGS

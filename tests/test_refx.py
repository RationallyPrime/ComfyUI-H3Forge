"""CPU tests for H3 Forge RefX: it lists, loads and routes saved references, and never encodes."""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from h3forge import refx
from test_nodes import _import_nodes

SET = {"target": "h3", "groups": [
    {"role": "character", "alias": "Violet", "name": "violet", "entries": [{"kind": "image"}, {"kind": "image"}]},
    {"role": "location", "name": "hall", "entries": [{"kind": "image"}]},
    {"role": "motion", "alias": "Run", "name": "run", "entries": [{"kind": "video"}]},
]}


def test_choices_list_sets_then_mods_and_skip_other_files():
    out = refx.list_choices(["a.references.safetensors", "single.safetensors", "b.references.safetensors"],
                            ["(none)", "violet_v2", "aretia_hall"])
    assert out == ["(none)", "refpack: a.references.safetensors", "refpack: b.references.safetensors",
                   "refmod: aretia_hall", "refmod: violet_v2"]
    assert refx.list_choices([], []) == ["(none)"]


def test_parse_choice():
    assert refx.parse_choice("(none)") == ("none", "")
    assert refx.parse_choice("refpack: x.references.safetensors") == ("refpack", "x.references.safetensors")
    assert refx.parse_choice("refmod: violet_v2") == ("refmod", "violet_v2")
    with pytest.raises(ValueError):
        refx.parse_choice("whatever")


def test_describe_references_shows_alias_role_and_slots():
    text = refx.describe_references(SET)
    assert "Violet: character, 2 items [Picture 1, Picture 2] address as <Violet>" in text
    assert "hall: location, 1 item [Picture 3] address as (no alias" in text
    assert "Run: motion, 1 item [Video 1]" in text


def test_strength_scales_and_copies_repeat_within_limits():
    mods = [("m", 1.0), ("n", 0.5)]
    assert refx.with_strength_and_copies(mods, 1.0, 1) == mods
    assert refx.with_strength_and_copies(mods, 0.5, 2) == [("m", 0.5), ("n", 0.25)] * 2
    assert len(refx.with_strength_and_copies(mods, 1.0, 99)) == 2 * refx.MAX_COPIES
    with pytest.raises(ValueError):
        refx.with_strength_and_copies(mods, 1.5, 1)


class _FakeSetLoader:
    seen = None

    def load(self, filename):
        _FakeSetLoader.seen = filename
        return ({"target": "h3", "groups": [dict(g) for g in SET["groups"][:1]]},)


class _FakeMerge:
    def merge(self, bundle_1, bundle_2, **kw):
        return ({"target": "h3", "groups": bundle_1["groups"] + bundle_2["groups"]},)


class _FakeModsLoader:
    seen = None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mod_1": (["(none)", "violet_v2"],)}}

    def load(self, **kw):
        _FakeModsLoader.seen = kw
        return ([(SimpleNamespace(kind="image", token_count=1088), 1.0)], "hint words")


@pytest.fixture
def node(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    fake = types.ModuleType("nodes")
    fake.NODE_CLASS_MAPPINGS = {"BExplainsLoadRefPacksReferences": _FakeSetLoader,
                                "BExplainsMergeRefPackBundles": _FakeMerge,
                                "MiniMaxH3RefModsLoader": _FakeModsLoader}
    monkeypatch.setitem(sys.modules, "nodes", fake)
    return nodes.H3ForgeRefX()


def test_a_saved_set_goes_to_references_and_mods_stay_empty(node):
    refs, mods, hint, preview = node.load("refpack: s.references.safetensors")
    assert _FakeSetLoader.seen == "s.references.safetensors"
    assert refs["groups"][0]["alias"] == "Violet" and mods == [] and hint == ""
    assert "<Violet>" in preview


def test_sets_chain_through_the_references_input(node):
    first, *_ = node.load("refpack: s.references.safetensors")
    both, *_ = node.load("refpack: s.references.safetensors", references=first)
    assert len(both["groups"]) == 2


def test_a_saved_refmod_goes_to_mods_with_strength_and_copies(node):
    refs, mods, hint, preview = node.load("refmod: violet_v2", strength=0.8, copies=2)
    assert _FakeModsLoader.seen["mod_1"] == "violet_v2" and _FakeModsLoader.seen["strength_1"] == 1.0
    assert len(mods) == 2 and abs(mods[0][1] - 0.8) < 1e-9
    assert hint == "hint words" and refs["groups"] == []
    assert "no text addressing" in preview and "Strength below 1" in preview


def test_none_choice_asks_for_a_pick(node):
    with pytest.raises(ValueError, match="Pick a saved"):
        node.load("(none)")


def test_missing_pack_gives_a_clear_error(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    monkeypatch.setitem(sys.modules, "nodes", types.ModuleType("nodes"))
    with pytest.raises(RuntimeError, match="ComfyUI-RefPacks"):
        nodes.H3ForgeRefX().load("refpack: x.references.safetensors")


def test_validation_accepts_known_choices_only(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    assert nodes.H3ForgeRefX.VALIDATE_INPUTS("refmod: anything") is True
    assert isinstance(nodes.H3ForgeRefX.VALIDATE_INPUTS("junk"), str)


def test_refx_has_no_encoding_path():
    assert not hasattr(refx, "prepare_images") and not hasattr(refx, "cut_onto_white")

"""CPU tests for H3 Forge RefX: routing, image preparation, preview, and delegation."""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from h3forge import refx
from test_nodes import _import_nodes


def _img(h, w, value=0.5):
    return torch.full((1, h, w, 3), value)


def test_auto_target_follows_the_role():
    assert refx.resolve_target("character", "auto") == "refpack"
    assert refx.resolve_target("dragon", "auto") == "refpack"
    assert refx.resolve_target("item", "auto") == "refpack"
    assert refx.resolve_target("location", "auto") == "refmod"
    assert refx.resolve_target("style", "auto") == "refmod"
    assert refx.resolve_target("location", "refpack") == "refpack"
    with pytest.raises(ValueError):
        refx.resolve_target("pet", "auto")


def test_dragons_are_characters_to_the_pack():
    assert refx.pack_role("dragon") == "character"
    assert refx.pack_role("location") == "location"


def test_lead_image_moves_to_front_and_keeps_the_rest_in_order():
    assert refx.order_images(["a", "b", "c", "d"], 3) == ["c", "a", "b", "d"]
    assert refx.order_images(["a", "b"], 1) == ["a", "b"]
    with pytest.raises(ValueError):
        refx.order_images(["a"], 2)


def test_white_cut_replaces_background_only():
    image = torch.zeros(1, 4, 4, 3)
    mask = torch.zeros(4, 4)
    mask[1:3, 1:3] = 1.0
    out = refx.cut_onto_white(image, mask)
    assert torch.all(out[0, 1:3, 1:3] == 0.0)
    assert out[0, 0, 0].tolist() == [1.0, 1.0, 1.0]


def test_upscale_reaches_short_edge_and_never_downscales():
    up = refx.upscale_short_edge(_img(256, 512), 1024)
    assert up.shape == (1, 1024, 2048, 3)
    assert 0.0 <= float(up.min()) and float(up.max()) <= 1.0
    big = _img(1500, 2000)
    assert refx.upscale_short_edge(big, 1024) is big


def test_prepare_orders_cuts_and_upscales_subjects():
    a, b = _img(256, 256, 0.2), _img(256, 256, 0.8)
    mask = torch.ones(1, 256, 256)
    out = refx.prepare_images([a, b], [mask, None], "character", lead_image=2, short_edge=512)
    assert len(out) == 2 and all(o.shape == (1, 512, 512, 3) for o in out)
    assert abs(float(out[0].mean()) - 0.8) < 1e-3          # image 2 leads, unmasked
    assert abs(float(out[1].mean()) - 0.2) < 1e-3          # image 1 follows, full mask keeps it
    white = refx.prepare_images([a], [torch.zeros(1, 256, 256)], "character", short_edge=256)
    assert float(white[0].min()) == 1.0                    # mask of zeros cuts everything to white
    loc = refx.prepare_images([a], [torch.zeros(1, 256, 256)], "location", short_edge=256)
    assert abs(float(loc[0].mean()) - 0.2) < 1e-6          # locations are never cut


def test_prepare_rejects_more_than_eight_images():
    with pytest.raises(ValueError):
        refx.prepare_images([torch.zeros(9, 8, 8, 3)], None, "character")


def test_preview_explains_slots_and_warns():
    text = refx.build_preview("Violet", "character", "refpack", 3, False)
    assert "<Violet>" in text and "Picture 1 (lead" in text and "Picture 3" in text
    assert "not cut onto white" in text
    bad = refx.build_preview("Violet", "character", "refmod", 1, True)
    assert "merges with other people" in bad and "keep the exact face" in bad
    assert "one angle" in bad
    assert "fewer tokens" in refx.build_preview("Hall", "location", "refpack", 5, False)


class _FakeEncode:
    seen = {}

    def encode(self, vae, images, name, target=None, reference_megapixels=0.3, **kw):
        _FakeEncode.seen = {"count": 1 + len(kw), "mp": reference_megapixels, "name": name, "keys": sorted(kw)}
        return ({"name": name, "entries": [object()] * (1 + len(kw)), "target": "h3"},)


class _FakeAdd:
    def add(self, refpack, role, references=None, alias=""):
        groups = list((references or {"groups": []})["groups"])
        groups.append({"role": role, "alias": alias, "name": refpack["name"], "entries": refpack["entries"]})
        return ({"target": "h3", "groups": groups},)


class _FakeExtract:
    seen = {}

    @classmethod
    def execute(cls, **kw):
        _FakeExtract.seen = kw
        return SimpleNamespace(args=([(SimpleNamespace(name=kw["name"]), 1.0)], "details"))


@pytest.fixture
def node(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    fake = types.ModuleType("nodes")
    fake.NODE_CLASS_MAPPINGS = {"BExplainsH3EncodeImages": _FakeEncode, "BExplainsAddRefPack": _FakeAdd,
                                "MiniMaxH3RefModExtract": _FakeExtract}
    monkeypatch.setitem(sys.modules, "nodes", fake)
    return nodes.H3ForgeRefX()


def test_character_builds_a_refpack_and_leaves_mods_empty(node):
    refs, mods, hint, preview = node.build(vae=None, name="violet", role="character", target="auto",
                                           images=_img(300, 300), alias="Violet", short_edge=512,
                                           image_2=_img(300, 300), reference_megapixels=0.5)
    assert mods == [] and hint == ""
    assert refs["groups"][0]["role"] == "character" and refs["groups"][0]["alias"] == "Violet"
    assert _FakeEncode.seen["count"] == 2 and _FakeEncode.seen["mp"] == 0.5
    assert "<Violet>" in preview


def test_chaining_appends_to_incoming_references(node):
    first, *_ = node.build(vae=None, name="a", role="character", target="auto", images=_img(64, 64), short_edge=256)
    both, *_ = node.build(vae=None, name="b", role="dragon", target="auto", images=_img(64, 64), short_edge=256,
                          references=first)
    assert [g["alias"] for g in both["groups"]] == ["a", "b"]
    assert [g["role"] for g in both["groups"]] == ["character", "character"]


def test_location_builds_a_refmod_with_defaults_from_the_tests(node):
    refs, mods, hint, preview = node.build(vae=None, name="hall", role="location", target="auto",
                                           images=_img(300, 300), short_edge=512)
    seen = _FakeExtract.seen
    assert seen["mode"] == "Full Reference" and seen["image_refs"] == "separate" and seen["save"] is False
    assert seen["ref_resolution"] == 512 and list(seen["refs_image"]) == ["ref_image_1"]
    assert seen["refs_image"]["ref_image_1"].shape[1] == 512
    assert len(mods) == 1 and mods[0][1] == 1.0 and hint == ""
    assert "REFMOD" in preview


def test_forced_refmod_character_gets_the_keep_face_sentence(node):
    _, mods, hint, _ = node.build(vae=None, name="violet", role="character", target="refmod",
                                  images=_img(300, 300), alias="Violet", short_edge=512)
    assert "keep the exact face" in hint and "Violet" in hint and len(mods) == 1


def test_missing_pack_gives_a_clear_error(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    monkeypatch.setitem(sys.modules, "nodes", types.ModuleType("nodes"))
    with pytest.raises(RuntimeError, match="ComfyUI-MiniMax-H3-RefPacks"):
        nodes.H3ForgeRefX().build(vae=None, name="x", role="character", target="auto", images=_img(64, 64))

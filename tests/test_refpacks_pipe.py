"""CPU unit & cross-repo integration tests for H3ForgeRefPackPipePrompt."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import types
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import fake_minimax
import pytest
import torch
from fake_minimax import PackedLayout
from test_nodes import _import_nodes

from h3forge.beat_refs import BEAT_REFS_KEY, parse_beat_refs
from h3forge.context import ContextPolicy, make_context_wrapper
from h3forge.prompt import make_segmented_extra_conds
from h3forge.refpacks import encode_refpack_pipe_prompt, resolve_h3_refpacks_core, validate_h3_references


def _fake_empty_av_latent(width: int, height: int, length: int):
    frames = max(5, int(length))
    while frames % 17 != 5:
        frames += 1
    latent_t = 2 + ((frames - 5) // 17) * 5
    audio_t = round(frames * 5 / 3)
    video = torch.zeros(1, 24, latent_t, height // 16, width // 16)
    audio = torch.zeros(1, 32, 2, audio_t)
    return {"samples": SimpleNamespace(tensors=[video, audio], is_nested=True)}, frames


class _FakeH3RefPacksCore:
    """Faithful CPU stand-in for ComfyUI-MiniMax-H3-RefPacks/core.py."""

    VERSION = 1
    RAW_PROMPT_SECTIONS = frozenset((
        "subject_definitions",
        "summary",
        "retention_analysis",
        "detailed_description",
        "description",
        "overall_soundscape",
        "non_diegetic_music",
    ))
    _RAW_HEADER = re.compile(
        r"^[ \t]*(?:" + "|".join(sorted(RAW_PROMPT_SECTIONS)) + r")[ \t]*:",
        re.MULTILINE | re.IGNORECASE,
    )

    @classmethod
    def is_raw_prompt(cls, prompt: str) -> bool:
        if cls._RAW_HEADER.search(prompt):
            return True
        try:
            value = json.loads(prompt)
        except (ValueError, TypeError):
            return False
        return isinstance(value, dict) and bool(cls.RAW_PROMPT_SECTIONS.intersection(value))

    @staticmethod
    def reference_window(references: dict, output_frames: int, compress_motion: bool = False) -> dict:
        if compress_motion:
            return references
        if output_frames < 5 or output_frames % 17 != 5:
            raise ValueError("Reference window requires an H3-aligned output frame count.")
        groups = []
        for group in references.get("groups", []):
            entries = []
            for entry in group["entries"]:
                if entry["kind"] != "video":
                    entries.append(entry)
                    continue
                z = entry["latent"]
                source_frames = int(entry.get("frame_count", ((z.shape[2] - 2) // 5) * 17 + 5))
                if source_frames <= output_frames:
                    entries.append(entry)
                    continue
                kept_t = 2 + ((output_frames - 5) // 17) * 5
                kept = [i for i, ts in enumerate(entry["timestamps"]) if float(ts) < output_frames / 24.0]
                cropped = dict(entry)
                cropped.update(
                    latent=z[:, :, :kept_t].contiguous(),
                    vision=entry["vision"][kept].contiguous(),
                    timestamps=[entry["timestamps"][i] for i in kept],
                    source_frame_count=source_frames,
                    frame_count=output_frames,
                )
                entries.append(cropped)
            groups.append({**group, "entries": entries})
        return {**references, "groups": groups}

    @classmethod
    def assemble(
        cls,
        references: dict,
        prompt: str,
        task: str,
        auto_outfit: bool = True,
        allow_raw_prompt: bool = False,
    ):
        assert task == "h3_video"
        counters = {"image": 0, "video": 0, "audio": 0}
        blocks, items, labels, report = [], [], {}, []
        for kind in ("image", "video", "audio"):
            for gi, group in enumerate(references["groups"]):
                for ei, entry in enumerate(group["entries"]):
                    if entry["kind"] != kind:
                        continue
                    counters[kind] += 1
                    tag_prefix = {"image": "Picture", "video": "Video", "audio": "Audio"}[kind]
                    labels[(gi, ei)] = f"<{tag_prefix} {counters[kind]}>"
                    if kind == "audio":
                        z = entry["audio_latent"]
                        blocks.append({"kind": "audio", "ref_audio_t": z.shape[-1], "audio_latent": z})
                        items.append({"type": "audio"})
                    else:
                        z = entry["latent"]
                        block = {"kind": kind, "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z}
                        item = {"type": kind, "data": entry["vision"]}
                        if kind == "video":
                            block.update(latent_t=z.shape[2], ref_audio_t=0, audio_latent=None)
                            item["timestamps"] = list(entry["timestamps"])
                        blocks.append(block)
                        items.append(item)

        definitions, aliases, outfit_aliases = [], {}, {}
        for gi, group in enumerate(references["groups"]):
            ls = [labels[(gi, ei)] for ei in range(len(group["entries"]))]
            role, role_id = group["role"], group["role_id"]
            if role == "character":
                sid = group.get("subject_id", role_id)
                aliases[f"<Character {role_id}>"] = f"<Subject {sid}>"
                report.append(f"<Character {role_id}> -> <Subject {sid}>: {group['name']} -> {', '.join(ls)}")
                definitions.append(f"<Subject {sid}> is one person shown in {' and '.join(ls)}.")
            elif role == "outfit":
                outfit_aliases[f"<Outfit {role_id}>"] = " and ".join(ls)
                report.append(f"<Outfit {role_id}>: {group['name']} -> {', '.join(ls)}")
                definitions.append(f"{' and '.join(ls)} supplies the outfit reference.")
            elif role == "motion":
                aliases[f"<Motion {role_id}>"] = " and ".join(ls)
                report.append(f"<Motion {role_id}>: {group['name']} -> {', '.join(ls)}")
                definitions.extend(f"{lbl} supplies motion." for lbl in ls)
            else:
                report.append(f"{role} {role_id}: {group['name']} -> {', '.join(ls)}")
                definitions.extend(f"{lbl} supplies a {role} reference." for lbl in ls)

        if not prompt.strip():
            raise ValueError("Enter a shot prompt.")
        if cls.is_raw_prompt(prompt):
            if not allow_raw_prompt:
                raise ValueError(
                    "Structured H3 prompt detected. Enable Allow Raw Prompt to pass it through unchanged, "
                    "or enter a shot instruction."
                )
            return prompt, blocks, items, "\n".join(report)

        text = prompt.strip()
        for alias, actual in {**aliases, **outfit_aliases}.items():
            text = text.replace(alias, actual)
        if auto_outfit and len(outfit_aliases) == 1:
            outfit_val = next(iter(outfit_aliases.values()))
            if outfit_val not in text:
                text = text.rstrip(" .") + f", wearing the outfit in {outfit_val}."
        soundscape = (
            "Follow the shot instruction for referenced audio, speech and music."
            if counters["audio"]
            else "No dialogue."
        )
        music = (
            "Use referenced music only as requested in the shot instruction."
            if counters["audio"]
            else "No music is requested."
        )
        compiled = (
            "subject_definitions:\n"
            + "\n".join(definitions)
            + "\n\nsummary:\n"
            + text
            + "\n\nretention_analysis:\nPreserve referenced subjects."
            + "\n\ndetailed_description:\n"
            + text
            + "\n\noverall_soundscape:\n"
            + soundscape
            + "\n\nnon_diegetic_music:\n"
            + music
        )
        return compiled, blocks, items, "\n".join(report)


class _RecordingH3Clip:
    """Minimal Qwen3-VL stand-in producing deterministic non-text (0/2) + text (1) tags."""

    def __init__(self, channels: int = 8, *, emit_tags: bool = True, shift_media_each_call: bool = False):
        self.channels = channels
        self.emit_tags = emit_tags
        self.shift_media_each_call = shift_media_each_call
        self.tokenize_calls: list[tuple[str, dict]] = []
        self._call_index = 0

    def tokenize(self, text: str, **kwargs):
        self.tokenize_calls.append((text, kwargs))
        items = kwargs.get("minimax_ref_items") or []
        media_tokens = sum(
            2 if item["type"] == "image" else (len(item.get("timestamps", ())) if item["type"] == "video" else 1)
            for item in items
        )
        text_tokens = max(1, len(text.split()))
        call_no = self._call_index
        self._call_index += 1
        return {"call_no": call_no, "media_tokens": media_tokens, "text_tokens": text_tokens}

    def encode_from_tokens_scheduled(self, tokens: dict):
        call_no = tokens["call_no"]
        lead_sys = 1 + (call_no if self.shift_media_each_call else 0)
        media = tokens["media_tokens"]
        text_len = tokens["text_tokens"]
        total = lead_sys + media + text_len
        context = torch.full((1, total, self.channels), float(call_no + 1))
        meta = {}
        if self.emit_tags:
            tags = torch.cat([
                torch.zeros(lead_sys, dtype=torch.long),
                torch.full((media,), 2, dtype=torch.long),
                torch.ones(text_len, dtype=torch.long),
            ])
            meta["minimax_token_tags"] = tags
        return [[context, meta]]


def _mixed_references(*, video_frames: int = 175, include_video: bool = True, include_audio: bool = True) -> dict:
    img_a = torch.full((1, 24, 1, 4, 4), 1.0)
    img_b = torch.full((1, 24, 1, 4, 4), 2.0)
    vis_a = torch.full((1, 32, 32, 3), 0.25)
    vis_b = torch.full((1, 32, 32, 3), 0.50)
    groups = [
        {
            "role": "character",
            "role_id": 1,
            "subject_id": 1,
            "name": "violet",
            "target": "h3",
            "source_target": "h3_video",
            "encoder_class": "fake.MiniMaxH3VideoVAE",
            "source_file": "characters/violet.safetensors",
            "entries": [
                {"kind": "image", "latent": img_a, "vision": vis_a},
                {"kind": "image", "latent": img_b, "vision": vis_b},
            ],
        },
    ]
    if include_video:
        vid_t = 2 + ((video_frames - 5) // 17) * 5
        indices = list(range(0, video_frames, 12))
        groups.append({
            "role": "motion",
            "role_id": 1,
            "name": "sparring",
            "target": "h3_video",
            "source_target": "h3_video",
            "encoder_class": "fake.MiniMaxH3VideoVAE",
            "source_file": "motion/sparring.safetensors",
            "entries": [
                {
                    "kind": "video",
                    "latent": torch.full((1, 24, vid_t, 4, 4), 3.0),
                    "vision": torch.full((len(indices), 32, 32, 3), 0.75),
                    "timestamps": [i / 24.0 for i in indices],
                    "frame_count": video_frames,
                    "fps": 24.0,
                    "original_resampled_frames": video_frames,
                    "frame_policy": "pad final frame",
                }
            ],
        })
    if include_audio:
        groups.append({
            "role": "audio",
            "role_id": 1,
            "name": "voice_violet",
            "target": "h3_video",
            "source_target": "h3_video",
            "encoder_class": "fake.MiniMaxH3AudioVAE",
            "source_file": "audio/voice_violet.safetensors",
            "entries": [
                {
                    "kind": "audio",
                    "audio_latent": torch.full((1, 32, 2, 12), 4.0),
                    "ref_audio_t": 12,
                    "duration_seconds": 0.3,
                    "source_sample_rate": 32000,
                    "vae_sample_rate": 32000,
                }
            ],
        })
    return {"target": "h3_video" if (include_video or include_audio) else "h3", "groups": groups}


class _CondBox:
    def __init__(self, cond):
        self.cond = cond

    def _copy_with(self, cond):
        return _CondBox(cond)


# ---------------------------------------------------------------------------
# Test 1: Multi-beat mixed image+video+audio shared blocks & zero VAE calls
# ---------------------------------------------------------------------------
def test_refpack_pipe_encodes_all_beats_with_shared_blocks_and_no_vae(monkeypatch):
    nodes = _import_nodes(monkeypatch)
    schema = nodes.H3ForgeRefPackPipePrompt.INPUT_TYPES()
    all_sockets = {**schema["required"], **schema["optional"]}
    assert not any(spec[0] == "VAE" for spec in all_sockets.values())
    assert "vae" not in all_sockets and "audio_vae" not in all_sockets

    refs = _mixed_references(video_frames=73)
    clip = _RecordingH3Clip()
    combined, latent, details = encode_refpack_pipe_prompt(
        clip=clip,
        references=refs,
        prompt="<Character 1> enters | <Character 1> draws a silver dagger and steps forward | <Character 1> pauses",
        width=1344,
        height=768,
        length=124,
        global_prompt="Warm dusk courtyard lighting.",
        segment_durations="2,5,3",
        h3_core=_FakeH3RefPacksCore,
        empty_av_latent=_fake_empty_av_latent,
    )

    assert len(clip.tokenize_calls) == 3
    first_items = clip.tokenize_calls[0][1]["minimax_ref_items"]
    assert [item["type"] for item in first_items] == ["image", "image", "video", "audio"]
    for _, kwargs in clip.tokenize_calls[1:]:
        assert kwargs["minimax_ref_items"] == first_items
        for a, b in zip(first_items, kwargs["minimax_ref_items"]):
            if "data" in a:
                assert a["data"] is b["data"]

    meta = combined[0][1]
    blocks = meta["minimax_refs"]
    assert [b["kind"] for b in blocks] == ["image", "image", "video", "audio"]
    assert blocks[0]["latent"] is refs["groups"][0]["entries"][0]["latent"]
    assert blocks[1]["latent"] is refs["groups"][0]["entries"][1]["latent"]
    assert blocks[2]["latent"] is refs["groups"][1]["entries"][0]["latent"]
    assert blocks[3]["audio_latent"] is refs["groups"][2]["entries"][0]["audio_latent"]

    segments = meta["h3forge_prompt_segments"]
    assert len(segments) == 3
    lengths = [seg.shape[1] for seg in segments]
    assert lengths[1] > lengths[0] and lengths[1] > lengths[2]
    assert meta["h3forge_prompt_segment_count"] == 3
    assert meta["h3forge_prompt_segment_durations"] == (Fraction(2), Fraction(5), Fraction(3))

    audit = meta["bexplains_refpacks"]
    assert audit["version"] == 1
    assert len(audit["prompts"]) == 3
    assert audit["prompt"] == audit["prompts"][0]
    assert all("Warm dusk courtyard lighting." in text for text in audit["prompts"])
    assert "segments: 3" in details and "canvas: 1344x768" in details and "124" in details
    assert latent["samples"].tensors[0].shape == (1, 24, 37, 48, 84)


def test_refpack_pipe_isolates_tokenizer_item_mutations_across_beats():
    refs = _mixed_references(video_frames=73)
    observed_snapshots = []

    class _MutatingClip(_RecordingH3Clip):
        def tokenize(self, text: str, **kwargs):
            items = kwargs["minimax_ref_items"]
            observed_snapshots.append([
                (dict(item), item.get("data"), list(item["timestamps"]) if "timestamps" in item else None)
                for item in items
            ])
            tokens = super().tokenize(text, **kwargs)
            # Mutate the outer list, per-item dict, and nested timestamps list in place.
            items[0]["mutated_by_tokenizer"] = True
            items[2]["timestamps"].clear()
            items.append({"type": "corrupted"})
            return tokens

    clip = _MutatingClip()
    encode_refpack_pipe_prompt(
        clip=clip,
        references=refs,
        prompt="<Character 1> enters | <Character 1> walks | <Character 1> exits",
        width=768,
        height=448,
        length=73,
        h3_core=_FakeH3RefPacksCore,
        empty_av_latent=_fake_empty_av_latent,
    )
    assert len(observed_snapshots) == 3
    first = observed_snapshots[0]
    for later in observed_snapshots[1:]:
        assert len(later) == len(first) == 4
        for (d0, t0, ts0), (di, ti, tsi) in zip(first, later):
            assert "mutated_by_tokenizer" not in di
            assert di.keys() == d0.keys()
            assert ti is t0
            assert tsi == ts0


# ---------------------------------------------------------------------------
# Test 2: allow_raw_prompt=False vs True preserving dialogue & music
# ---------------------------------------------------------------------------
def test_refpack_pipe_raw_prompt_preserves_dialogue_and_music_sections():
    refs = _mixed_references(include_video=False, include_audio=False)
    global_anchor = "subject_definitions:\n<Subject 1> is one person shown in <Picture 1> and <Picture 2>."
    beat_1 = (
        "summary:\n<Subject 1> speaks in the hall.\n\n"
        "detailed_description:\nMedium close-up of <Subject 1> turning toward camera.\n\n"
        "overall_soundscape:\nClear female voice: 'Hold the ridge.'\n\n"
        "non_diegetic_music:\nLow solo cello ostinato."
    )
    beat_2 = (
        "summary:\n<Subject 1> answers quietly.\n\n"
        "detailed_description:\nTight shot as torchlight flickers across <Subject 1>.\n\n"
        "overall_soundscape:\nClear female voice: 'Not one step back.'\n\n"
        "non_diegetic_music:\nStrings swell gently with distant brass."
    )
    pipe_prompt = f"{beat_1} | {beat_2}"

    # Default allow_raw_prompt=False rejects structured H3 prompts before CLIP runs.
    clip_rejected = _RecordingH3Clip()
    with pytest.raises(ValueError, match="Enable Allow Raw Prompt"):
        encode_refpack_pipe_prompt(
            clip=clip_rejected,
            references=refs,
            prompt=pipe_prompt,
            width=768,
            height=448,
            length=73,
            global_prompt=global_anchor,
            allow_raw_prompt=False,
            h3_core=_FakeH3RefPacksCore,
            empty_av_latent=_fake_empty_av_latent,
        )
    assert clip_rejected.tokenize_calls == []

    # allow_raw_prompt=True passes composed global_prompt + beat verbatim with refs intact.
    clip_raw = _RecordingH3Clip()
    combined, _, _ = encode_refpack_pipe_prompt(
        clip=clip_raw,
        references=refs,
        prompt=pipe_prompt,
        width=768,
        height=448,
        length=73,
        global_prompt=global_anchor,
        allow_raw_prompt=True,
        h3_core=_FakeH3RefPacksCore,
        empty_av_latent=_fake_empty_av_latent,
    )
    assert len(clip_raw.tokenize_calls) == 2
    sent_texts = [text for text, _ in clip_raw.tokenize_calls]
    assert sent_texts == [f"{global_anchor}\n\n{beat_1}", f"{global_anchor}\n\n{beat_2}"]
    for text in sent_texts:
        assert "overall_soundscape:" in text and "non_diegetic_music:" in text
        assert "No dialogue." not in text and "No music is requested." not in text
    assert clip_raw.tokenize_calls[0][1]["minimax_ref_items"] == clip_raw.tokenize_calls[1][1]["minimax_ref_items"]
    assert [b["kind"] for b in combined[0][1]["minimax_refs"]] == ["image", "image"]

    # Plain non-section text compiles identically regardless of allow_raw_prompt.
    clip_a, clip_b = _RecordingH3Clip(), _RecordingH3Clip()
    encode_refpack_pipe_prompt(
        clip=clip_a, references=refs, prompt="<Character 1> walks | <Character 1> stops",
        width=768, height=448, length=73, allow_raw_prompt=False,
        h3_core=_FakeH3RefPacksCore, empty_av_latent=_fake_empty_av_latent,
    )
    encode_refpack_pipe_prompt(
        clip=clip_b, references=refs, prompt="<Character 1> walks | <Character 1> stops",
        width=768, height=448, length=73, allow_raw_prompt=True,
        h3_core=_FakeH3RefPacksCore, empty_av_latent=_fake_empty_av_latent,
    )
    assert [t for t, _ in clip_a.tokenize_calls] == [t for t, _ in clip_b.tokenize_calls]


# ---------------------------------------------------------------------------
# Test 3: Long video windowing (compress_motion=False vs True), no mutation
# ---------------------------------------------------------------------------
def test_refpack_pipe_windows_long_video_refs_and_respects_compress_motion():
    refs = _mixed_references(video_frames=175, include_video=True, include_audio=False)
    orig_entry = refs["groups"][1]["entries"][0]
    orig_latent = orig_entry["latent"]
    orig_vision = orig_entry["vision"]
    orig_timestamps = list(orig_entry["timestamps"])
    assert orig_latent.shape[2] == 52 and orig_vision.shape[0] == 15

    # Default compress_motion=False slices 175-frame video to 73-frame leading window (T=22, 7 vision frames).
    clip_windowed = _RecordingH3Clip()
    cond_win, _, details_win = encode_refpack_pipe_prompt(
        clip=clip_windowed,
        references=refs,
        prompt="<Character 1> trains with <Motion 1> | <Character 1> finishes <Motion 1>",
        width=768,
        height=448,
        length=73,
        compress_motion=False,
        h3_core=_FakeH3RefPacksCore,
        empty_av_latent=_fake_empty_av_latent,
    )
    vid_block = next(b for b in cond_win[0][1]["minimax_refs"] if b["kind"] == "video")
    vid_item = next(i for i in clip_windowed.tokenize_calls[0][1]["minimax_ref_items"] if i["type"] == "video")
    assert vid_block["latent"].shape[2] == 22 and vid_block["latent_t"] == 22
    assert vid_item["data"].shape[0] == 7 and len(vid_item["timestamps"]) == 7
    assert "native leading window" in details_win
    assert "175 source frames -> 73 reference frames used" in details_win
    # Caller's references dict is completely unmutated.
    assert orig_entry["latent"] is orig_latent and orig_entry["latent"].shape[2] == 52
    assert orig_entry["vision"] is orig_vision and orig_entry["vision"].shape[0] == 15
    assert orig_entry["timestamps"] == orig_timestamps and orig_entry["frame_count"] == 175

    # compress_motion=True retains full T=52 latent and all 15 vision frames.
    clip_full = _RecordingH3Clip()
    cond_full, _, details_full = encode_refpack_pipe_prompt(
        clip=clip_full,
        references=refs,
        prompt="<Character 1> trains with <Motion 1> | <Character 1> finishes <Motion 1>",
        width=768,
        height=448,
        length=73,
        compress_motion=True,
        h3_core=_FakeH3RefPacksCore,
        empty_av_latent=_fake_empty_av_latent,
    )
    vid_block_full = next(b for b in cond_full[0][1]["minimax_refs"] if b["kind"] == "video")
    vid_item_full = next(i for i in clip_full.tokenize_calls[0][1]["minimax_ref_items"] if i["type"] == "video")
    assert vid_block_full["latent"].shape[2] == 52 and vid_block_full["latent_t"] == 52
    assert vid_item_full["data"].shape[0] == 15 and len(vid_item_full["timestamps"]) == 15
    assert "Compress Motion — complete source clips" in details_full
    assert orig_entry["latent"].shape[2] == 52 and orig_entry["frame_count"] == 175


# ---------------------------------------------------------------------------
# Test 4: Foreign Flux 2 / LTXV pack rejection before CLIP & latent alloc
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("foreign_target,pack_name", [("flux2", "flux_hero"), ("ltxv", "ltx_motion")])
def test_refpack_pipe_rejects_foreign_pack_before_clip_runs(foreign_target, pack_name):
    foreign_refs = {
        "target": foreign_target,
        "groups": [
            {
                "role": "character",
                "role_id": 1,
                "name": pack_name,
                "target": foreign_target,
                "entries": [{"kind": "image", "latent": torch.zeros(1, 16, 1, 4, 4), "vision": torch.zeros(1, 32, 32, 3)}],
            }
        ],
    }
    clip = _RecordingH3Clip()
    alloc_calls = []

    def fail_if_alloc(*args):
        alloc_calls.append(args)
        return _fake_empty_av_latent(*args)

    with pytest.raises(ValueError, match=f"Pack '{pack_name}' is for {foreign_target}.*Re-encode it using an H3 VAE"):
        encode_refpack_pipe_prompt(
            clip=clip,
            references=foreign_refs,
            prompt="beat 1 | beat 2",
            width=768,
            height=448,
            length=73,
            h3_core=_FakeH3RefPacksCore,
            empty_av_latent=fail_if_alloc,
        )
    assert clip.tokenize_calls == []
    assert alloc_calls == []

    # Empty bundle also fails fast before CLIP or latent allocation.
    for empty in (None, {}, {"target": None, "groups": []}):
        with pytest.raises(ValueError, match="non-empty BEXPLAINS_REFERENCES"):
            validate_h3_references(empty)

    # Invalid canvas dimensions (including non-multiple-of-32 like 1360x752) / lengths fail fast before CLIP runs.
    valid_refs = _mixed_references(include_video=False, include_audio=False)
    for bad_w, bad_h, bad_l in (
        (48, 448, 73),
        (70, 448, 73),
        (1360, 752, 73),
        (768, 464, 73),
        (768, 448, 4),
        (768, 448, True),
    ):
        with pytest.raises(ValueError):
            encode_refpack_pipe_prompt(
                clip=clip, references=valid_refs, prompt="beat 1",
                width=bad_w, height=bad_h, length=bad_l,
                h3_core=_FakeH3RefPacksCore, empty_av_latent=fail_if_alloc,
            )
    assert clip.tokenize_calls == []
    assert alloc_calls == []

    # Non-MiniMax CLIP lacking minimax_token_tags is rejected clearly.
    tagless_clip = _RecordingH3Clip(emit_tags=False)
    with pytest.raises(ValueError, match="native H3 token tags"):
        encode_refpack_pipe_prompt(
            clip=tagless_clip, references=valid_refs, prompt="beat 1 | beat 2",
            width=768, height=448, length=73,
            h3_core=_FakeH3RefPacksCore, empty_av_latent=_fake_empty_av_latent,
        )


# ---------------------------------------------------------------------------
# Test 5: Non-text token tag invariant + full context-window & BeatRefMods run
# ---------------------------------------------------------------------------
def test_refpack_pipe_preserves_non_text_token_tag_invariant_and_runs_through_context_windows(monkeypatch):
    fake_minimax.install(monkeypatch)
    refs = _mixed_references(video_frames=73, include_video=True, include_audio=True)

    # Mismatched non-text token tag positions across beats must be rejected.
    broken_clip = _RecordingH3Clip(shift_media_each_call=True)
    with pytest.raises(ValueError, match="different MiniMax token tags"):
        encode_refpack_pipe_prompt(
            clip=broken_clip,
            references=refs,
            prompt="<Character 1> enters | <Character 1> speaks loudly now",
            width=64,
            height=64,
            length=124,
            h3_core=_FakeH3RefPacksCore,
            empty_av_latent=_fake_empty_av_latent,
        )

    # Valid multi-beat RefPack conditioning with distinct text lengths.
    clip = _RecordingH3Clip(channels=8)
    combined, latent, _ = encode_refpack_pipe_prompt(
        clip=clip,
        references=refs,
        prompt="<Character 1> walks | <Character 1> turns toward the arched stone doorway and speaks clearly",
        width=64,
        height=64,
        length=124,
        h3_core=_FakeH3RefPacksCore,
        empty_av_latent=_fake_empty_av_latent,
    )
    primary_ctx, meta = combined[0]
    tags_0, tags_1 = meta["h3forge_prompt_segment_tags"]
    assert tags_0.numel() != tags_1.numel()
    for tag_val in (0, 2):
        assert torch.equal(torch.where(tags_0 == tag_val)[0], torch.where(tags_1 == tag_val)[0])

    video_x, audio_x = latent["samples"].tensors
    total_t, latent_h, latent_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
    audio_t = audio_x.shape[-1]
    assert total_t == 37

    refpack_blocks = meta["minimax_refs"]
    assert all(not b.get("refmod") for b in refpack_blocks)

    def _run_extra_conds(blocks):
        def base_extra_conds(**kw):
            cond_video = [b["latent"] for b in blocks if "latent" in b]
            cond_audio = [b["audio_latent"] for b in blocks if b.get("audio_latent") is not None]
            layout = PackedLayout(
                primary_ctx.shape[1], total_t, latent_h, latent_w, audio_t, refs=blocks,
            )
            return {
                "c_crossattn": _CondBox(primary_ctx),
                "minimax_payload": _CondBox({
                    "refs": blocks,
                    "cond_video_latents": cond_video,
                    "cond_audio_latents": cond_audio,
                    "layout": layout,
                }),
            }

        extra = make_segmented_extra_conds(
            base_extra_conds,
            SimpleNamespace(get_dtype_inference=lambda: primary_ctx.dtype),
            SimpleNamespace(preprocess_text_embeds=lambda t: t),
        )
        return extra(
            device="cpu",
            prompt_type="positive",
            h3forge_prompt_segments=meta["h3forge_prompt_segments"],
            h3forge_prompt_segment_tags=meta["h3forge_prompt_segment_tags"],
            h3forge_prompt_segment_durations=meta["h3forge_prompt_segment_durations"],
        )

    class _Executor:
        class_obj = SimpleNamespace(patch_size=(1, 2, 2))

        def __init__(self, fn):
            self._fn = fn

        def __call__(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    # 1) Pure RefPack multi-window execution through make_segmented_extra_conds + make_context_wrapper.
    prepared = _run_extra_conds(refpack_blocks)
    payload = prepared["minimax_payload"].cond
    seen = []

    def run_pure(local_x, timestep, text, opts, **kwargs):
        local_payload = kwargs["minimax_payload"]
        beat = int(text[0, 0, 0]) - 1
        assert local_payload["layout"].signature[0] == text.shape[1]
        assert local_payload["text_token_tags"].numel() == text.shape[1]
        assert local_payload["refs"] is refpack_blocks
        seen.append((beat, text.shape[1], len(local_payload["refs"])))
        return [torch.full_like(local_x[0], float(beat + 1)), torch.full_like(local_x[1], float(beat + 1))]

    options = {"sigmas": torch.tensor([1.0]), "sample_sigmas": torch.tensor([1.0, 0.0])}
    out_v, out_a = make_context_wrapper(ContextPolicy(25, 8, False))(
        _Executor(run_pure), [video_x, audio_x], torch.tensor([1000]), primary_ctx, options, minimax_payload=payload,
    )
    assert {beat for beat, _, _ in seen} == {0, 1}
    assert all(ref_count == len(refpack_blocks) for _, _, ref_count in seen)
    assert out_v.shape == video_x.shape and out_a.shape == audio_x.shape

    # 2) Composition with H3ForgeBeatRefMods: unmarked RefPack blocks persist in every window
    #    while marked RefMod blocks filter cleanly per beat.
    lake_mod = {"kind": "image", "latent_h": 4, "latent_w": 4, "latent": torch.full((1, 24, 1, 4, 4), 11.0), "refmod": True}
    hall_mod = {"kind": "image", "latent_h": 4, "latent_w": 4, "latent": torch.full((1, 24, 1, 4, 4), 22.0), "refmod": True}
    combined_blocks = list(refpack_blocks) + [lake_mod, hall_mod]
    prepared_with_mods = _run_extra_conds(combined_blocks)
    payload_with_mods = prepared_with_mods["minimax_payload"].cond

    loaded_mods = [
        (SimpleNamespace(name="lake", path="", kind="image", latent_h=4, latent_w=4), 1.0),
        (SimpleNamespace(name="hall", path="", kind="image", latent_h=4, latent_w=4), 1.0),
    ]
    spec = parse_beat_refs("lake | hall", loaded_mods)
    seen_mods = []

    def run_with_mods(local_x, timestep, text, opts, **kwargs):
        local_payload = kwargs["minimax_payload"]
        beat = int(text[0, 0, 0]) - 1
        active = local_payload["refs"]
        # All 4 unmarked RefPack blocks stay in every window.
        assert active[:4] == refpack_blocks
        assert len(active) == 5
        seen_mods.append((beat, float(active[4]["latent"].flatten()[0])))
        return [torch.ones_like(local_x[0]), torch.ones_like(local_x[1])]

    mod_options = {**options, BEAT_REFS_KEY: spec}
    make_context_wrapper(ContextPolicy(25, 8, False))(
        _Executor(run_with_mods),
        [video_x, audio_x],
        torch.tensor([1000]),
        primary_ctx,
        mod_options,
        minimax_payload=payload_with_mods,
    )
    assert {beat for beat, _ in seen_mods} == {0, 1}
    for beat, marker in seen_mods:
        assert marker == (11.0 if beat == 0 else 22.0)


# ---------------------------------------------------------------------------
# Test 6: Zero import-time dependency, node registration, lazy core resolution
# ---------------------------------------------------------------------------
def test_refpack_pipe_lazy_import_and_node_registration(monkeypatch):
    # Ensure no RefPacks modules or Comfy nodes mappings exist in sys.modules.
    for mod_name in list(sys.modules):
        if "refpack" in mod_name.lower() and not mod_name.startswith("h3forge") and mod_name != __name__:
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.delitem(sys.modules, "nodes", raising=False)

    nodes = _import_nodes(monkeypatch)
    assert "H3ForgeRefPackPipePrompt" in nodes.NODE_CLASS_MAPPINGS
    assert nodes.NODE_CLASS_MAPPINGS["H3ForgeRefPackPipePrompt"] is nodes.H3ForgeRefPackPipePrompt
    assert nodes.NODE_DISPLAY_NAME_MAPPINGS["H3ForgeRefPackPipePrompt"] == "H3 Forge — RefPack Pipe Timeline Prompt"
    assert nodes.H3ForgeRefPackPipePrompt.CATEGORY == "conditioning/minimax"
    assert nodes.H3ForgeRefPackPipePrompt.RETURN_TYPES == ("CONDITIONING", "LATENT", "STRING")
    assert nodes.H3ForgeRefPackPipePrompt.RETURN_NAMES == ("positive", "LATENT", "reference_map")
    assert nodes.H3ForgeRefPackPipePrompt.FUNCTION == "encode"
    required = nodes.H3ForgeRefPackPipePrompt.INPUT_TYPES()["required"]
    assert required["width"][1]["step"] == 32 and required["height"][1]["step"] == 32

    # Dynamic __getattr__ proxy modules like torch.ops must never false-match.
    assert "torch.ops" in sys.modules
    # Without RefPacks installed, resolve_h3_refpacks_core and node.encode raise clear RuntimeError.
    with pytest.raises(RuntimeError, match="ComfyUI-RefPacks and ComfyUI-MiniMax-H3-RefPacks"):
        resolve_h3_refpacks_core()

    clip = _RecordingH3Clip()
    with pytest.raises(RuntimeError, match="ComfyUI-RefPacks and ComfyUI-MiniMax-H3-RefPacks"):
        nodes.H3ForgeRefPackPipePrompt().encode(
            clip=clip,
            references=_mixed_references(include_video=False, include_audio=False),
            prompt="beat 1 | beat 2",
            width=768,
            height=448,
            length=73,
        )
    assert clip.tokenize_calls == []

    # Lazy lookup via nodes.NODE_CLASS_MAPPINGS works under arbitrary custom-node folder names.
    for node_id in ("BExplainsH3RefPackConditioning", "BExplainsRefPackToH3"):
        fake_pkg = f"custom_dir_{node_id.lower()}"
        fake_core_mod = types.ModuleType(f"{fake_pkg}.core")
        fake_core_mod.assemble = _FakeH3RefPacksCore.assemble
        fake_core_mod.reference_window = _FakeH3RefPacksCore.reference_window
        fake_core_mod.RAW_PROMPT_SECTIONS = _FakeH3RefPacksCore.RAW_PROMPT_SECTIONS
        fake_core_mod.VERSION = _FakeH3RefPacksCore.VERSION
        fake_node_cls = type(node_id, (), {"__module__": f"{fake_pkg}.nodes"})
        fake_nodes_mod = types.ModuleType("nodes")
        fake_nodes_mod.NODE_CLASS_MAPPINGS = {node_id: fake_node_cls}
        monkeypatch.setitem(sys.modules, f"{fake_pkg}.core", fake_core_mod)
        monkeypatch.setitem(sys.modules, "nodes", fake_nodes_mod)
        assert resolve_h3_refpacks_core() is fake_core_mod
        monkeypatch.delitem(sys.modules, f"{fake_pkg}.core")
        monkeypatch.delitem(sys.modules, "nodes")

    # Fallback lookup scans sys.modules when nodes.NODE_CLASS_MAPPINGS is absent.
    fallback_core = types.ModuleType("unregistered_h3_refpacks.core")
    fallback_core.assemble = _FakeH3RefPacksCore.assemble
    fallback_core.reference_window = _FakeH3RefPacksCore.reference_window
    fallback_core.RAW_PROMPT_SECTIONS = _FakeH3RefPacksCore.RAW_PROMPT_SECTIONS
    fallback_core.VERSION = _FakeH3RefPacksCore.VERSION
    monkeypatch.setitem(sys.modules, "unregistered_h3_refpacks.core", fallback_core)
    assert resolve_h3_refpacks_core() is fallback_core


# ---------------------------------------------------------------------------
# Test 7: Real cross-repo end-to-end test against ComfyUI-RefPacks 1.2.0 +
#         ComfyUI-MiniMax-H3-RefPacks 1.1.3 (.references.safetensors round-trip)
# ---------------------------------------------------------------------------
def _find_sibling_refpacks():
    parent = Path(__file__).resolve().parents[2]
    refpacks_dir = next(
        (parent / name for name in ("ComfyUI-RefPacks", "BExplains_RefPacks", "bexplains-refpacks")
         if (parent / name / "storage.py").is_file()),
        None,
    )
    h3_refpacks_dir = next(
        (parent / name for name in ("ComfyUI-MiniMax-H3-RefPacks", "BExplains_H3_RefPacks")
         if (parent / name / "core.py").is_file()),
        None,
    )
    return refpacks_dir, h3_refpacks_dir


def test_refpack_pipe_real_cross_repo_safetensors_roundtrip(monkeypatch, tmp_path):
    pytest.importorskip("safetensors")
    pytest.importorskip("numpy")
    refpacks_dir, h3_refpacks_dir = _find_sibling_refpacks()
    if refpacks_dir is None or h3_refpacks_dir is None:
        pytest.skip("sibling ComfyUI-RefPacks and ComfyUI-MiniMax-H3-RefPacks checkouts not present")

    # Stub minimal ComfyUI host modules required to import the real packages on CPU.
    nodes = _import_nodes(monkeypatch)
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.models_dir = str(tmp_path / "models")
    folder_paths.add_model_folder_path = lambda *args: None
    folder_paths.get_filename_list = lambda *args: []
    folder_paths.get_folder_paths = lambda *args: [str(refpacks_dir.parent)]
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)

    comfy_utils = types.ModuleType("comfy.utils")
    comfy_utils.common_upscale = lambda samples, w, h, method, crop: samples
    comfy_mm = types.ModuleType("comfy.model_management")
    comfy_mm.intermediate_device = lambda: torch.device("cpu")
    sys.modules["comfy"].utils = comfy_utils
    sys.modules["comfy"].model_management = comfy_mm
    monkeypatch.setitem(sys.modules, "comfy.utils", comfy_utils)
    monkeypatch.setitem(sys.modules, "comfy.model_management", comfy_mm)

    comfy_extras = types.ModuleType("comfy_extras")
    comfy_extras.__path__ = []
    minimax_h3 = types.ModuleType("comfy_extras.nodes_minimax_h3")
    minimax_h3._empty_av_latent = _fake_empty_av_latent
    monkeypatch.setitem(sys.modules, "comfy_extras", comfy_extras)
    monkeypatch.setitem(sys.modules, "comfy_extras.nodes_minimax_h3", minimax_h3)

    before_modules = set(sys.modules)
    try:
        rp_spec = importlib.util.spec_from_file_location(
            "real_bexplains_refpacks_pkg",
            refpacks_dir / "__init__.py",
            submodule_search_locations=[str(refpacks_dir)],
        )
        rp_pkg = importlib.util.module_from_spec(rp_spec)
        sys.modules[rp_spec.name] = rp_pkg
        rp_spec.loader.exec_module(rp_pkg)

        h3_spec = importlib.util.spec_from_file_location(
            "real_bexplains_h3_refpacks_pkg",
            h3_refpacks_dir / "__init__.py",
            submodule_search_locations=[str(h3_refpacks_dir)],
        )
        h3_pkg = importlib.util.module_from_spec(h3_spec)
        sys.modules[h3_spec.name] = h3_pkg
        h3_spec.loader.exec_module(h3_pkg)

        rp_core = sys.modules["bexplains_refpacks.core"]
        rp_storage = sys.modules["bexplains_refpacks.storage"]
        h3_core = sys.modules[h3_spec.name + ".core"]

        # Register the real upstream node class in stubbed ComfyUI nodes.NODE_CLASS_MAPPINGS
        # so resolve_h3_refpacks_core() finds the real core module lazily with h3_core=None.
        comfy_nodes = types.ModuleType("nodes")
        comfy_nodes.NODE_CLASS_MAPPINGS = dict(h3_pkg.NODE_CLASS_MAPPINGS)
        monkeypatch.setitem(sys.modules, "nodes", comfy_nodes)
        assert resolve_h3_refpacks_core() is h3_core

        # Build a real mixed RefPack set using real add_pack, save to .references.safetensors, and reload.
        char_pack = h3_core.validate_pack({
            "format": rp_core.FORMAT,
            "version": rp_core.VERSION,
            "name": "violet_sorrengail",
            "target": "h3",
            "source_target": "h3_video",
            "encoder_class": "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE",
            "entries": [
                {"kind": "image", "latent": torch.full((1, 24, 1, 4, 4), 0.1), "vision": torch.full((1, 32, 32, 3), 0.2)},
                {"kind": "image", "latent": torch.full((1, 24, 1, 4, 4), 0.3), "vision": torch.full((1, 32, 32, 3), 0.4)},
            ],
        })
        outfit_pack = h3_core.validate_pack({
            "format": rp_core.FORMAT,
            "version": rp_core.VERSION,
            "name": "rider_leathers",
            "target": "h3",
            "source_target": "h3_video",
            "encoder_class": "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE",
            "entries": [
                {"kind": "image", "latent": torch.full((1, 24, 1, 4, 4), 0.5), "vision": torch.full((1, 32, 32, 3), 0.6)},
            ],
        })
        vid_indices = list(range(0, 175, 12))
        video_pack = h3_core.validate_pack({
            "format": rp_core.FORMAT,
            "version": rp_core.VERSION,
            "name": "parapet_walk",
            "target": "h3_video",
            "source_target": "h3_video",
            "encoder_class": "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE",
            "entries": [
                {
                    "kind": "video",
                    "latent": torch.full((1, 24, 52, 4, 4), 0.7),
                    "vision": torch.full((len(vid_indices), 32, 32, 3), 0.8),
                    "timestamps": [i / 24.0 for i in vid_indices],
                    "frame_count": 175,
                    "fps": 24.0,
                    "original_resampled_frames": 175,
                    "frame_policy": "pad final frame",
                }
            ],
        })
        audio_pack = h3_core.validate_pack({
            "format": rp_core.FORMAT,
            "version": rp_core.VERSION,
            "name": "violet_voice",
            "target": "h3_video",
            "source_target": "h3_video",
            "encoder_class": "comfy.ldm.minimax.vae.MiniMaxH3AudioVAE",
            "entries": [
                {
                    "kind": "audio",
                    "audio_latent": torch.full((1, 32, 2, 40), 0.9),
                    "ref_audio_t": 40,
                    "duration_seconds": 1.0,
                    "source_sample_rate": 32000,
                    "vae_sample_rate": 32000,
                }
            ],
        })

        refs = rp_core.add_pack(char_pack, role="character")
        refs = rp_core.add_pack(outfit_pack, references=refs, role="outfit")
        refs = rp_core.add_pack(video_pack, references=refs, role="motion")
        refs = rp_core.add_pack(audio_pack, references=refs, role="audio")

        bundle_path = tmp_path / "parapet_scene.references.safetensors"
        rp_storage.save_references(refs, bundle_path)
        loaded_refs = rp_storage.load_references(bundle_path)

        # 1) Full node execution with real saved .references.safetensors, alias expansion,
        #    auto_outfit, and 175 -> 73 frame video windowing.
        clip = _RecordingH3Clip()
        combined, latent, details = nodes.H3ForgeRefPackPipePrompt().encode(
            clip=clip,
            references=loaded_refs,
            prompt="<Character 1> steps onto the stone bridge following <Motion 1> | <Character 1> speaks with <Audio 1>",
            width=768,
            height=448,
            length=73,
            global_prompt="Stormy rain at dusk.",
            segment_durations="2,3",
            auto_outfit=True,
            compress_motion=False,
            allow_raw_prompt=False,
        )
        assert len(clip.tokenize_calls) == 2
        assert clip.tokenize_calls[0][1]["minimax_ref_items"] == clip.tokenize_calls[1][1]["minimax_ref_items"]
        compiled_0, compiled_1 = (text for text, _ in clip.tokenize_calls)
        assert "<Subject 1>" in compiled_0 and "<Video 1>" in compiled_0 and "<Picture 3>" in compiled_0
        assert "<Subject 1>" in compiled_1 and "<Audio 1>" in compiled_1 and "<Picture 3>" in compiled_1
        assert "Stormy rain at dusk." in compiled_0 and "Stormy rain at dusk." in compiled_1

        blocks = combined[0][1]["minimax_refs"]
        assert [b["kind"] for b in blocks] == ["image", "image", "image", "video", "audio"]
        assert blocks[3]["latent"].shape[2] == 22 and blocks[3]["latent_t"] == 22
        assert clip.tokenize_calls[0][1]["minimax_ref_items"][3]["data"].shape[0] == 7
        # Loaded references dict remains unmutated (still T=52, 175 frames).
        assert loaded_refs["groups"][2]["entries"][0]["latent"].shape[2] == 52
        assert loaded_refs["groups"][2]["entries"][0]["frame_count"] == 175
        assert combined[0][1]["h3forge_prompt_segment_durations"] == (Fraction(2), Fraction(3))
        assert combined[0][1]["bexplains_refpacks"]["version"] == h3_core.VERSION
        assert "175 source frames -> 73 reference frames used" in details
        assert latent["samples"].tensors[0].shape == (1, 24, 22, 28, 48)

        # 2) Real allow_raw_prompt=False vs True on an image-only saved .references.safetensors bundle.
        img_only_path = tmp_path / "dialogue_scene.references.safetensors"
        rp_storage.save_references(rp_core.add_pack(char_pack, role="character"), img_only_path)
        loaded_img_only = rp_storage.load_references(img_only_path)

        raw_global = "subject_definitions:\n<Subject 1> is one person shown in <Picture 1> and <Picture 2>."
        raw_beats = (
            "summary:\n<Subject 1> whispers.\n\noverall_soundscape:\nFemale voice: 'Stay close.'\n\n"
            "non_diegetic_music:\nSoft strings."
            " | "
            "summary:\n<Subject 1> nods.\n\noverall_soundscape:\nFemale voice: 'Now.'\n\n"
            "non_diegetic_music:\nStrings rise."
        )
        with pytest.raises(ValueError, match="Enable Allow Raw Prompt"):
            nodes.H3ForgeRefPackPipePrompt().encode(
                clip=_RecordingH3Clip(),
                references=loaded_img_only,
                prompt=raw_beats,
                width=768,
                height=448,
                length=73,
                global_prompt=raw_global,
                allow_raw_prompt=False,
            )

        clip_raw = _RecordingH3Clip()
        raw_cond, _, _ = nodes.H3ForgeRefPackPipePrompt().encode(
            clip=clip_raw,
            references=loaded_img_only,
            prompt=raw_beats,
            width=768,
            height=448,
            length=73,
            global_prompt=raw_global,
            allow_raw_prompt=True,
        )
        for text, _ in clip_raw.tokenize_calls:
            assert text.startswith(raw_global + "\n\n")
            assert "overall_soundscape:" in text and "non_diegetic_music:" in text
            assert "No dialogue." not in text and "No music is requested." not in text
        assert len(raw_cond[0][1]["minimax_refs"]) == 2

        # 3) Real compress_motion=True keeps the full 175-frame video latent (T=52) & 15 vision frames.
        clip_full = _RecordingH3Clip()
        full_cond, _, full_details = nodes.H3ForgeRefPackPipePrompt().encode(
            clip=clip_full,
            references=loaded_refs,
            prompt="<Character 1> follows <Motion 1> | <Character 1> finishes",
            width=768,
            height=448,
            length=73,
            compress_motion=True,
        )
        assert full_cond[0][1]["minimax_refs"][3]["latent"].shape[2] == 52
        assert clip_full.tokenize_calls[0][1]["minimax_ref_items"][3]["data"].shape[0] == 15
        assert "Compress Motion — complete source clips" in full_details

        # 4) Foreign Flux 2 pack saved & loaded via real ComfyUI-RefPacks/storage.py is rejected before CLIP runs.
        flux_pack = {
            "format": rp_core.FORMAT,
            "version": rp_core.VERSION,
            "name": "flux_character",
            "target": "flux2",
            "source_target": "flux2",
            "entries": [
                {"kind": "image", "latent": torch.zeros(1, 16, 1, 4, 4), "vision": torch.full((1, 32, 32, 3), 0.5)},
            ],
        }
        flux_path = tmp_path / "flux_scene.references.safetensors"
        rp_storage.save_references(rp_core.add_pack(flux_pack, role="character"), flux_path)
        loaded_flux = rp_storage.load_references(flux_path)
        clip_flux = _RecordingH3Clip()
        with pytest.raises(ValueError, match="Re-encode it using an H3 VAE"):
            nodes.H3ForgeRefPackPipePrompt().encode(
                clip=clip_flux,
                references=loaded_flux,
                prompt="beat 1 | beat 2",
                width=768,
                height=448,
                length=73,
            )
        assert clip_flux.tokenize_calls == []
    finally:
        for mod_name in list(sys.modules):
            if mod_name not in before_modules:
                sys.modules.pop(mod_name, None)

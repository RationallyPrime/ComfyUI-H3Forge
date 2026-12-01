"""Shared-timeline adapter for pre-encoded BExplains RefPacks bundles.

Keeps zero import-time dependency on ComfyUI-RefPacks or ComfyUI-MiniMax-H3-RefPacks:
their core module is resolved lazily when the node runs. Each pipe-delimited beat is
encoded independently against the same pre-encoded reference presentation and latent
blocks, with zero VAE calls.
"""
from __future__ import annotations

import sys
import types
from typing import Any

from .prompt import (
    DEFAULT_SEGMENT_DELIMITER,
    combine_conditioning_segments,
    compose_segment_prompts,
    parse_segment_durations,
    split_pipe_prompt,
)

H3_REFPACK_FAMILIES = frozenset(("h3", "h3_image", "h3_video"))
CANVAS_MULTIPLE = 32
_CORE_ATTRS = ("assemble", "reference_window", "RAW_PROMPT_SECTIONS", "VERSION")


def _is_h3_refpacks_core(mod: Any) -> bool:
    """Check a module's own namespace without triggering dynamic __getattr__ proxies like torch.ops."""
    if not isinstance(mod, types.ModuleType):
        return False
    ns = vars(mod)
    return (
        all(attr in ns for attr in _CORE_ATTRS)
        and callable(ns["assemble"])
        and callable(ns["reference_window"])
        and isinstance(ns["RAW_PROMPT_SECTIONS"], (frozenset, set))
        and isinstance(ns["VERSION"], int)
        and not isinstance(ns["VERSION"], bool)
    )


def resolve_h3_refpacks_core(h3_core: Any = None):
    """Lazily locate the installed ComfyUI-MiniMax-H3-RefPacks core module."""
    if h3_core is not None:
        return h3_core
    comfy_nodes = sys.modules.get("nodes")
    mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", None) or {}
    for node_id in ("BExplainsH3RefPackConditioning", "BExplainsRefPackToH3"):
        cls = mappings.get(node_id)
        module_name = getattr(cls, "__module__", "") if cls is not None else ""
        if "." in module_name:
            pkg = module_name.rsplit(".", 1)[0]
            mod = sys.modules.get(pkg + ".core")
            if _is_h3_refpacks_core(mod):
                return mod
    for mod in list(sys.modules.values()):
        if _is_h3_refpacks_core(mod):
            return mod
    raise RuntimeError(
        "H3 Forge — RefPack Pipe Timeline Prompt requires ComfyUI-RefPacks and "
        "ComfyUI-MiniMax-H3-RefPacks to be installed."
    )


def validate_h3_references(references: dict) -> None:
    """Fail fast before latent allocation or Qwen3-VL encoding on empty/foreign sets."""
    if not isinstance(references, dict) or not isinstance(references.get("groups"), list) or not references["groups"]:
        raise ValueError("Connect a non-empty BEXPLAINS_REFERENCES bundle.")
    for group in references["groups"]:
        if not isinstance(group, dict):
            raise ValueError("Invalid BEXPLAINS_REFERENCES group entry.")
        family = group.get("target", group.get("source_target", "h3"))
        if family not in H3_REFPACK_FAMILIES:
            raise ValueError(
                f"Pack '{group.get('name', '?')}' is for {family}. Re-encode it using an H3 VAE."
            )


def encode_refpack_pipe_prompt(
    clip,
    references: dict,
    prompt: str,
    width: int,
    height: int,
    length: int,
    *,
    global_prompt: str = "",
    segment_durations: str = "",
    delimiter: str = DEFAULT_SEGMENT_DELIMITER,
    auto_outfit: bool = True,
    compress_motion: bool = False,
    allow_raw_prompt: bool = False,
    h3_core: Any = None,
    empty_av_latent=None,
):
    """Compile a multi-beat H3Forge timeline against one shared pre-encoded RefPack set.

    Zero VAE encode calls occur. Returns (positive_conditioning, av_latent, reference_map).
    """
    if (
        not isinstance(width, int)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or isinstance(height, bool)
        or width < 64
        or height < 64
        or width % CANVAS_MULTIPLE
        or height % CANVAS_MULTIPLE
    ):
        raise ValueError(f"H3 output width and height must be multiples of {CANVAS_MULTIPLE} (at least 64).")
    if not isinstance(length, int) or isinstance(length, bool) or length < 5:
        raise ValueError("H3 video length must be an integer >= 5 frames.")

    validate_h3_references(references)
    core = resolve_h3_refpacks_core(h3_core)

    texts = split_pipe_prompt(prompt, delimiter)
    durations = parse_segment_durations(segment_durations, len(texts))
    # Compose global_prompt before core.assemble so allow_raw_prompt=True sees
    # global_prompt + beat as one structured H3 prompt and preserves soundscape/music.
    texts = compose_segment_prompts(texts, global_prompt)

    if empty_av_latent is None:
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent as empty_av_latent
    latent, actual_length = empty_av_latent(width, height, length)
    windowed = core.reference_window(references, actual_length, compress_motion)

    compiled_texts: list[str] = []
    shared_blocks = None
    shared_items = None
    mapping = ""
    for text in texts:
        compiled, blocks, items, report = core.assemble(
            windowed,
            text,
            "h3_video",
            auto_outfit=auto_outfit,
            allow_raw_prompt=allow_raw_prompt,
        )
        compiled_texts.append(compiled)
        if shared_blocks is None:
            shared_blocks = list(blocks)
            shared_items = items
            mapping = report

    conditionings = []
    for compiled in compiled_texts:
        # Copy the outer list, per-item dicts, and timestamp lists per beat so an in-place
        # tokenizer cannot corrupt shared_items for later beats while keeping tensor identity.
        beat_items = [
            {**item, "timestamps": list(item["timestamps"])} if "timestamps" in item else dict(item)
            for item in shared_items
        ]
        tokens = clip.tokenize(compiled, minimax_ref_items=beat_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if not cond or any("minimax_token_tags" not in c[1] for c in cond):
            raise ValueError(
                "CLIP did not produce native H3 token tags. Load the H3 Qwen3-VL encoder with CLIPLoader type minimax."
            )
        # Keep per-beat metadata keys strictly uniform for combine_conditioning_segments.
        cond = [[c, {**meta, "minimax_refs": list(shared_blocks)}] for c, meta in cond]
        conditionings.append(cond)

    combined = combine_conditioning_segments(conditionings, durations)
    # Attach BExplains audit payload on the combined primary entry after segment verification.
    combined[0][1]["bexplains_refpacks"] = {
        "version": core.VERSION,
        "reference_map": mapping,
        "prompt": compiled_texts[0],
        "prompts": tuple(compiled_texts),
    }

    policy_line = (
        "Reference policy: Compress Motion — complete source clips"
        if compress_motion
        else "Reference policy: native leading window, capped at output length"
    )
    video_lines = [
        f"{group['name']}: {entry.get('source_frame_count', entry.get('frame_count', 'unknown'))} "
        f"source frames -> {entry.get('frame_count', 'unknown')} reference frames used"
        for group in windowed["groups"]
        for entry in group["entries"]
        if entry.get("kind") == "video"
    ]
    report_lines = [mapping, policy_line, *video_lines]
    details = (
        "\n".join(report_lines)
        + f"\nsegments: {len(compiled_texts)}\n"
        + f"output frames: {actual_length} ({actual_length / 24.0:.3f}s at 24 fps)\n"
        + f"canvas: {width}x{height}"
    )
    return combined, latent, details

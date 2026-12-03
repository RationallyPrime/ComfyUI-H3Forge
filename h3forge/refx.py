"""RefX: one reference builder that produces either a RefPack group or a RefMod.

The settings that matter for a reference (role, image order, white cut, size, the
sentence that anchors identity) live on one node. The encoding itself is delegated, at
run time, to the two third-party packs:

* RefPack  -> ComfyUI-MiniMax-H3-RefPacks (``BExplainsH3EncodeImages``) and
              ComfyUI-RefPacks (``BExplainsAddRefPack``). Text-addressable: the shot prompt
              names the reference by its alias.
* RefMod   -> ComfyUI-MiniMaxH3Mod (``MiniMaxH3RefModExtract``): a picture latent put in
              context, with no text link. Fine for a single location.

Nothing here imports either pack at import time, so H3Forge keeps its zero-dependency
rule. Everything in this module is plain tensors and strings and runs on CPU.
"""
from __future__ import annotations

import sys
from typing import Any, Sequence

import torch
import torch.nn.functional as F

MAX_IMAGES = 8
DEFAULT_SHORT_EDGE = 1024

ROLES = ("character", "dragon", "item", "location", "style")
TARGETS = ("auto", "refpack", "refmod")

# RefPacks need text addressing, so anything that can share a shot with another
# subject goes there. A lone place or look is fine as a picture latent in context.
_AUTO_TARGET = {"character": "refpack", "dragon": "refpack", "item": "refpack",
                "location": "refmod", "style": "refmod"}
# RefPacks role names (ComfyUI-RefPacks ROLES). Dragons are characters to the model.
_PACK_ROLE = {"character": "character", "dragon": "character", "item": "item",
              "location": "location", "style": "style"}
# Subjects get cut onto white so the background does not leak into the likeness.
_WHITE_CUT_ROLES = frozenset(("character", "dragon", "item"))

_ANCHOR = {
    "character": "keep the exact face, freckles and hair of {alias} from the reference images",
    "dragon": "keep the exact scales, horns, wings and colouring of {alias} from the reference images",
}


def resolve_target(role: str, target: str) -> str:
    if role not in ROLES:
        raise ValueError(f"Unknown RefX role '{role}'.")
    if target not in TARGETS:
        raise ValueError(f"Unknown RefX target '{target}'.")
    return _AUTO_TARGET[role] if target == "auto" else target


def pack_role(role: str) -> str:
    return _PACK_ROLE[role]


def anchor_sentence(role: str, alias: str) -> str:
    template = _ANCHOR.get(role)
    return template.format(alias=alias) if template else ""


def order_images(images: Sequence[Any], lead_image: int = 1) -> list:
    """Move the 1-based ``lead_image`` to the front (the most neutral photo goes first)."""
    items = list(images)
    if not items:
        raise ValueError("RefX needs at least one image.")
    if lead_image < 1 or lead_image > len(items):
        raise ValueError(f"lead_image {lead_image} is outside 1..{len(items)}.")
    lead = items.pop(lead_image - 1)
    return [lead] + items


def _as_mask(mask: torch.Tensor, h: int, w: int) -> torch.Tensor:
    m = mask.float()
    if m.ndim == 2:
        m = m[None]
    if m.ndim == 3:
        m = m[:1]  # [1, H, W]
    if tuple(m.shape[-2:]) != (h, w):
        m = F.interpolate(m[None], size=(h, w), mode="bilinear", align_corners=False)[0]
    return m.clamp(0.0, 1.0)[0][None, ..., None]  # [1, H, W, 1]


def cut_onto_white(image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Composite a subject onto pure white using its mask (1 = subject)."""
    _, h, w, _ = image.shape
    m = _as_mask(mask, h, w).to(image.dtype)
    return image[..., :3] * m + (1.0 - m)


def upscale_short_edge(image: torch.Tensor, short_edge: int) -> torch.Tensor:
    """Bicubic upscale so the short edge reaches ``short_edge``. Never downscales."""
    _, h, w, c = image.shape
    short = min(h, w)
    if short >= short_edge:
        return image
    scale = short_edge / short
    nh, nw = round(h * scale), round(w * scale)
    out = F.interpolate(image.permute(0, 3, 1, 2), size=(nh, nw), mode="bicubic", align_corners=False)
    return out.permute(0, 2, 3, 1).clamp(0.0, 1.0)


def prepare_images(images: Sequence[torch.Tensor], masks: Sequence[torch.Tensor | None] | None,
                   role: str, lead_image: int = 1, short_edge: int = DEFAULT_SHORT_EDGE,
                   white_cut: bool = True) -> list[torch.Tensor]:
    """Order, white-cut (subjects with a mask) and upscale. Each result is [1, H, W, 3]."""
    flat: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    mask_list = list(masks) if masks is not None else []
    for i, batch in enumerate(images):
        if not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[-1] < 3:
            raise ValueError("Each RefX image input must be an IMAGE tensor [N,H,W,C] with RGB channels.")
        mask = mask_list[i] if i < len(mask_list) else None
        for j in range(batch.shape[0]):
            m = None
            if mask is not None:
                m = mask[j:j + 1] if mask.ndim == 3 and mask.shape[0] == batch.shape[0] else mask
            flat.append((batch[j:j + 1, ..., :3], m))
    if len(flat) > MAX_IMAGES:
        raise ValueError(f"RefX takes at most {MAX_IMAGES} images, got {len(flat)}.")
    order = order_images(list(range(len(flat))), lead_image)
    out = []
    for idx in order:
        image, mask = flat[idx]
        if white_cut and mask is not None and role in _WHITE_CUT_ROLES:
            image = cut_onto_white(image, mask)
        out.append(upscale_short_edge(image, short_edge))
    return out


def find_node(class_name: str):
    """Look a node class up in ComfyUI's registry; None when its pack is not installed."""
    comfy_nodes = sys.modules.get("nodes")
    return (getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", None) or {}).get(class_name)


def require_node(class_name: str, pack: str):
    cls = find_node(class_name)
    if cls is None:
        raise RuntimeError(f"H3 Forge — RefX needs {pack} for this target ({class_name} is not loaded). "
                           "Install it and restart ComfyUI.")
    return cls


def slot_lines(alias: str, role: str, count: int, first_slot: int = 1) -> list[str]:
    """What the shot prompt can say: one line per image, plus the alias."""
    lines = [f"<{alias}> -> {role}, {count} image{'s' if count != 1 else ''}"]
    for i in range(count):
        lines.append(f"  Picture {first_slot + i}" + (" (lead, most neutral)" if i == 0 else ""))
    return lines


def build_preview(alias: str, role: str, target: str, count: int, white_cut_applied: bool,
                  first_slot: int = 1) -> str:
    lines = [f"RefX '{alias}': role {role}, built as {target.upper()}"]
    if target == "refpack":
        lines += slot_lines(alias, pack_role(role), count, first_slot)
        lines.append(f"Write <{alias}> in the shot prompt to address it.")
    else:
        lines.append(f"{count} image{'s' if count != 1 else ''} kept as separate references; "
                     "no text link, so describe it in the prompt in the same words every beat.")
        sentence = anchor_sentence(role, alias)
        if sentence:
            lines.append("Add to the prompt: " + sentence + ".")
    warnings = []
    if target == "refmod" and role in ("character", "dragon", "item"):
        warnings.append("a RefMod has no text addressing, so it merges with other people in the shot; use RefPack when "
                        "anyone else appears")
    if target == "refpack" and role in ("location", "style"):
        warnings.append("a lone place or look usually works as a RefMod and costs fewer tokens")
    if role in _WHITE_CUT_ROLES and not white_cut_applied:
        warnings.append("no mask was given, so the background is not cut onto white")
    if count == 1:
        warnings.append("one image gives one angle; 5-10 varied images carry a likeness better")
    for w in warnings:
        lines.append("Note: " + w + ".")
    return "\n".join(lines)

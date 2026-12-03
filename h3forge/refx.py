"""RefX: load and route references that were already built (in the concept-studio app).

RefX never encodes anything. Concept-studio builds RefPacks (``*.references.safetensors`` sets)
and RefMods; the pod holds them in the folders the third-party packs already read:

* RefPack sets   -> ``models/refpacks/references`` (ComfyUI-RefPacks, ``BExplainsLoadRefPacksReferences``)
* RefMods        -> ``models/refmods`` (ComfyUI-MiniMaxH3Mod, ``MiniMaxH3RefModsLoader``)

RefX lists what is there, loads the one you pick through those packs' own loaders, describes it, and
routes it to the RefPack Pipe Prompt (``references``) or the Continuum RefMod Bridge (``mods``). It imports
neither pack at import time, so H3Forge keeps its zero-dependency rule. This module is plain Python and
runs on CPU.
"""
from __future__ import annotations

import sys
from typing import Any

NONE = "(none)"
PACK_PREFIX = "refpack: "
MOD_PREFIX = "refmod: "
REFERENCES_SUFFIX = ".references.safetensors"
MAX_COPIES = 10


def find_node(class_name: str):
    """Look a node class up in ComfyUI's registry; None when its pack is not installed."""
    comfy_nodes = sys.modules.get("nodes")
    return (getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", None) or {}).get(class_name)


def require_node(class_name: str, pack: str):
    cls = find_node(class_name)
    if cls is None:
        raise RuntimeError(f"H3 Forge — RefX needs {pack} for this choice ({class_name} is not loaded). "
                           "Install it and restart ComfyUI.")
    return cls


def list_choices(pack_files: list[str] | None = None, mod_names: list[str] | None = None) -> list[str]:
    """The dropdown: saved RefPack sets, then saved RefMods, as the packs' loaders list them."""
    if pack_files is None:
        pack_files = []
        try:
            import folder_paths  # ComfyUI
            pack_files = list(folder_paths.get_filename_list("bexplains_refpacks_references"))
        except Exception:
            pack_files = []
    if mod_names is None:
        mod_names = []
        loader = find_node("MiniMaxH3RefModsLoader")
        if loader is not None:
            try:
                mod_names = list(loader.INPUT_TYPES()["required"]["mod_1"][0])
            except Exception:
                mod_names = []
    packs = sorted(f for f in pack_files if f.endswith(REFERENCES_SUFFIX))
    mods = sorted(m for m in mod_names if m and m != NONE)
    return [NONE] + [PACK_PREFIX + f for f in packs] + [MOD_PREFIX + m for m in mods]


def parse_choice(choice: str) -> tuple[str, str]:
    """('refpack'|'refmod'|'none', name)."""
    if not choice or choice == NONE:
        return "none", ""
    if choice.startswith(PACK_PREFIX):
        return "refpack", choice[len(PACK_PREFIX):]
    if choice.startswith(MOD_PREFIX):
        return "refmod", choice[len(MOD_PREFIX):]
    raise ValueError(f"Unknown RefX choice '{choice}'.")


def clamp_copies(copies: int) -> int:
    return max(1, min(MAX_COPIES, int(copies)))


def with_strength_and_copies(mods: list, strength: float, copies: int) -> list:
    """Apply strength (multiplying each mod's own) and repeat the list ``copies`` times."""
    strength = float(strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError("RefMod strength must be between 0 and 1.")
    scaled = [(mod, float(s) * strength) for mod, s in mods] if strength != 1.0 else list(mods)
    return scaled * clamp_copies(copies)


def describe_references(references: dict[str, Any]) -> str:
    """Alias, role, picture count and the Picture slots of a loaded reference set."""
    groups = references.get("groups") or []
    lines = [f"RefPack set: {len(groups)} group{'s' if len(groups) != 1 else ''}"]
    picture = video = audio = 0
    for g in groups:
        kinds = [e.get("kind") for e in g.get("entries", [])]
        slots = []
        for kind in kinds:
            if kind == "image":
                picture += 1
                slots.append(f"Picture {picture}")
            elif kind == "video":
                video += 1
                slots.append(f"Video {video}")
            elif kind == "audio":
                audio += 1
                slots.append(f"Audio {audio}")
        who = g.get("alias") or g.get("name", "?")
        tag = f"<{g['alias']}>" if g.get("alias") else "(no alias; use the numbered tag)"
        lines.append(f"  {who}: {g.get('role', '?')}, {len(kinds)} item{'s' if len(kinds) != 1 else ''} "
                     f"[{', '.join(slots) or 'none'}] address as {tag}")
    if not groups:
        lines.append("  (empty)")
    lines.append("Slots count in group order; check them against the RefPack Pipe Prompt's own preview.")
    return "\n".join(lines)


def describe_mods(name: str, mods: list, strength: float, copies: int) -> str:
    kinds = [getattr(m, "kind", "?") for m, _ in mods]
    tokens = sum(int(getattr(m, "token_count", 0) or 0) for m, _ in mods)
    head = f"RefMod '{name}': {len(mods)} component{'s' if len(mods) != 1 else ''}"
    detail = f"strength {strength:g}, {clamp_copies(copies)} cop{'y' if clamp_copies(copies) == 1 else 'ies'}"
    lines = [head + " (" + ", ".join(dict.fromkeys(kinds)) + "), " + detail + (f", about {tokens} tokens" if tokens else "")]
    lines.append("A RefMod has no text addressing: describe it in the prompt in the same words every beat, "
                 "and use a RefPack when anyone else shares the shot.")
    if float(strength) < 1.0:
        lines.append("Strength below 1 blurs the reference toward a softened copy; one copy at full strength "
                     "was the best in our tests.")
    return "\n".join(lines)

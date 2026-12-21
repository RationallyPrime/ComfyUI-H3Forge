# ComfyUI-H3Forge

> **Moved. This repository is no longer maintained.** H3Forge now lives in
> [RationallyPrime/concept-studio](https://github.com/RationallyPrime/concept-studio) at
> [`pod/render/custom_nodes/ComfyUI-H3Forge`](https://github.com/RationallyPrime/concept-studio/tree/main/pod/render/custom_nodes/ComfyUI-H3Forge),
> imported from commit `3179e04db82924b527e4e2cbc836c63825a3f0c7` (the last commit here). Make every change there.
> Concept Studio also ships the render image and pod template that install it
> (`pod/images/Dockerfile.render`); that template is the supported way to run H3Forge.
> Import notes: [`pod/render/H3FORGE-IMPORT.md`](https://github.com/RationallyPrime/concept-studio/blob/main/pod/render/H3FORGE-IMPORT.md).
>
> The concept-studio copy keeps the module layout, version file and Apache-2.0 licence, and registers the combined
> Guidance node (Sol sparse attention, FETA, NAG) and the Chained A/V Context Windows node. The standalone guidance,
> timeline-planning and RefX / per-beat RefMod nodes below were not carried over. This README is kept as a record of
> the original design.

Experimental MiniMax-H3 inference surgery for native ComfyUI:

1. **H3-native sliding/radial sparse attention** using PyTorch FlexAttention.
2. **Video-only FETA-style off-diagonal attention enrichment** derived from Enhance-A-Video.
3. **Synchronized A/V context windows** with automatic full-or-windowed audio routing, FP32 overlap fusion, and absolute H3 RoPE preservation.
4. **Pipe-delimited timeline prompting** with independently encoded, optionally unequal prompt spans and a reusable global anchor.
5. **Image/video/voice reference prompting** that prepares shared native Ref2VA references once.
6. **Experimental H3 NAG-Lite** — Normalized Attention Guidance adapted to H3's packed single stream via a negative-text sidecar.
7. **Masked interval renoise** — re-denoise one region over one stretch of an existing clip and paste it back, leaving the rest of the clip untouched.
8. **RefMods per beat** — give each beat of a pipe-prompt take its own set of RefMods, so one long take can change location or cast between beats.
9. **RefPack pipe timeline prompting** — encode pipe-delimited beats against one shared pre-encoded `BEXPLAINS_REFERENCES` bundle (images, videos, and audio) with zero VAE calls.

The project is deliberately a custom-node patch layer. It does **not** fork or modify files under `ComfyUI/comfy/`.

## Status

Earlier releases passed a Blackwell integration run. The retained long-form receipt is a successful **60.417-second, 1344 × 768, 24 fps synchronized audio/video clip**: 1,450 decoded output frames, denoised as a 427-frame H3 video latent (ComfyUI's `17k + 5` frame grid; five latent frames per 17 output frames) in one sampler execution, using the official `minimax_h3_fl2va_pruned_int8_convrot.safetensors` checkpoint. It used strict sparse attention (`40 / 8 / 40`) and strict chained context windows (`25 / 5`), peaking **under 50 GB of VRAM**. That run predates the current fusion-parity change: its then-named `pyramid` mode was the edge ramp now exposed as `overlap-linear`, so it is not yet a GPU receipt for the full-window pyramid.

Here, "chained" means overlapping latent A/V context windows evaluated inside every denoising step. It does not mean rendering several clips and feeding decoded pixels from one clip into the next. The active video window, active audio span (full timeline or per-window slice), and reference prefix govern denoiser memory. Wall time and work grow with window count. Decoded output still occupies a full CPU image buffer; 1,450 float32 RGB frames at 1344×768 are about 16.7 GiB. Native ComfyUI currently exposes lengths up to 3,600 frames (about 150 seconds at 24 fps), but H3Forge only claims the retained 60.417-second run as verified; longer runs remain an explicit quality, seam, and runtime test.

The 0.3 repair details and current validation are recorded in [audit-repairs.md](docs/audit-repairs.md). The earlier 60-second clip predates these changes and is not a quality result for the current revision.

Systematic numbers against `BLACKWELL_TEST_MATRIX.md` (sparse sweeps, seam/identity scoring, NAG acceptance) are still being collected. Treat the knob defaults in this README as working starting points, not tuned optima.

## What is implemented

### H3 Forge — Sliding Attention + FETA

Patches MiniMax-H3's `optimized_attention_override` and stamps the 50 DiT block indices using ComfyUI's public patch APIs.

The sparse policy is modality aware:

- text / conditioning / reference prefix remains globally reachable;
- target audio ↔ audio stays fully visible across both stereo channels, preserving earlier utterances;
- target video ↔ audio uses the same H3 physical time coordinate;
- same-time video ↔ video stays spatially dense;
- cross-time video ↔ video is limited by both temporal distance and a spatial patch radius;
- optional dilated bridge times provide long-range K/V routes outside the local band;
- early layers and an early fraction of denoising can remain dense.

The H3 temporal mapping is **not** guessed from token indices. Video time uses MiniMax-H3's `1,4,4,4,4` latent-token cadence and audio uses its native one-step grid. Both use 40 Hz ticks; `temporal_window` limits video and cross-modal links, while audio self-attention is uncapped.

Both FlexAttention and its head-independent `BlockMask` builder are compiled. The builder uses `H=None` and broadcasts across H3's heads. Forge passes the mask as `block_mask` and uses the standard scaled dot-product score (`score_mod=None`). A sparse block that cannot execute raises. Explicitly configured dense warmup layers and steps still use the model's dense backend.

One compiled `flex_attention` runner is kept per concrete attention shape and mask specialization (segment table plus `temporal_window`, `spatial_radius`, `bridge_stride`), in an LRU between runs. Active sampling retains its working shapes to prevent recompilation on every denoising step; the caches are trimmed when the run ends. Each runner wraps its own private copy of `flex_attention`'s code object, because Dynamo counts recompiles per code object rather than per `torch.compile` wrapper: with one shared code object, a session that met more distinct shapes than Dynamo's budget (and a prompt edit is a new shape, since text tokens are part of it) would silently fall back to eager `flex_attention` and its full `S × S` score matrix. With a code object per runner and the mask's guarded values in the runner key, a runner never meets a second mask specialization, so it never approaches its budget. Evicting a runner resets its code object's Dynamo state and returns the code object to a pool for the next runner, so the LRU bounds retained Dynamo entries and private code objects. It does not evict PyTorch's process-wide Inductor/PyCodeCache modules or unload CUDA kernels; total backend compilation memory is outside this cache's ownership and is not bounded by it.

### H3 Forge — Enhance-A-Video (FETA)

The standalone node adds FETA to the selected model attention backend. The existing inline FETA controls on **Sliding Attention + FETA** use the same estimator. The standalone settings take precedence when both nodes configure it.

Forge gathers the target `video` segment as a frame-major latent patch grid. For each sampled head, spatial site and query frame `i`, it computes `P[i,j] = softmax_j(Q[i] · K[j] / sqrt(D))` across all `T` latent frames at that site. The raw gain is `(T + weight) / (T - 1) × mean(1 - P[i,i])`. This measures same-site similarity in normalized, rotary-positioned Q/K before either sparse kernel selects its links.

Leave `feta_weight` at **−1 (automatic)** to set the additive weight to one quarter of the current latent frame count. A 107-frame H3 shot has 32 latent frames, giving a weight of 8. A context window uses its own latent length. Under uniform temporal attention the raw gain is `1 + weight / T`, so automatic mode keeps the same strength across lengths. Any positive setting uses the literal Enhance-A-Video weight. Previously saved workflows with an explicit weight of 2 still use 2. Select −1 in those workflows to use the calibrated H3 setting.

Forge samples up to eight heads, 128 spatial sites and 32 evenly spaced query frames. All key frames participate. The estimator is exact for the sampled heads and sites through 32 frames. Longer clips approximate the mean over query frames with bounded work linear in `T`. The gain cap defaults to `1.15`. A single-frame clip, zero weight, a unit gain cap, and steps outside the inclusive schedule skip the statistic. [Enhance-A-Video reference estimator](https://github.com/NUS-HPC-AI-Lab/Enhance-A-Video/blob/16a7899e6f55f85ea19f1d3a415c6dc0c4096176/enhance_a_video/enhance.py) · [WanVideoWrapper port](https://github.com/kijai/ComfyUI-WanVideoWrapper/blob/a7439db30bed0c5b5fa437d77ae8a7bb220dfd00/enhance_a_video/enhance.py)

Forge clamps the raw gain to `[1, feta_max_gain]`, multiplies target video features in FP32, and rounds the product once to the model's dtype. At run end, `feta_raw_min`, `feta_raw_mean` and `feta_raw_max` show the estimator before clamping. `feta_gain_mean`, `feta_gain_max` and `feta_gain_gt1` describe the clamped multipliers. For example, `0/148` means every multiplier was one. Even when a multiplier is just above one, an individual BF16 product can round back to its input.

### Rendering with Sol or Flex, NAG and FETA

Wire **Model Sparse Attention** (`selection=sol-attn`) → **H3 Forge — Normalized Attention Guidance** → **H3 Forge — Enhance-A-Video (FETA)** into the sampler. The Forge nodes also work upstream of native Sol. For an entirely sparse DiT set native Sol's `start_percent=0`, `end_percent=1`, `min_tokens=0` and leave `dense_blocks` empty. `exact_kv_and_rows` preserves the exact conditioning sinks and audio query rows inside the sparse kernel. To use Forge Flex, select **Sliding Attention + FETA** instead of the Sol node and set both dense warmup controls to zero.

One positive packed attention runs per block. NAG applies its L1-capped, alpha-blended delta to the configured target audio and video rows. FETA then multiplies the guided video rows before the block's output projection. This keeps NAG's positive norm reference independent of enhancement and applies the same video gain to the base features and the guidance delta. Both guidance nodes accept inclusive `start_percent` and `end_percent` using the model's percent-to-sigma conversion. NAG also respects its existing `nag_sigma_end`, block range and positive-branch gate.

Native Sol supplies attention through its DiT block replacement. Forge observes the producer's existing QKV projection chunks and consumes the sparse output before its native output projection. Inactive blocks use the original producer. In `lite` mode the extra attentions cover only text keys. In `faithful_selective` mode Sol makes an additional sparse attention call on the selected blocks with the negative prefix, its own pooling statistics, and the original rotary positions of the common suffix. Adaptive Sol chooses blocks from each branch's features. Flex reuses the identical `BlockMask` when text lengths match and caches one rectangular remapping when they differ. Guidance schedules do not specialize the Flex kernel.

### H3 Forge — Chained A/V Context Windows

This is overlap-add context denoising rather than "generate clip A, then feed its pixels to clip B".

For every denoising step it:

1. chooses overlapping target-video windows;
2. selects each forward's stereo audio input according to `audio_context` (the complete shared audio timeline when one prompt or one beat spans multiple windows, or a fixed-length synchronized audio window when each pipe beat fits in its own window);
3. constructs a local `PackedLayout` containing only the selected prompt's actual tokens;
4. transplants global video/audio positions and shared reference/keyframe positions;
5. evaluates H3 jointly and projects each prediction onto the video's local interval and its matching audio interval;
6. accumulates and normalizes predictions in FP32 before returning the model dtype.

`audio_context` defaults to `auto`. Under uncapped audio self-attention, two windows carrying the same prompt need to hear each other's audio or the later window repeats spoken lines (`F11`); `auto` therefore keeps `full` both for single-prompt clips and for pipe timelines where any beat spans more than one window. When a pipe timeline gives each beat a single window that contains it (`hi - lo <= window` and one window per beat), no prompt is evaluated across two windows, so `auto` switches to `window`: each forward hears only its synchronized window span instead of the entire clip, reducing cross-beat speech bleed into silent beats. Window slicing bounds visibility to the window, not the beat boundary — a clip short enough to fit one window stays on full audio, and windows wider than a beat or overlapping a neighbour still hear the ticks inside that window span. Because a fixed video-latent span overlaps `N` or `N + 1` 40 Hz audio ticks depending on cadence phase, `window` pads by at most one tick to the maximum span across phases so `PackedLayout.signature` stays constant across staggered windows and sparse `flex_attention` compiles one shape per prompt, while output fusion still writes only the window's exact `[a0, a1)` overlap.

Interior boundaries stagger using bounded ordered-halving phases. Multi-segment prompts follow `segment_seams`. The default, `blend`, is the WanVideoWrapper and ComfyUI-core arrangement: the same uniform staggered windows, each carrying the prompt of the beat it mostly covers, with neighbouring windows overlap-blending across the beat boundary like any other overlap. A prompt change is therefore a ramp about one overlap wide that moves from step to step. A beat shorter than the stride, which no window mostly covers, still gets one window centred on it that owns the beat outright: it writes only inside the beat and the regular windows do not write there, in video or audio, so every prompt reaches the model on every step and a short beat is its own prompt rather than a mixture. With a single regular window, as on a short clip, that reduces to exclusive ownership of every beat. `exclusive` keeps the earlier behaviour: every beat owns a fixed output interval on the native video-token grid, windows include neighbouring video for context but write only inside their beat, and nothing is blended across the boundary. That is a hard cut at the same latent on every denoising step, which is exactly what a visible seam at a prompt change looks like; keep it for A/B comparison.

`freenoise` applies FreeNoise to the video noise before sampling: every latent frame past the first window is a seeded permutation of the frames one window earlier, so all windows draw from one noise pool and agree more in their overlaps. Audio noise is not shuffled; periodic audio noise would invite periodic audio, and full-audio runs already share one timeline across windows.

Native Fun ControlNet composes on either side of the context node: its complete control latent is prepared once and sliced by each global video interval. Forge preserves existing block-hook dependencies and keeps base-model NAG/FETA out of the control network's attention.

Absolute positions matter: a window beginning at latent 26 must retain that global frame's native cadence. Full audio visibility does not make an unlimited-memory model; reference size, audio length, and decoded output continue to consume resources.

### H3 Forge — Timeline Context Windows

The chained node asks for a window and an overlap in latents, and the default `25` is a leftover from the first sub-50 GB Blackwell receipt: a 3.5-second window, well short of the 5 to 15 seconds H3 was trained on, and 25 windows for a 60-second clip. This node takes width, height and a duration in seconds instead, picked from every multiple of five up to a minute. It allocates the empty AV latent exactly as `Empty MiniMax H3 AV Latent` does, snapping to the `17k + 5` frame grid, and derives the window plan from the resulting latent length before installing the same context and FreeNoise wrappers. It returns `MODEL` and `LATENT`, so it replaces the native empty-latent node in a text-to-video graph. For I2VA, FL2VA and Ref2VA, connect the latent that `MiniMax H3 Image to Video` or `H3 Forge — Reference Pipe Timeline Prompt` produced to the optional `latent` input: the node then plans from that latent's length and passes it through unchanged, so the keyframes and references those nodes anchored to it stay valid, and width, height and duration are ignored. Stagger, blend, seams and FreeNoise are the same inputs with the same defaults.

The plan: the fewest windows whose size stays under `max_window_seconds`, rounded down to the frame grid so a ceiling is a ceiling; the default `15.5` admits exactly 362 frames, the top of H3's trained range; overlap at 12 % of the cap clamped to 8–16 latents; the clip spread evenly across that count and rounded up to the 5-latent cadence, so every window is the same size and none is larger than the count requires. That, not the cap, is what bounds peak VRAM. A clip that fits in one window runs unwindowed; a pipe prompt on such a clip still gives every beat its own window and exclusive output. Lower `max_window_seconds` on a card that runs out of memory; the node prints the plan it chose.

Every offered duration under the default cap, with the frame count the grid snaps it to:

| Duration | Frames | Latents | Windows | Window / overlap | Window span |
| --- | --- | --- | --- | --- | --- |
| 5 s | 124 (5.17 s) | 37 | 1 | unwindowed | 5.2 s |
| 10 s | 243 (10.12 s) | 72 | 1 | unwindowed | 10.2 s |
| 15 s | 362 (15.08 s) | 107 | 1 | unwindowed | 15.2 s |
| 20 s | 481 (20.04 s) | 142 | 2 | 80 / 13 | 11.3 s |
| 25 s | 600 (25.00 s) | 177 | 2 | 95 / 13 | 13.5 s |
| 30 s | 736 (30.67 s) | 217 | 3 | 85 / 13 | 12.0 s |
| 35 s | 855 (35.62 s) | 252 | 3 | 95 / 13 | 13.5 s |
| 40 s | 974 (40.58 s) | 287 | 3 | 105 / 13 | 14.9 s |
| 45 s | 1093 (45.54 s) | 322 | 4 | 95 / 13 | 13.5 s |
| 50 s | 1212 (50.50 s) | 357 | 4 | 100 / 13 | 14.2 s |
| 55 s | 1331 (55.46 s) | 392 | 5 | 90 / 13 | 12.8 s |
| 60 s | 1450 (60.42 s) | 427 | 5 | 100 / 13 | 14.2 s |

A duration snaps up to the frame grid, so a clip runs a little past the length picked and never short of it. The list bounds only this widget: the `latent` input plans from whatever length reaches it, so a text-to-video clip of any other length is `Empty MiniMax H3 AV Latent` at that frame count connected there, exactly as I2VA, FL2VA and Ref2VA connect theirs. A combo input is not a numeric socket, so a `FLOAT` cannot be wired into `duration_seconds` and a saved workflow holding a length off the list is rejected before the node runs.

The policy is fixed at node time from the latent the node made. If a different latent reaches the sampler, the wrapper clamps the window to whatever length arrives, the same as the manual node.

### H3 Forge — Pipe Timeline Prompt

This node splits a prompt on `|`, encodes every segment independently with MiniMax's Qwen3-VL text encoder, and maps the segments in order across the target timeline. It is not a decorative delimiter passed to one global text encoding.

Two optional inputs make the timeline less toy-like:

- `global_prompt` is repeated inside every independent segment encoding. Put the identity/style/location anchors that truly apply throughout the video here instead of maintaining identical copies by hand.
- `segment_durations` accepts exactly one positive number per segment, separated by commas or newlines. The numbers are relative durations, so `2,18,40` means the same thing whether you think of them as seconds, frames, or beats. They do not have to add up to the output length. Leave the field empty for equal spans.

Segments are separated by the node's `delimiter`, which defaults to `|` so existing workflows keep working. MiniMax spells its own special tokens `<|cutoff|>`, `<|lyrics_start|>` and so on, so text between `<|` and `|>` is never split whatever the delimiter is; without that rule a single `<|cutoff|>` silently turns one prompt into three segments. A literal delimiter is escaped with a backslash, and a delimiter containing a backslash, `<` or `>` is rejected. For prompts that carry MiniMax tokens, `|||` or `%%%` read more clearly than a bare pipe.

Each segment keeps its native token length and is refined independently. No zero-padding tokens enter the refiner or DiT. Reference and target positions use one common timeline origin, even when the text lengths differ. Native lengths may require additional compiled shapes after a prompt edit.

Durations are projected to the nearest boundary of H3's `1,4,4,4,4` decoded-frame cadence. Every representable segment gets model evaluations under its own prompt on every step. The step-zero plan reports the actual `prompt_frame_cuts` and `seams` mode; a sub-grid segment raises before the first denoiser forward. With the default `segment_seams=blend`, neighbouring windows blend across a beat boundary, so the prompt change is a ramp rather than a cut; with `exclusive`, windows write only inside their assigned beat and predictions from different prompts are never blended.

This controls conditioning on the native latent grid. A frame-perfect editorial cut between independently generated shots belongs in the video edit; a diffusion model and temporal VAE do not guarantee a photographic hard cut just because the conditioning changes.

Shared reference/keyframe payload **values** must match across segments. Per-segment text lengths and their text tags are retained; differing reference payloads fail visibly.

Use it with `H3 Forge — Chained A/V Context Windows` and an `Empty MiniMax H3 AV Latent`. A single segment is valid and behaves like ordinary global conditioning. Escape a literal pipe as `\|`.

Every segment is encoded independently. Write each local segment as a self-contained, valid H3 prompt in MiniMax's official structured format (`integrated_multimodal_description` / `overall_soundscape` / `non_diegetic_music`). Put concrete identity, wardrobe, location, lighting, voice, and style anchors in `global_prompt`, or repeat them manually when they change between segments. Do not rely on cross-segment shorthand such as “same person”, “continues”, or “remains unchanged”; the local segment encoder cannot see a previous segment. For ordinary 5–15 second work, MiniMax's native `[Shot N] At ...` timing syntax inside one prompt may make pipe prompting unnecessary; pipe scheduling earns its keep on the long-form context-window path where separate local forwards really do need different prompt contexts.

At sampler step zero, the context node prints one compact plan containing the actual latent length, window count, effective stagger phase (and the phase bound when staggering), window/overlap and stride settings, minimum realized adjacent overlap, blend mode, stagger state, total video-latent visits, and a run-length-compressed prompt-to-window assignment. `video_latent_visits` is an overlap accounting ratio, not a wall-time or VRAM prediction.

### H3 Forge — Reference Pipe Timeline Prompt

This node uses native Ref2VA preparation once and independently encodes every prompt against the same prepared presentation. It supports up to nine images, three reference videos, three paired video soundtracks, and three standalone audio references. Video soundtracks pair with the same-numbered video. Connect the video VAE for visual references and the audio VAE for voice/soundtrack references; image-only work does not require an audio VAE. A single segment is valid, and there is no arbitrary eight-segment ceiling.

Use full Ref2VA grammar inside each segment (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`) with stable `<Picture i>`, `<Video i>`, and `<Audio i>` labels. All segments share one reference payload. Native `MiniMaxH3AddGuide` can add image, clip, or audio anchors at specific frames when that is the desired control.

### H3 Forge — RefX Reference

Loads and routes references that were already built in the concept-studio app. **RefX builds and encodes nothing.**

- **Pick one.** The `reference` list shows saved RefPack sets (`models/refpacks/references/*.references.safetensors`, read through ComfyUI-RefPacks) and saved RefMods (`models/refmods`, read through ComfyUI-MiniMaxH3Mod).
- **Routing.** A RefPack set fills `references` (wire it to the RefPack Pipe Prompt; chain several RefX nodes through the `references` input, which merges them). A RefMod fills `mods` (wire it to the Continuum RefMod Bridge). Only the matching output is filled.
- **Usage settings.** `strength` (default 1.0) and `copies` (default 1) apply to RefMods. Retention and the step curve stay on the Continuum RefMod Bridge and the Step Curve node.
- **Preview.** Lists each group's alias, role, item count and Picture/Video/Audio slots, and warns that a RefMod has no text addressing. `prompt_hint` is the RefMod loader's own hint text.
- **Run time:** needs ComfyUI-RefPacks (RefPacks) or ComfyUI-MiniMaxH3Mod (RefMods). H3Forge imports neither.

Validation note: CPU tests cover listing, loading, merging, strength/copies and the preview against stand-ins for both packs. Live GPU use with built assets is not yet tested.

### H3 Forge — RefPack Pipe Timeline Prompt

Shared-timeline adapter for pre-encoded [ComfyUI-RefPacks](https://github.com/BExplains/ComfyUI-RefPacks) + [ComfyUI-MiniMax-H3-RefPacks](https://github.com/BExplains/ComfyUI-MiniMax-H3-RefPacks) bundles (`BEXPLAINS_REFERENCES`). It connects directly to `BExplainsLoadRefPacksReferences`, `BExplainsAddRefPack`, or `BExplainsMergeRefPackBundles`, reuses the cached visual/audio reference latents and vision frames once across every pipe-delimited beat, and makes **zero VAE or Audio VAE calls**.

- **Shared-timeline scope:** all beats in the timeline share the same pre-encoded reference set (mixed images, videos, and audio in native presentation order: `<Picture 1..>`, `<Video 1..>`, `<Audio 1..>`). Unmarked RefPack blocks stay active in every context window and compose cleanly with `H3 Forge — RefMods Per Beat` when additional per-beat RefMods are bridged on top.
- **Zero import-time dependency:** H3Forge still requires no extra Python package; `ComfyUI-RefPacks` and `ComfyUI-MiniMax-H3-RefPacks` are resolved lazily only when this node executes. Foreign packs (such as Flux 2 or LTXV) are rejected before latent allocation or Qwen3-VL runs.
- **`allow_raw_prompt` for dialogue and scored shots:** when no audio RefPack is included, RefPacks' compiled mode inserts `No dialogue.` and `No music is requested.`. Enable `allow_raw_prompt` to pass structured 6-section H3 beats (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`) verbatim per beat while keeping the shared reference tensors attached. Because `global_prompt` is composed before RefPacks assembly, `subject_definitions:` can live once in `global_prompt` while each beat carries its own dialogue and score.
- **Video windowing (`compress_motion`):** off (default) slices cached video references to the leading window capped at the snapped `17k + 5` output length without mutating the input reference set; on passes complete source video clips.
- **Wiring:** connect `positive` to the sampler, `LATENT` to `H3 Forge — Timeline Context Windows` (or directly to the sampler, optionally via `MiniMaxH3AddGuide` for FL2VA keyframes), and `reference_map` to a preview-text node.

Validation note: CPU unit tests verify multi-beat payload assembly, video windowing, raw-prompt preservation, context-window packing, and real `.references.safetensors` round-trips against `ComfyUI-RefPacks` and `ComfyUI-MiniMax-H3-RefPacks`. Live pretrained GPU generation with RefPacks on a GPU pod remains to be tested.

### H3 Forge — RefMods Per Beat (experimental)

A RefMod (ComfyUI-MiniMaxH3Mod) is conditioning, not a weight patch: its Continuum RefMod Bridge appends one reference block per loaded mod to `minimax_refs`, and H3 packs each block's rows between the text and the targets. Every context window is its own forward pass, so a window can be handed a subset of those blocks. This node says which mods each beat of a pipe prompt sees.

Wiring: `Load H3 RefMods` → `Continuum RefMod Bridge` → **RefMods Per Beat** → the rest of the model line. Connect the bridge's `mods` output (or the loader's) to `mods`. Load every mod any beat needs in the one loader.

`beats` holds one group per beat, separated by `|` or a new line, with names separated by commas:

```text
tairn, sgaeyl, moon_lake | tairn, sgaeyl, aretia_hall
```

A name matches a loaded mod whose name or file name equals it or, failing that, contains it, ignoring case; a bundle's members share its file name, so one word selects all of them. `*` keeps every mod, `none` keeps none, and an empty field leaves every beat seeing every mod. The number of groups must equal the number of beats; a mismatch, an unknown name, or a count that differs from what the sampler receives stops the run before the first window.

What it does per window: the window's beat picks the reference blocks, and the node passes that subset as `refs`, filters `cond_video_latents` / `cond_audio_latents` in step, and packs a window layout holding only those rows. A kept reference stays at the coordinates it has when every mod is loaded, so a reference shared by two beats sits at one position in both. Only blocks the bridge marked as RefMods are ever dropped; native Ref2VA references and keyframes stay in every window. The log prints the selection once per run as `per-beat RefMods: beat 1 = …; beat 2 = …`.

Limits. Leave the bridge's `scramble_seed` at `-1` (a shuffle reorders blocks and the names would no longer line up; a count or shape mismatch is caught, a shuffle among equally shaped mods is not) and its `retention` above 0. The selection applies per window, so the overlap between two beats is denoised by each beat with its own references and then handed over as usual: write the passage between two places as one move the picture can make (a door, a turn, a cut to black), exactly as for any change between beats. The CPU tests prove the packing and the bookkeeping, including against ComfyUI's own `PackedLayout`; what a location change looks like on screen is a GPU question and is not yet measured.

### Audio at the hand-over

Under `handoff=lead` the sound is handed over by the same rule as the picture: the earliest window covering an audio tick owns it, and a later window receives the owner's overlap sound at the `lead` fraction of its noise (through `audio_denoise_mask`) and writes only after it. Before this, every window wrote its whole audio span and overlaps were averaged step by step, so a line the later window started inside the overlap lost its first words. There is no switch: it follows `handoff`. Plans with exclusive or rescued beats (`segment_seams = exclusive`, or a beat shorter than the stride) already clip audio to the beat and are unchanged; the log says which applies.

Measured on GPU (four windows of 14.2 s overlapping 2.1 s, same seed and text with and without): the first words of the second and fourth window's lines, missing before, are spoken. A later window now starts speaking after the overlap, about 2 s later than before.

### H3 Forge — Normalized Attention Guidance (experimental)

H3's released checkpoints are guidance-distilled: a normal `BasicGuider` workflow already runs one forward per step and pays no CFG cost, but negative prompts do nothing at CFG 1. This node applies experimental negative-text guidance **without a second complete H3 transformer pass**. Its effect on a particular visual or audio defect needs a controlled comparison.

H3 packs text, references, audio, and video into one self-attention operation per block. Forge follows the reference NAG normalization in both modes. They differ in the attention features supplied to that formula. The default **H3 NAG-Lite** uses attention over text keys for its positive and negative contributions.

1. the negative prompt is encoded and refined once;
2. each selected block applies its current native timestep modulation, Q/K normalization and rotary positions to the negative text; projected keys/values are cached within that sigma;
3. each target token extrapolates `guided = pos·scale − neg·(scale−1)`, caps its L1 norm at `tau × ||pos||₁` across all heads, then blends the result with the positive feature using `alpha`;
4. only the **delta** is injected into target audio/video attention rows before the output projection;
5. A/V↔A/V self-attention, the MLP, and the rest of the positive packed stream are untouched.

In `lite` mode the added attention cost is roughly `target rows × text length` per selected block. `faithful_selective` evaluates an additional packed attention operation with the configured visibility rule at each selected block.

Both modes apply one L1 multiplier per token before output projection, following the Wan and joint-attention NAG processors. This preserves the relative contributions of the extrapolated heads during clipping. Forge through PR #41 capped each head independently. An older workflow can now produce a different result when that per-head cap would have engaged. [Wan reference](https://github.com/ChenDarYen/Normalized-Attention-Guidance/blob/56d9a98a12acaf29a5bf666e9b2299bfbb0de9de/nag/attention_wan_nag.py#L84-L107) · [Joint-attention reference](https://github.com/ChenDarYen/Normalized-Attention-Guidance/blob/56d9a98a12acaf29a5bf666e9b2299bfbb0de9de/nag/attention_joint_nag.py#L88-L114)

**Remaining approximations:** the sidecar starts from the frozen refined embedding at every selected block rather than evolving through all earlier blocks. In `lite` mode its text attention has a separate softmax denominator. `faithful_selective` swaps the text in the full key stream and reuses the positive attention result; it preserves the configured backend and sparse visibility rule. This mode removes the denominator approximation, while retaining frozen sidecar states. It is a comparison mode, not an established quality ceiling.

For a long take, wire a pipe prompt as the negative (one segment per positive segment) and each context window is guided by its own segment. The conditioning key `h3forge_nag_off` names segment indices (from 0) that run without guidance. `nodes.nag_from_segment(model, first)` lets a caller that samples part of a longer prompt list start at a later segment. The `negative` input is optional: unconnected, the node holds the settings and a sampling node supplies the negatives with `nodes.nag_with_negatives(model, negatives)`, one context per prompt segment (the MMH3 cockpit does this, pairing each shot's negative with its positive). A negative with a different segment count from the positive stops the run with an error.

NAG works with KJNodes' `attention_head_chunks` above 1, where attention arrives in groups of heads: each group is guided with the same heads of the negative, and the L1 cap then spans that group's heads instead of all of them, so a capped token can differ slightly from an unchunked run.

Knobs: start at `nag_scale 3.0` (not Wan's 11 — H3 is distilled, single-stream, and jointly generates speech and imagery, so aggressive attention extrapolation has more opportunities to damage identity, voice, or sync). Find stable `nag_tau`/`nag_alpha`, then leave them fixed and tune only the scale. `nag_sigma_end` stops NAG once sigma falls below it, saving compute in the late schedule. `first_block`/`last_block` select the DiT blocks; `video_strength`/`audio_strength` scale the injected delta per modality.

The node composes with Forge Flex, native ComfyUI Sol and the standalone Forge FETA node. Generic ComfyUI-NAG has a separate implementation.

### H3 Forge — Masked Interval Renoise + Renoise Stitch

A glitch confined to part of the picture for part of a clip (a hand pointing at the wrong place, a drifting face, a braid that changes colour) does not need a full regeneration. Inpaint the area if the fix needs new content, then renoise only the frames it affects.

Native H3 already runs each packed video row at its own strength: a latent noise-mask value `m` puts that row at `sigma = m · sigma`, and `m = 0` rows are pinned to the clean source at the condition timestep on every step. **Masked Interval Renoise** builds that mask and the latent around it:

- **Region:** the `mask` input (one static mask, one per clip frame, or one per frame of the range; unconnected means the whole frame), grown by `mask_grow` and feathered over `mask_feather` pixels.
- **Interval:** full strength on `frame_start`–`frame_end` (inclusive, negative counts from the end), with a smoothstep ramp over `ramp_frames` on each side so the fixed stretch fades into the untouched clip instead of starting at a seam.
- **Window:** with `crop_to_window`, only the shortest stretch on H3's 17-frame encoder cycle that holds the ramped range plus `context_frames` clean frames on each side is encoded and sampled. The H3 video VAE encodes each 17-frame cycle independently, so the window's latents are the full clip's; the clean context is pinned and gives the model the motion to continue. A 10-second clip with a 1.5-second fix samples about 4 seconds.
- **Fix frames:** `inpainted_frames` (for example an inpainted keyframe) are pasted over the source through the mask at `inpainted_frame_idx` before encoding, so the renoise starts from the fix. To anchor it as well, connect the same image to native **Add Guide for MiniMax H3** with `frame_idx` from the node's `guide_frame_idx` output (window-relative).
- **Audio:** connect the clip's `audio` and the audio VAE to keep the soundtrack pinned (or `renoise_audio` to renoise it over the interval too). Without audio the sampler writes a throwaway soundtrack; mux the clip's own afterwards.

Outputs: the AV `latent` (samples plus nested noise mask), the `plan` for the stitch, and `width`/`height`/`length` for the prompt node that conditions the window (for example `MiniMaxH3ImageToVideo` with no keyframes, `H3 Forge — Pipe Timeline Prompt`, or Reference to Video for a character adapter pass). Sample with any stock sampler; the strength is the sampler's `denoise` times the node's `denoise` multiplier, so leave the multiplier at 1.0 and set `denoise` on the sampler as in the face pass. With `shift_video 12`, sampler `denoise 0.6` already starts the masked rows near sigma 0.95; go lower for texture or colour fixes.

**Re-posing needs guides, not a prompt.** In GPU tests a text prompt alone did not move a raised arm, even at sampler `denoise 0.8`: the masked region was fully redrawn but kept the pose implied by the unmasked body. To change a pose, inpaint the new pose into keyframes and give it as guides at several frames across the interval (for example its start, middle and end, or the last frame when the interval runs to the end of the clip). A single guide holds only near its own frame, and the motion drifts back to the source pose away from it.

**Renoise Stitch** pastes the decoded window back into the full clip through the same pixel mask times the ramped interval weight. Every frame and pixel outside it is bit-identical to the source, whatever the VAE round trip did to the pinned context. Its `blend_mask` output is the full-clip paste weight, for checking the region.

The example graph is in [`docs/renoise-workflows`](docs/renoise-workflows) in API and UI format: load the clip with VideoHelperSuite, a region mask PNG, an inpainted keyframe, then renoise frames 96–132 and write the stitched clip with the original soundtrack.

## Requirements

- A recent native ComfyUI build with `MiniMaxH3Model` and `PackedLayout` under `comfy.ldm.minimax.model`.
- PyTorch with `torch.nn.attention.flex_attention` for sparse mode.
- CUDA strongly recommended; sparse FlexAttention is not intended as a CPU execution path.
- No extra Python package is required by H3Forge itself.

H3Forge uses native H3's `rope_rotation_table` and Fun ControlNet wrapper interfaces. Core-contract CI is pinned to ComfyUI `250b2e9551a7bc7a8ebb5beb07e0fecd2983e04a` and Torch 2.8. On that core, launch with **`--disable-comfy-compiler`**. Its per-model allocation recorder caused fatal asynchronous CUDA allocator errors during loaded-model tests. Forge checks the older core's recorder attribute before custom guidance or window execution.

On ComfyUI **0.46.4** with PyTorch **2.10.0+cu130**, native Sol with NAG and FETA completed full H3 renders with the allocation compiler on and off. Forge Flex with NAG-Lite and FETA also completed the 832 × 480, 107-frame render on an RTX PRO 6000 Blackwell in both settings. Flex compiles its own attention kernel and block-mask builder with `torch.compile` in either setting. [Compiler-off Flex and native Sol measurements](https://github.com/RationallyPrime/ComfyUI-H3Forge/pull/41) · [Compiler-on Flex measurements](https://github.com/RationallyPrime/ComfyUI-H3Forge/pull/42)

## Install

**Use the Concept Studio pod template.** It builds ComfyUI with the H3Forge that ships in
[`concept-studio`](https://github.com/RationallyPrime/concept-studio) (`pod/images/Dockerfile.render`, node pack at
`pod/render/custom_nodes/ComfyUI-H3Forge`), together with the matching ComfyUI core, flags, KJNodes and cockpit packs.
It works better than installing this repository by hand: the versions are pinned together and it is the only copy that
receives fixes. The manual steps below install the frozen copy in this repository and are kept for reference only.
They do not give you the Guidance node, and the standalone nodes listed below are not in the template.

Manual install of this frozen copy: extract or clone into ComfyUI's custom nodes directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/RationallyPrime/ComfyUI-H3Forge.git
```

or place the extracted `ComfyUI-H3Forge/` directory there, then restart ComfyUI.

Six nodes should appear:

- `H3 Forge — Sliding Attention + FETA`
- `H3 Forge — Enhance-A-Video (FETA)`
- `H3 Forge — Chained A/V Context Windows`
- `H3 Forge — Timeline Context Windows`
- `H3 Forge — Pipe Timeline Prompt`
- `H3 Forge — Reference Pipe Timeline Prompt`
- `H3 Forge — RefX Reference` (requires one of the packs above at run time)
- `H3 Forge — RefPack Pipe Timeline Prompt` (requires `ComfyUI-RefPacks` + `ComfyUI-MiniMax-H3-RefPacks` at run time)
- `H3 Forge — Normalized Attention Guidance` (experimental)

The attention, context, and NAG nodes accept and return `MODEL`; insert them after the H3 model loader and before sampling. The timeline context node also returns the AV `LATENT`: its own empty one for text-to-video, replacing `Empty MiniMax H3 AV Latent`, or a connected one from the Image to Video or Reference Pipe node passed through. They can be wired in any order — the attention and NAG nodes configure one shared H3Forge runtime. The text-only pipe node accepts MiniMax's `CLIP` and returns positive `CONDITIONING`. The reference pipe node additionally accepts the appropriate VAEs and image, video, or audio references, returning both positive `CONDITIONING` and the native AV `LATENT`. The NAG node additionally takes negative `CONDITIONING`.

For the recommended feed-forward memory reduction, also install [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes):

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/kijai/ComfyUI-KJNodes.git
```

Restart ComfyUI after installing either custom-node package.

## GPU bring-up protocol

This protocol was used for the initial Blackwell bring-up and remains the recommended path when validating a new GPU, driver, or ComfyUI build. Do **not** turn every knob on for the first run. Use a known-good H3 workflow and keep seed/prompt/resolution/steps fixed.

### Run 0 — baseline

No H3Forge nodes and no KJNodes chunker: this is the native reference (`B0`) that every later equivalence check compares against. Record:

- wall time;
- peak VRAM;
- output video;
- audio intelligibility;
- lip sync / audiovisual event sync.

### Run 1 — wiring-only dense mode

Add `H3 Forge — Sliding Attention + FETA` with:

```text
mode                  dense
feta_enabled          false
first_dense_layers    2
first_dense_fraction  0.15
```

This should be visually equivalent to baseline apart from ordinary backend nondeterminism. It proves the patch plumbing does not perturb H3.

### Run 2 — sparse attention only

Suggested starting values:

```text
mode                  flex_sliding
temporal_window       40
spatial_radius        8
bridge_stride         40
first_dense_layers    2
first_dense_fraction  0.15
feta_enabled          false
```

Expect a compilation hit on the first sparse invocation. Judge steady-state time separately from first-run compile time.

Check the sparse and dense call counts in the run summary against the configured warmup. A sparse-kernel contract failure aborts sampling.

### Run 3 — FETA only

Use dense mode and enable FETA:

```text
mode              dense
feta_enabled      true
feta_strength     -1.0
feta_max_gain     1.10
feta_first_layer  6
feta_last_layer   42
```

Compare motion amplitude, temporal consistency, faces/hands, speech mouth shapes, and audio sync. If useful, raise `feta_max_gain` toward `1.15` before touching the weight.

### Run 4 — context windows only

Start with a generation whose target video latent length is larger than the window:

```text
window_frames   25
overlap_frames  8
stagger         true
blend           pyramid
segment_seams   blend
freenoise       true
audio_context   auto
```

For a pipe prompt, A/B `segment_seams=exclusive` and `freenoise=false` against the defaults with a fixed seed; the seam at each prompt change is the thing to compare.

Look specifically for:

- visible window seams;
- rhythm or speech discontinuities at window boundaries;
- subject identity jumps;
- camera-motion resets;
- uncovered/zeroed audio or video spans.

The implementation maintains separate audio and video weight accumulators, so every target element must have positive overlap weight.

### Run 5 — combined

Only after Runs 2–4 each behave independently:

```text
H3 attention: flex_sliding + conservative FETA
H3 context:   25 / 8 / stagger / pyramid
```

If the combined result regresses, disable FETA first. Sparse routing and context windows change the model's information topology; FETA is an amplifier and should be the last variable introduced.

## Knob semantics

### Attention

`temporal_window`
: Maximum H3-time separation for ordinary target-stream attention, measured on H3's 40 Hz timeline rather than in decoded frames. H3 audio advances by 1 tick; video advances by the native cumulative `1,4,4,4,4` cadence on that same axis. The default `40` is one second. For comparison, `12` is only 0.3 seconds and is an aggressive research setting.

`spatial_radius`
: Patch-grid Chebyshev radius for **cross-time video↔video** attention. Same-time video attention remains spatially dense.

`bridge_stride`
: Every N H3 timeline ticks, target K/V rows become temporal bridge keys available outside the local band. The default `40` is one second; `0` disables bridges.

`first_dense_layers`
: Keeps the first N H3 DiT blocks dense.

`first_dense_fraction`
: Keeps the first fraction of sampler steps dense when ComfyUI exposes the schedule in `transformer_options`.

### FETA

`feta_strength` on Sliding Attention and `feta_weight` on Enhance-A-Video use the same scale. A negative value selects automatic H3 weighting, zero disables the estimator, and a positive value sets the literal additive weight in `T + weight` (up to 256).

`feta_weight_per_frame` (optional, 0 = off) sets the weight to this value times the latent frame count `T` of the current window, so one setting works at any window length. It overrides a positive `feta_strength`; a `feta_strength` of zero still disables FETA. Automatic mode is the same thing at 0.25. Under uniform temporal attention the raw gain is `1 + weight / T`, but real attention keeps part of its mass on the same frame, so the mean raw gain sits below that. Automatic weighting (T/4) left most calls under the clamp of 1 in an 85-latent-window render (raw mean 0.944, 352 of 888 calls above 1); about T/2 (0.5 per frame, 42 at T=85) with `feta_max_gain` 1.3 was tried next. In a Dec 3 2026 same-seed test (two-window one takes of 13.7 s, Pika Flex 6-step, 0.6 MP, Sol sparse attention), 0.5 made the take cut at the end of the first context window on two seeds (new hair and framing; a pixel-jump ratio of 2.5 to 3.2), while FETA off and 0.25 stayed continuous (1.5 at most). At 0.25 FETA still changed the picture (about 21 dB PSNR against FETA off, where a repeat of the same take gives 29.5 dB), so H3 Forge Guidance defaults to 0.25.

`feta_max_gain`
: Hard safety cap on the resulting target-video attention-output multiplier.

### Context

`window_frames`
: Number of **H3 video latent frames** in each context invocation, not decoded output frames.

`overlap_frames`
: Requested minimum video-latent overlap before staggering; the node default is `8` for a `25`-latent window. Audio overlap is derived from physical H3 time rather than copied index-for-index.

`stagger`
: Moves interior windows using bounded ordered-halving phases. The first and last windows remain anchored and the requested overlap remains covered. Applies to single prompts and to `segment_seams=blend`; `exclusive` output ownership stays fixed and its context plan reports `stagger=off`.

`blend`
: `pyramid` applies weights `1,2,...,peak,...,2,1` across each complete window before normalized overlap-add. `overlap-linear` preserves H3Forge's former Kijai-style edge ramp, including first/last boundary handling. `flat` gives every covered prediction equal weight.

Existing saved workflows whose blend is `pyramid` intentionally acquire the new full-window triangle. Select `overlap-linear` to retain the former H3Forge weighting.

`segment_seams`
: How pipe-prompt boundaries are handled. `blend` (default): uniform staggered windows each carry the prompt of the beat they mostly cover and overlap-blend across the boundary; a beat shorter than the stride gets one window of its own that writes only inside the beat. `exclusive`: every beat writes only its own interval, a hard cut at the same latent on every step. Existing saved workflows acquire `blend`; select `exclusive` to retain the former behaviour.

`freenoise`
: FreeNoise shuffle of the video noise on the window grid before sampling, seeded from the sampler seed. Off leaves the sampler's noise untouched. Audio noise is never shuffled.

`audio_context`
: Audio input passed to each window forward. `auto` (default) passes the full clip audio whenever a single prompt or any pipe beat spans multiple windows so later windows of that prompt hear earlier utterances (`audio_context=full:<T>`), and slices a constant-length synchronized audio window on multi-beat pipe timelines where every beat fits in and runs in a single window (`audio_context=window:<W>/<T>`), bounding cross-beat audio visibility to the window span (adjacent beats still share window overlaps, and single-window clips stay on full audio). `window` and `full` force either mode explicitly.

### Timeline prompt

`global_prompt`
: An optional shared anchor included in every segment before that segment is independently encoded. It saves repetition; it is not a separate globally attended token bank.

`segment_durations`
: Comma- or newline-delimited positive relative durations, with exactly one value per `|` segment. Empty means equal spans. Each beat owns a contiguous interval at the nearest native token boundaries, reported as decoded `prompt_frame_cuts`. Only predictions for the same beat are fused; sub-grid beats are rejected.

### NAG

`nag_scale`
: Attention-space extrapolation strength between positive and negative text contributions. Start at `3.0`; H3 is distilled and single-stream, so do not import Wan-scale defaults.

`nag_tau`
: Maximum ratio of guided to positive L1 norm per target token, over all heads and channels. Find a stable value, then leave it fixed and tune `nag_scale`.

`nag_alpha`
: Blend of the guided feature back toward the positive feature.

`nag_sigma_end`
: NAG applies while the current sigma is at or above this value; below it, blocks run untouched.

`first_block` / `last_block`
: Inclusive DiT block range that receives the sidecar delta.

`video_strength` / `audio_strength`
: Per-modality multipliers on the injected delta for target video and audio rows.

## Important compatibility notes

- Use one sparse kernel per model. Native ComfyUI Sol owns a chunked block producer and reinstalls an attention override at sampler preparation. The separate `SolAttnH3` pack sets `optimized_attention_override` and stamps the blocks. Forge preserves that override for guidance, rejects packed dense fallback on active legacy Sol blocks, and allows its exact prefix computation. Set the legacy dense warmup to zero for guided runs. Its packed NAG mode requires equal text lengths. The native Sol producer supports unequal text lengths.
- H3Forge Context Windows *can* be used without H3Forge Attention.
- FETA can be tested with `mode=dense`.
- Sparse kernel failures and active guidance failures abort the run. Older workflows can still supply the retired `strict` field on the attention and NAG nodes. The sparse/dense counters refer to main attention dispatch. NAG and FETA each count guided blocks.
- This is inference experimentation, not a claim that MiniMax trained H3 with this exact sparse topology.
- MiniMax describes native sparse-attention training, while the released ComfyUI inference path is dense. Start from the one-second default and treat shorter windows as an explicit quality/speed sweep.

### Composing with ComfyUI-KJNodes

Kijai's KJNodes ships several native-H3 utilities. Only the feed-forward chunker belongs in the default H3Forge model chain:

```text
selected H3 model
  → MiniMax H3 Chunk FeedForward
  → H3 Forge — Chained A/V Context Windows   (or Timeline Context Windows, which also emits the latent)
  → H3 Forge — Sliding Attention + FETA
  → scheduler and guider
```

- **MiniMax H3 Chunk FeedForward** — chunks the packed-token rows of each SwiGLU feed-forward block. Those rows are independent, and INT8 activation quantization is per-token, so the operation is intended to match the unchunked model while reducing peak activation memory. Start with KJNodes' defaults, `chunks=2` and `seq_threshold=4096`. H3Forge patches context/attention behavior at different seams, so the chunker composes with sparse and context-window runs, but it is gated rather than assumed: keep it **out** of the native baseline (Run 0 / `B0`), then verify it once against that unchunked baseline with fixed seeds (`BLACKWELL_TEST_MATRIX.md`, KJNodes composition checks). Leave it enabled only after that equivalence check passes; otherwise a chunker discrepancy would be misattributed to H3Forge in every later comparison.
- **MiniMax H3 Token Counter** — optional diagnostics only. It passes the latent and conditioning through while reporting the true packed count for text, references/keyframes, audio, and video. Add it when investigating attention cost or kernel limits; it does not need to occupy the canonical model chain.
- **MiniMax H3 Low VRAM Attention** — experimental and intentionally excluded from the canonical H3Forge workflow. It replaces H3 block/attention forwards and may split the attention override into head groups. Before combining it with H3Forge, require a fixed-seed equivalence run with FETA disabled; sampled FETA gain is not guaranteed to remain global across separate head-group calls.

### Approximate accelerators

- **ComfyUI-MiniMaxH3-FirstBlockCache** replaces/skips the remaining block stack and warns against combining it with another `double_block` replacement — that is a direct conflict with H3Forge's block stamping and context surgery. Do not combine; benchmark it in isolation with fixed seeds.
- **ComfyUI-Spectrum-MiniMax-H3** forecasts post-transformer features and skips selected transformer evaluations; its own documentation notes it changes the denoising trajectory. Keep it out of any workflow whose purpose is proving H3Forge or NAG behavior.

## Test locally

The tests cover scheduler coverage, exclusive beat ownership, FP32 fusion, shared audio visibility, reference payload equality, native-length conditioning, sparse-mask cache behavior, and both node/control wiring orders. The integration tests extract the specific contracts from a real Comfy checkout without loading weights; NAG projection tests execute its actual Attention and DiTBlock classes with toy weights and a CPU reference for the fused rotary kernel.

```bash
H3FORGE_COMFY_SOURCE=/path/to/ComfyUI PYTHONPATH=. python -m pytest -q tests
ruff check h3forge tests __init__.py .github/scripts
```

Without `H3FORGE_COMFY_SOURCE`, native-contract tests explicitly skip. CI supplies the pinned checkout and runs them. CPU assertions establish mechanics, not image quality; retained GPU results and their limits live in [audit-repairs.md](docs/audit-repairs.md).

## Review policy

This hobby project uses one review round, fixes to that round, and green CI before merge. Repairs do not trigger an automatic new review round. The former seven-round review router and scheduled nudges have been removed; CI and merge announcements remain.

## Design lineage and nearby work

H3Forge is an original implementation informed by native ComfyUI's MiniMax-H3 packed layout and wrapper seams, [ComfyUI's context-window pyramid and ordered-halving sequence](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/context_windows.py), WanVideoWrapper's context scheduling, and Enhance-A-Video/FETA's off-diagonal temporal-attention gain. The H3 ecosystem now has several useful neighboring projects:

- [ComfyUI-SolAttn-H3](https://github.com/quzopl/ComfyUI-SolAttn-H3) demonstrates disciplined sparse-attention integration, named fallback reasons, self-tests, and per-run telemetry. H3Forge keeps its own H3-aware sparse topology and now applies the same principle of reporting the actual context plan it ran.
- [ComfyUI-YCNodes-MiniMax-H3](https://github.com/yichengup/ComfyUI-YCNodes-MiniMax-H3) introduced a practical global/local Prompt Relay UI with explicit segment lengths. [T8's MiniMax H3 nodes](https://github.com/T8mars/comfyui-minimax-h3-audio-T8) go further with validated frame/second/percent ranges and absolute-timeline projection across sequential long-video segments. H3Forge independently adopts the small composable part that fits its different mechanism: a repeated global anchor and exact unequal relative spans for independently encoded context-window prompts.
- [ComfyUI-MMH3Tools](https://github.com/ckinpdx/ComfyUI-MMH3Tools) and [ComfyUI-H3-Toolkit](https://github.com/wordbrew/ComfyUI-H3-Toolkit) are stronger at H3 frame/audio-grid utilities, workflow validation, and staged long-video mechanics. H3Forge continues to use its own synchronized per-denoise A/V windows with transplanted absolute positions rather than importing a sequential continuation engine.
- [ComfyUI-MiniMax-H3-LongMedia](https://github.com/vizart-vj/ComfyUI-MiniMax-H3-LongMedia) is a fuller end-user long-media system with sequential execution, continuation overlap, streaming/offload, and a memory governor. H3Forge remains the smaller inference-surgery layer and composes with KJNodes' feed-forward chunker instead of duplicating that application shell.
- [H3-Optimizations](https://github.com/Zironic/H3-Optimizations) provides unusually thorough GPU diagnostics and benchmark harnesses. H3Forge's retained artifact and Blackwell matrix serve the same evidence goal, but its benchmark coverage is still less mature.

These are design comparisons, not copied source. In particular, T8 is GPL-3.0-or-later while H3Forge is Apache-2.0; H3Forge's duration routing and reporting here were implemented independently against its existing data path.

No upstream model weights are included.

## License

Apache-2.0. See `LICENSE`.

# Plato's Key: research findings and engine plan

Status: research and plan only. No code changed. Evidence labels: **[source]** = read from the primary source or repo file,
**[author]** = reported by the ComfyUI implementation author, **[unverified]** = not checked.

## 1. What the sources say

- **Stanford Hazy Research post** [source, page loads]. Factual-recall transfer between LLMs by swapping one hidden
  state: orthogonal Procrustes rotation plus one global scale. Median transfer 41% (range 34–46%) vs 55% self-swap;
  rotation retains a median 73% of self-swap. Dark-memory recovery 18% is in the text. Ridge regression, a trained MLP
  and whitened rotation do not significantly beat the rotation on facts (ridge is better in 1 of 20 pairs, worse in 11).
  The post measures factual recall, not generation quality. The brief's author names (Cheng, Liu, Yau, Ré) and "12 models /
  8 families" were not checked [unverified].
- **ComfyUI-H3-Text-Encoders** [source, code read]. `platos_key_core.py` has two fitters, both in float64 on CPU:
  - `fit_platos_key`: Procrustes via thin SVD of `Xc^T Yc`, then a closed-form scale.
  - `fit_ridge_key`: `W = solve(Xc^T Xc + λI, Xc^T Yc)` with `torch.linalg.solve` (no explicit inverse).
  Keys are safetensors with tensors `R` (or `W`), `scale`, `donor_mean`, `target_mean`, and string metadata
  (`format=platos_key_v1`, `method`, `donor_layers` or `donor_layer`, `d_donor`, `d_target`, `ridge_lambda`).
  The apply path handles multi-layer concat, then RMS normalization, then the matrix product. `apply_platos_key` is
  truncated in my read, so the exact ridge apply formula and its scale handling still need one more read [unverified].
- **Pre-calibrated keys on Hugging Face** [source, file list]. `Alissonerdx/TE-PK-Minimax-H3` has keys for the
  MiniMax-H3 target from these donors: Qwen3.5 0.8B/2B/4B/9B, Qwen3.8 27B, Gemma4 e2b/e4b/12b/26b_a4b/31b, and Inkling2
  mini. Each donor has up to four variants: `ridge` (same tokenizer), `ridge_4layer` (legacy word-span), `ridge_charov`
  (character-overlap alignment), and `lora` (needs a bundled rank-32 text-encoder LoRA). Also `metrics.json`. Gated: no.
- **Author's claims about H3** [author]. Procrustes R² ≈ 0.04 on H3's layer-50 unnormalized 5120-dim space; ridge
  R² 0.990–0.992 on same-tokenizer Qwen encoders. The engineering notes say H3's space has anisotropic outlier channels.

**Conflict to note, not to resolve yet:** Stanford finds ridge does not beat rotation for factual recall. The H3 author
finds ridge far beats rotation for H3 conditioning. These measure different things (factual key transfer vs hidden-state
R² for a diffusion conditioner). For us, the only evidence that counts is our own generation comparison. The H3 numbers
argue against Procrustes as the first shipped method.

## 2. Corrections to the brief

- **No TorchSharp or MathNet.** The engine is pure C# on `IBackend`. The runtime transform is `(x - mu) @ W + mu_t`
  using existing matmul and add ops. Calibration needs a linear solver. I found no shared Cholesky, SVD or solve in
  `src/` (grep for `Ridge|Procrustes|Cholesky|Svd|Eigen` hits only comments and a column-pivoted QR in
  `ThreeD/Geometry/DualGridVoxelizer.cs`). Write one shared solver in Core, not inside the ThreeD package.
- **Adapters are per (donor, target) pair, not general.** Every shipped key targets H3's Qwen3-VL-32B space. So the
  registry key is the target contract plus the donor, not "any encoder".
- **Recipe-owned contract.** Per `docs/Agents/ENGINE_PATTERNS.md` (Recipe Contract), the recipe owns family defaults,
  and an unregistered family throws. The allowlist should follow the same rule.

## 3. Where it plugs in (engine seam)

- `MiniMaxH3ImageRecipe` loads `MiniMaxH3TextEncoder` through `MiniMaxH3Components.LoadTextEncoder(assets.TextEncoder,
  …)` and hands it to `MiniMaxH3ImageRecipePipeline`. The encoder returns the unnormalized last hidden state
  `[textLen, 5120]` F32 (`MiniMaxH3TextEncoder.cs`).
- `MiniMaxH3ImageAssets.Resolve(ditFile, ComponentOverrides)` already takes overrides, and `ComponentOverrides.Qwen`
  is the text-encoder slot. So a donor encoder can be substituted there without touching the DiT.
- The adapter sits after the encoder's output and before the pipeline, with `IFinalHiddenStateEncoder` as the
  donor-side abstraction. Its `Encode` returns `[1, T, H]` F32, which matches what the adapter needs.
- **Default off.** With no adapter selected, the path is byte-for-byte the current one.

## 4. Design

1. **Adapter file reader.** Read the existing ComfyUI safetensors keys directly. No new format is needed; the HF files
   are already usable. Add a validator for `format`, `method`, `d_donor`, `d_target`, and the layer selection.
2. **Runtime transform.** A `ConditioningAdapter` implementing `(x - donor_mean) @ W * scale + target_mean` (ridge),
   and Procrustes as a second method only after ridge ships. Compute in F32 and cast back to the pipeline dtype.
3. **Compatibility registry (the allowlist).** One checked-in JSON table, one row per working pair:
   `{ targetRecipe: "minimax-h3-image", targetEncoder: "qwen3vl-32b", targetLayer: 50, targetNorm: none,
   donor: { family, hiddenSize, tokenizer }, method, variant, status: "verified" | "candidate" }`.
   The loader fails closed on anything not listed, with a message that names the nearest working pair.
   Only `status: "verified"` rows can be selected by default. `candidate` rows need an explicit opt-in flag.
4. **Token alignment.** Exact token alignment first, and only when the donor and target tokenizers match. Check the
   tokenizer identity by comparing vocab or merges hashes in code, not by name. Character-overlap alignment is a later
   milestone, not part of the first ship.
5. **Calibration tooling (later).** Offline, separate from generation. Needs the target encoder run over a calibration
   corpus (memory: H3 text tower is ~49 GB at 16-bit, so this runs on the 4090 session, not the 3060). Validate on a
   held-out split. Report cosine (mean and 10th percentile), MSE, R², relative L2.

## 5. Milestones

| # | Deliverable | Notes |
|---|---|---|
| M1 | Adapter loader and validator (safetensors, metadata) | Reads the HF files as-is |
| M2 | Shared ridge solve helper (Core) and ridge runtime transform (F32) | Used by M6 too |
| M3 | Parity test against the Python reference on a fixed tiny fixture | Note BF16 rounding: an F32 fixture differs by about 1e-3 |
| M4 | Compatibility registry and fail-closed selection | The allowlist |
| M5 | H3 integration via `ComponentOverrides.Qwen`, default off | Day-one pairs: Qwen3.5 (0.8B–9B) and Qwen3.8 27B, ridge variant |
| M6 | Calibration and validation tool | Later |
| M7 | Procrustes runtime method | Later, low priority given the H3 R² numbers |
| M8 | Character-overlap alignment (`ridge_charov`), Gemma4 pairs | Later |
| M9 | `lora` variants | Out of scope for the first pass |

## 6. Tests and acceptance

- Unit: identity adapter returns input; ridge matches a closed-form solve on a random problem; dims differ; means and
  scale applied; output dtype and device; last-dimension only.
- Parity: C# output against `platos_key_core.py` on the same keys and inputs, tolerance set by BF16 rounding.
- Compatibility: a wrong donor or target fails with a named error; an unlisted pair never loads by default.
- Generation (the real gate): fixed seed, same settings, compare (a) H3 with its own Qwen3-VL-32B, (b) donor encoder
  with no adapter, (c) donor encoder with the adapter. Run on the 4090 when needed, per memory. Embedding similarity alone
  is not an acceptance criterion.

## 7. Open items

- Read the rest of `apply_platos_key` and `PlatosKeyPatchCLIP` to confirm the ridge apply formula and the layer index
  convention (H3 truncates to 50 layers).
- Confirm the Qwen3.5 and Qwen3.8 encoders we already have expose the layer and norm the keys were fit on.
- Check whether the Qwen tokenizers match H3's Qwen3-VL tokenizer. The engineering notes say so, but it is not proven here.
- Decide where the registry JSON lives. Options: under `ModelAssets` (metadata) or beside the recipe.

## 8. Recommendation

Implement M1–M5 as the first milestone: ridge, same-tokenizer Qwen donors, H3 only, default off, with a fail-closed
registry. Defer Procrustes, calibration tooling, character-overlap and LoRA. Whether this is a real improvement is an
empirical question for the generation gate, not something the embedding numbers settle.

TL;DR: Plato's Key is a linear map from one encoder's hidden states into another's. The engine can do this in pure C#
on existing ops. Pre-calibrated keys exist only for H3's target space, so the allowlist is keyed on donor plus target,
and ridge on same-tokenizer Qwen is the first thing to ship.

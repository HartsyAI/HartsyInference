---
name: add-model
description: Port a newly released model to HartsyInference and its SwarmUI extension.
---

# Port a model

<goal>

Cover the official and ComfyUI feature set on real weights. Report missing features as unfinished.
Refuse unsupported options explicitly. Follow `docs/Agents/ADD_MODEL.md` for engine rules and
`docs/Agents/AGENTS.md` for PRs, testing and release order. Paths here start at the repository root.

</goal>

## Scope and reference

1. Pin the upstream code, model card, ComfyUI and diffusers revisions. Compare all variants, repacks,
   quantizations, sizes, hashes, licences and access conditions. Check actual headers against configs.
   Inspect ComfyUI loaders for hard-coded defaults, key remaps, VAE layout and encoder taps.
2. Compare official, ComfyUI, diffusers, SwarmUI and engine support per feature. Include editing,
   masks, references, controls, adapters, LoRA, sampling, prompt formats and modality-specific inputs.
   Flag hosted-only features. Check SwarmUI class IDs via `ListModels`, the Engine catalog and sibling recipes.
   Record only durable upstream differences and unresolved questions under `docs/Research/`.
3. Map each feature to reusable code or a missing component. Look for `CheckpointConvertUtils`,
   `ReferenceImageResolver`, `Img2ImgSetup`, `SchedulerFactory`, `CfgHelper`, shared RoPE and attention,
   `VisionTokenSplice`, `QuantizedWeightPolicy` and `LoraStack`. Check each caller's ownership.
4. Run official inference and ComfyUI in isolation before porting. Use a scratch venv and separate port.
   Match GPU, weights, quantization, precision, resolution and settings. Save inputs, encoder outputs,
   noise, schedule, first prediction and final latents. If official code is blocked, identify the substitute.
   Without a reference, mark parity unverified.

## Resource boundaries

<resources>

- Use isolated tools and environments. Do not install system-wide. Keep delegated work off live Swarm
  and GPUs. Verify findings before relying on them.
- Flag non-commercial weights in the catalog, docs and extension README.
- Check existing storage first (`/mnt/model-storage/Models` on the shared Linux host). Confirm file, source
  and size with the user before downloading. Respect access terms. Verify SHA-256 against pinned LFS metadata.
  Swarm's `ModelBrowserStartDownload` takes session, URL, type and a basename without extension.
  Poll `ModelBrowserListDownloads`.
- On the shared Linux host acquire the device lock under `/tmp/claude-1000/` (`gpu4090.lock` or
  `vk_3060.lock`). Verify physical device in engine logs. Before restarts or timing, require ten quiet minutes
  across the queue, competing processes, restarts, AudioLab and LLM. Monitor `nvidia-smi` throughout.
  Where installed, use `swarm-quiet-window.sh` before and `--verify-since <UTC-start>` after.
  Compare request counts with your own. Discard contaminated batches, including exit 4.
- Obtain approval before touching live Swarm. Wait for active work to finish. Restore original code, environment
  and service state after testing. Leave other operators' stopped services alone.

</resources>

## Implement and compare

Build from header and conversion through conditioning, core layers, sampler, codec and recipe.
Compare saved intermediates at each boundary. Label tiny reference transcriptions that share assumptions.
Register variants, side-model hashes, capabilities and licences. Keep unsupported inputs visible with
`NotSupportedException`. Check masks, gated splits, quantized key remaps, BF16 overflow and temporary tensor
ownership. Rebuild after merges and retest callers of shared code.

| Task | Representative inputs and checks |
|---|---|
| Image | At least six prompts covering simple and complex scenes, people, lettering and native format. Add instruction, mask and multiple references for edits. Inspect every result and compare SSIM. |
| Video | Short and long clips, text, image, endpoint frames and audio if supported. Compare first step, motion and continuity. |
| Audio | Short, long, multilingual and reference inputs. Check WER for speech, duration, spectrum, loudness, clipping and silence. |
| LLM or VLM | Chat, long context, tools and images. Compare first-token logits, greedy tokens and tokens/s. |
| Vision | Labelled images, task metric and visual overlays. |
| 3D | Text, single and multiple views. Compare reference renders, vertex counts and turntable frames. |

## Consumer verification

Work in a separate branch of `HartsyAI/SwarmUI-HartsyInference-Backend`. Map class ID, family and kind
in `Generation/ModelSupport.cs`. Expose inputs, variant defaults and refusals. Update model lists and
licence notices. Keep release builds on published engine APIs.

For an approved local deployment, build Release for the host framework. Apply the temporary extension diff
and set `UseLocalHartsy=true`, `HartsyRepo=<worktree>`. Check for stale extension builds. On systemd,
stop and wait for port and lock release before clearing failed state and starting. Verify the deployed
Engine DLL matches the build.

Run the full set through SwarmUI first. For images POST to `/API/GetNewSession`, `/API/ListModels` and
`/API/GenerateText2Image`. Use AudioLab for audio. Report any missing consumer route. Check the matching
CLI command and HTTP route for identical deterministic output. Regression-check Krea2-Turbo and Z-Image-Turbo
after deployment. Restore and verify the original setup.

## Deliverables

Update modality status and parity evidence with exact pins, hardware, dtype, tolerances and limits.
Link engine and extension draft PRs. Name the required published version. Report the feature matrix, samples,
failures and next work. Compare load time, ms/step, engine time, API wall time and peak VRAM with the matched
official and ComfyUI baselines. Keep evidence of missing or blocked runs explicit.

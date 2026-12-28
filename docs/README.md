# Documentation map

Keep what code cannot recover: design constraints, upstream provenance, format traps, reference disagreements,
verification evidence and unresolved work. Not implementations, file trees, task journals or benchmark tables —
git preserves removed history.

| Need | Read |
|---|---|
| Coding rules | [CODE_STYLE.md](CODE_STYLE.md) |
| Attention semantics, numerical permissions and kernel planning | [ATTENTION_CONTRACT.md](ATTENTION_CONTRACT.md) |
| Attention compatibility adapters and their removal evidence | [ATTENTION_COMPATIBILITY.md](ATTENTION_COMPATIBILITY.md) |
| Mandatory common attention cases, optional backend capabilities and current admission gaps | [ATTENTION_SUPPORT.md](ATTENTION_SUPPORT.md) |
| Generic layout ops: strided views, strided copy and accumulate, pad | [BACKEND_OPS.md](BACKEND_OPS.md) |
| Current model support and model-specific gaps | [Checklists/MODEL_STATUS.md](Checklists/MODEL_STATUS.md) |
| Which models have been run on Vulkan | [Checklists/VULKAN_STATUS.md](Checklists/VULKAN_STATUS.md) |
| Vulkan LLM and MoE: measured gap to CUDA and the port plan | [VULKAN_MOE_PLAN.md](VULKAN_MOE_PLAN.md) |
| Cross-cutting open work | [Checklists/ROADMAP.md](Checklists/ROADMAP.md) |
| Comfy-Org repo rollout: pinned inventory, phases, target and current state per repo | [Checklists/COMFY_ORG_ROLLOUT.md](Checklists/COMFY_ORG_ROLLOUT.md) |
| Real-weight numerical evidence | [Checklists/PARITY_VERIFICATION.md](Checklists/PARITY_VERIFICATION.md) |
| Open Vision Banana 9B completion: the tasks, owners and pass rules; the GPU run list is in `tools/ovb/GPU_JOB.md` | [Checklists/OVB9B_COMPLETION_SPEC.md](Checklists/OVB9B_COMPLETION_SPEC.md) |
| DeepSeek-V4.1-Flash rented-GPU runbook and frozen gates | [Checklists/DSV41_RENTAL_RUNBOOK.md](Checklists/DSV41_RENTAL_RUNBOOK.md) |
| ERNIE-5.5-Flash-Base one-pod real-weight run: pod, volume, pinned download, checks, expected output | [Checklists/ERNIE55_POD_RUNBOOK.md](Checklists/ERNIE55_POD_RUNBOOK.md) |
| Qwen4-35B-A3B pod run plan: features covered, pod spec, pinned downloads, stages of `scripts/qwen4_pod_run.sh`, fixed gates | [Checklists/QWEN4_POD_RUNBOOK.md](Checklists/QWEN4_POD_RUNBOOK.md) |
| FastFrames rented-GPU runbook: hardware per run, weights and hashes, the pod script, what to return | [Checklists/FASTFRAMES_GPU_RUNBOOK.md](Checklists/FASTFRAMES_GPU_RUNBOOK.md) |
| ActionMeshV2: asset motion, checkpoint pins and research restrictions | [Research/ACTIONMESHV2_ARCHITECTURE.md](Research/ACTIONMESHV2_ARCHITECTURE.md) |
| CoWTracker2 point tracking, research terms, output conventions and outstanding validation | [Research/COWTRACKER2_ARCHITECTURE.md](Research/COWTRACKER2_ARCHITECTURE.md) |
| GLM-5.4 middle-layer recurrence, index sharing, two-cache attention and evidence | [Research/GLM54_ARCHITECTURE.md](Research/GLM54_ARCHITECTURE.md) |
| CoLa3D geometry decoder and prompt inputs: key groups, shape VAE relation, unverified prompt conventions | [Research/COLA3D_GEOMETRY_DECODER.md](Research/COLA3D_GEOMETRY_DECODER.md) |
| World live viewer (`--view`): pacing, control schemes, adding one for a new world model | [Research/WORLD_LIVE_VIEWER.md](Research/WORLD_LIVE_VIEWER.md) |
| Qwen-VL image resize: PIL bicubic as the Hugging Face processor, measured on the Qwen3.5 tower, per caller | [Research/QWEN_VL_IMAGE_RESAMPLE.md](Research/QWEN_VL_IMAGE_RESAMPLE.md) |
| Packed INT8 Qwen3-VL decode with a LoRA adjunct: a false alarm (each side decoded its own argmax), closed | [Research/QWEN3VL_INT8_LORA_DECODE.md](Research/QWEN3VL_INT8_LORA_DECODE.md) |
| Hunyuan3D-2.1 shape model: source spike, MoE and reuse map, licence | [Research/HUNYUAN3D_2_1_SHAPE_ARCHITECTURE.md](Research/HUNYUAN3D_2_1_SHAPE_ARCHITECTURE.md) |
| Hunyuan3D shape models: pins, licence terms, upstream-to-C# stage map, findings | [Research/HUNYUAN3D_ARCHITECTURE.md](Research/HUNYUAN3D_ARCHITECTURE.md) |
| Hunyuan3D Paint (texturing): pins, hashes, licence, 2.5D UNet, renderer and bake, reuse map | [Research/HUNYUAN3D_PAINT_ARCHITECTURE.md](Research/HUNYUAN3D_PAINT_ARCHITECTURE.md) |
| Hunyuan3D Part (P3-SAM segmentation, X-Part decomposition): pins, weights, licence, reuse map | [Research/HUNYUAN3D_PART_ARCHITECTURE.md](Research/HUNYUAN3D_PART_ARCHITECTURE.md) |
| FLUX.3 Image Klein: architecture, gap analysis against BFL code, licence and gating, file sizes, real-weight results | [Research/FLUX3_KLEIN_ARCHITECTURE.md](Research/FLUX3_KLEIN_ARCHITECTURE.md) |
| Magenta RealTime 3 (live music with style changes while it plays): CLI, engine stream, WebSocket protocol, measured speed, what is missing | [Checklists/MODEL_STATUS_AUDIO.md](Checklists/MODEL_STATUS_AUDIO.md#magenta-realtime-3) |
| ACE Music V1 Flash (songs from a description and lyrics): stages, licence limits and credit, options, known static, what is missing | [Checklists/MODEL_STATUS_AUDIO.md](Checklists/MODEL_STATUS_AUDIO.md#ace-music-v1-flash) |
| Unlimited-SVG (image to SVG text): pins, licence, tower and decoder shape, reference method, evidence, what the pictures show, limits | [Research/UNLIMITED_SVG_ARCHITECTURE.md](Research/UNLIMITED_SVG_ARCHITECTURE.md) |
| Haru-4B and Haru-122B (full-duplex speech-to-speech): pins, constants, frame loop, codec key map, reuse map, the NVFP4 mixture-of-experts trunk, evidence | [Research/HARU_ARCHITECTURE.md](Research/HARU_ARCHITECTURE.md) |
| Loxi-Edit checkpoints, causal video windows and the Wan rotation comparison | [Research/LOXI_EDIT_ARCHITECTURE.md](Research/LOXI_EDIT_ARCHITECTURE.md) |
| PixRenderer streaming, interval projection, rolling attention and pixel readout | [Research/PIXRENDERER_ARCHITECTURE.md](Research/PIXRENDERER_ARCHITECTURE.md) |
| WearAct frame mapping, token times and block sampling | [Research/WEARACT_ARCHITECTURE.md](Research/WEARACT_ARCHITECTURE.md) |
| Bernini-R (ByteDance, Wan 2.1 1.3B and Wan 2.2 A14B fine-tunes): pins, what differs from plain Wan, guidance modes, memory | [Research/BERNINI_R_ARCHITECTURE.md](Research/BERNINI_R_ARCHITECTURE.md) |
| Duo v1 weights (inclusionAI): pins and hashes, distributed-checkpoint format, qkv and fc1 layout traps, merge numerics, AdaLN tables, licence terms | [Research/DUO_V1_WEIGHTS.md](Research/DUO_V1_WEIGHTS.md) |
| Kim_Vocal_2 vocal separator (UVR MDX-Net): pins, graph, pipeline constants, licence status, engine surface | [Research/KIM_VOCAL2_SEPARATOR.md](Research/KIM_VOCAL2_SEPARATOR.md) |
| Inworld Voice Isolator (48 kHz speech isolation, offline and realtime): pins, hashes, licence, network, stream semantics, engine surface | [Research/VOICE_ISOLATOR_ARCHITECTURE.md](Research/VOICE_ISOLATOR_ARCHITECTURE.md) |
| Pixal3D: source spike, TRELLIS.2 reuse map, projection conditioning, NAF, licence, weights inventory | [Research/PIXAL3D_ARCHITECTURE.md](Research/PIXAL3D_ARCHITECTURE.md) |
| Grog3D: source spike, pins, licence, shared assets, VGGT-Omega and point-conditioning map, reference strategy | [Research/GROG3D_ARCHITECTURE.md](Research/GROG3D_ARCHITECTURE.md) |
| Hunyuan3D-Omni (control encoder on the 2.1 shape model): pins, weights, licence, reuse map | [Research/HUNYUAN3D_OMNI_ARCHITECTURE.md](Research/HUNYUAN3D_OMNI_ARCHITECTURE.md) |
| 3D weights inventory: which files are linked, repacked and self-hosted, with the licence terms that bind a host | [Research/WEIGHTS_HOSTING_3D.md](Research/WEIGHTS_HOSTING_3D.md) |
| Hosting the repacked 3D weights: the upload set with hashes, the licence files, the checks and the steps | [../tools/WeightsMirror/README.md](../tools/WeightsMirror/README.md) |
| Mesh post-processing and PBR baking toolkit: algorithms, conventions, limits against cumesh and xatlas | [Research/MESH_POSTPROCESS.md](Research/MESH_POSTPROCESS.md) |
| What a 3D host needs from the engine: today's mesh contract, the additive API proposal | [Research/HARTSY3D_ENGINE_PREREQS.md](Research/HARTSY3D_ENGINE_PREREQS.md) |
| MiniMax-H3-Image architecture: header facts, ComfyUI reference constants, plan corrections, open items | [Research/MINIMAX_H3_IMAGE_ARCHITECTURE.md](Research/MINIMAX_H3_IMAGE_ARCHITECTURE.md) |
| H3-Image-to-Splat (ComfyUI workflow pack): what it is, the ring 1 orbit preset, differences from upstream, evidence | [Research/H3_IMAGE_TO_SPLAT.md](Research/H3_IMAGE_TO_SPLAT.md) |
| H3-Image-to-Splat, the splat half (on hold): phases, reusable owners, the failed DA3 camera-pose check, recommendation | [Research/H3_SPLAT_HALF_PLAN.md](Research/H3_SPLAT_HALF_PLAN.md) |
| Bria RMBG 3.0 (background removal as a Fibo 2.0 edit): pins, weights layout, fixed instruction, dynamic shift, licence, why VRMBG-3.0 is out | [Research/RMBG3_ARCHITECTURE.md](Research/RMBG3_ARCHITECTURE.md) |
| RMBG 3.0 evaluation: the parity protocol, image set, matte metrics and what has been measured against diffusers | [Research/RMBG3_EVALUATION.md](Research/RMBG3_EVALUATION.md) |
| Ideogram 4.6 dev (editing and text-to-image): deltas from Ideogram 4, reference tokens, snapback, checkpoint layouts, licence, memory and phase plan | [Research/IDEOGRAM_4_6_ARCHITECTURE.md](Research/IDEOGRAM_4_6_ARCHITECTURE.md) |
| Idol, Idol-turbo and Budget3D (image to Gaussian splats, token budget): pins, files and hashes, pipeline constants, licences, settled reference questions | [Research/IDOL_BUDGET3D_ARCHITECTURE.md](Research/IDOL_BUDGET3D_ARCHITECTURE.md) |
| SAM 3D Objects (image + mask to Gaussian splats with pose; the mesh decoder is not ported): licence text, stage map, constants, checkpoint layouts of the ungated mirror, MoGe, device memory at 8 GiB, CPU parity against upstream, colour-path trace | [Research/SAM3D_OBJECTS_ARCHITECTURE.md](Research/SAM3D_OBJECTS_ARCHITECTURE.md) |
| Ling-3.3-flash dense decoder and first-layer reference | [Research/LING_33_FLASH_ARCHITECTURE.md](Research/LING_33_FLASH_ARCHITECTURE.md) |
| Hy4 Flash (Tencent, 220B MoE with Engram, iHC and indexed attention): pins, licence terms, architecture constants, weight sizes, key map, open questions | [Research/HY4_FLASH_ARCHITECTURE.md](Research/HY4_FLASH_ARCHITECTURE.md) |
| Sage S2.1 Flash (`glm5_next`: KDA + NoPE compressed-pool DSA layers under mHC, 288-expert clamped-SwiGLU MoE, MTP, vision, SciPerception projectors): pins, licence, key layout traps, FP8 quantized set | [Research/SAGE_S21_FLASH_ARCHITECTURE.md](Research/SAGE_S21_FLASH_ARCHITECTURE.md) |
| Universal Brain (Meta FAIR EEG encoder, research use, CC-BY-NC-4.0): pins, what runs, scope and refusals, evidence | [Research/UNIVERSAL_BRAIN_ARCHITECTURE.md](Research/UNIVERSAL_BRAIN_ARCHITECTURE.md) |
| Amazon Ergo (1.1T MoE, sandwich norms + residual gates, ungated relu² experts, MXFP4): pins, licence terms, architecture constants, checkpoint layout and sizes, key map, tokenizer and template, what the engine reuses and lacks | [Research/ERGO_ARCHITECTURE.md](Research/ERGO_ARCHITECTURE.md) |
| Debugging traps | [Checklists/TROUBLESHOOTING.md](Checklists/TROUBLESHOOTING.md) |
| Multi-GPU configuration | [MULTI_GPU.md](MULTI_GPU.md) |
| Embedding the engine in a host application: the public entry points | [HOST_INTEGRATION.md](HOST_INTEGRATION.md) |
| Proving a numerical change on a GPU: op fixtures and generation captures | [VERIFICATION.md](VERIFICATION.md) |
| Settings: where they live, how to change them | [SETTINGS.md](SETTINGS.md) |
| Reproducible community performance | [Benchmark guide](../benchmarks/README.md) |

## Maintenance

- Read only the relevant document or section; search before loading a long reference. One fact, one home — link
  to measurements instead of copying them into a README or plan.
- Agent files (`AGENTS.md`, `docs/Agents/`, skills under `docs/Agents/skills/`) target current Claude models. Write them
  to the [Claude prompting best practices](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices):
  state the goal and the reason for each rule, phrase rules positively, separate sections with XML tags, and drop
  CRITICAL or MUST emphasis, which current models tend to over-apply.
- Status rows carry a verdict and a details link. Evidence records checkpoint/variant, backend, reference,
  metric/tolerance, date and limitations. A coherent output is not full numerical parity.
- Quote a measurement as an absolute number against an external baseline ("1.671 s/step against ComfyUI's
  1.660 s/step"), never against our own past, and never present an estimate as a measurement.
- A fixed bug earns doc space only for the diagnostic a future reader would reuse — not the incident, the dates
  or the commit that caused it. Default to writing nothing; the changelog already has the history.
- Delete completed checklist items once their unique evidence lives in the matching status or parity doc. Remove
  implementation walkthroughs after the code ships, keep exact constants, layouts, source links and
  disagreements, and keep unresolved questions explicit.
- Research dates describe the source snapshot, not implementation status: check code and status before treating
  an old build plan as open work.
- Generated reports, local run artifacts, tokenizer data and fixtures are not agent onboarding material.

# Bernini-R architecture

Source snapshot 2026-12-09. Bernini-R is ByteDance's renderer-only video generation and editing model: a fine-tune of Wan 2.1
T2V-1.3B and of the Wan 2.2 T2V-A14B expert pair. It adds no weights, so it runs on the engine's Wan transformer as a variant.
The full Bernini (a Qwen2.5-VL planner in front of the same renderer) is a different release and is not covered here. Build
status is in [video status](../Checklists/MODEL_STATUS_VIDEO.md).

## Pins

| What | Pin |
|---|---|
| Comfy weights | `Comfy-Org/Bernini-R` @ `f7fd9812e54095d0c511d5e7429e6d8f6acc381a` (repackaged single files), Apache-2.0 per its card |
| Original weights | `ByteDance/Bernini-R-1.3B-Diffusers`, `ByteDance/Bernini-R-Diffusers` (A14B pair), Apache-2.0 |
| `wan2.1_bernini_1.3B_fp16.safetensors` | 2,838,276,200 B, sha256 `80fa7848325b948eb29c61b46af5c22a748b0b1f1d66039f6f56c5c77e9ed803` |
| `wan2.2_bernini_r_high_noise_fp8_scaled.safetensors` | 15,574,833,216 B, sha256 `9ff3d7369da98f8eaf71045f7d0e99d5e344eea5e7dc934a930608786fe73f52` |
| `wan2.2_bernini_r_low_noise_fp8_scaled.safetensors` | 15,574,833,216 B, sha256 `ce35c070f345c91abe43d6bf29b0eccb8687e4026fadc0e0a70a73c9afb7bbb3` |
| Reference code | `github.com/bytedance/Bernini` @ `e6c2cf11843470b08491745947abcba9c3c6b079`, Apache-2.0 |
| Second reference | `github.com/comfyanonymous/ComfyUI` @ `9d1abc0aca81b7fc0fe8a7e8817560910e83ffac` (`nodes_bernini.py`, `WanModel`) |

The pair also ships as fp16, `int8_convrot` and `mxfp8`.

## What differs from plain Wan

**Weights: nothing.** Header comparison of the fp16 files against `Comfy-Org/Wan_2.1_ComfyUI_repackaged` (T2V-1.3B, 825
tensors) and `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` (T2V high and low, 1,095 tensors each): the same names and shapes. The
1.3B file drops the `model.diffusion_model.` prefix, and `patch_embedding.*` is F32 instead of F16. The only marker is the
metadata value `model_type`: `bernini_1.3b`, `bernini_high` or `bernini_low`. The text encoder is umT5-XXL and the VAE is the
Wan 2.1 16-channel VAE.

**In-context tokens.** Each source video, inserted video or reference image is encoded by the VAE, normalized, patch-embedded
by the same convolution as the noisy target, and joined to the sequence. Every token takes the same timestep. Self-attention
runs over all of them, and only the target's tokens leave the model. Upstream puts the target last and ComfyUI puts it first;
the order does not change the result, because positions travel with the rotary table.

**Source id rotation.** The target has source id 0; the conditions count 1, 2, 3, ... in the order video, inserted video,
images. A token's rotary phase is the ordinary `(t, h, w)` phase plus `id * theta^(-2i/128)` for pair `i` of the whole head
dimension. Every stream's `(t, h, w)` grid starts at 0, and a stream may have its own height and width. With more than five
conditions upstream spreads the ids evenly over `[1, 5]`, so ids can be fractional. A pass that holds only the images counts
them from 1 again.

**Text.** A sentence naming the task goes in front of the cleaned prompt with nothing between them, for example
`You are a helpful assistant specialized in text-to-video generation.A large polar bear...`. The negative prompt is Wan's.

**Guidance.** Upstream picks a mode per task. `N` is no condition, `V` the source video, `I` the images, `T` the prompt.

| Task | Mode | Forwards per step | Combination |
|---|---|---|---|
| Text to video, text to image | `t2v_apg` | 2 | APG of `T` over `N`, scale 4 |
| Video edit, motion edit, insertion | `v2v_apg` | 2 | APG of `VIT` over `VI`, scale 4 |
| References to video | `r2v_apg` | 3 | `N` + 4.5 APG(`I` - `N`) + 4 APG(`IT` - `I`) |
| Video edit with references | `rv2v` | 4 | `N` + 1.25 (`V` - `N`) + 4.5 (`VI` - `V`) + 4 (`VIT` - `VI`) |
| Image edit | `v2v` | 2 | plain CFG, scale 4 |

APG works on `x0 = x - sigma * v`, with the norm and the projection taken per latent frame over channel, height and width:
the difference is clamped to norm 50, its part parallel to the conditional prediction is weighted 0.5, and momentum is 0. For
the pair every scale is multiplied by 0.8 once the low-noise expert takes over. ComfyUI's node only joins the tokens; its
graph then runs plain CFG.

**Sampler.** diffusers' UniPC (order 2, `bh2`), 40 steps, flow shift 5. The grid is `linspace(0.999, 0, steps + 1)` before the
shift, not `linspace(1, 0.001, ...)`, and the timestep the model sees is truncated to an integer (999, 994, 989, ...). The
pair switches experts at timestep 875; the 1.3B model is a single expert.

**Media.** Defaults are 848x480, 81 frames at 16 fps. Sources are sampled to the output frame rate and resized with PIL
bicubic so that the long edge is at most 848 and both sides are multiples of 16. With a source video (or the one image of an
image edit) the output takes that source's size.

## Memory

The denoise reserve is `WanVideoPipeline.WanActivationReserveBytes` over the target's tokens and those of the largest condition. An 848x480 81-frame target is 33,390 tokens and a source
video of the same size doubles that. At width 5120 with F32 branches the reserve is 7.0 GB for text to video and 12.5 GB for
a video edit, beside a 14.4 GB fp8 expert. These are the planner's estimates. On a 24 GB RTX 4090 the active expert stayed
fully on the card for 848x480 text to video and for 640x352 edits ([readings](../Checklists/MODEL_STATUS_VIDEO.md#bernini-r)); an 848x480 edit has not run.
Where an expert does not fit, its blocks stream. One expert is on the card at a time, and the first is freed when the second takes over.

The Wan 2.1 VAE decodes one latent frame at a time, so its memory depends on the size of the picture and not on the length of the clip:
11.0 GB in F32 and 5.2 GB in BF16 at 848x480. Bernini-R uses BF16.

## Engine surface

| Part | Where |
|---|---|
| Context tokens and source ids | `WanVideoTransformer.ForwardInContext`, `WanRope.BuildSourceCosSin` |
| Denoise loop, expert placement, decode | `WanVideoPipeline.GenerateInContext` |
| Guidance chain | `ChainedGuidance`, described per task by `WanInContextGuidance` |
| Sampler grid | `FlowUniPCMultistepScheduler.SetDiffusersTimesteps` |
| Task, prompt sentence, sizes, frame sampling, refusals | `BerniniRequestRules` |
| Detection and family | `WanVideoVariants.Bernini` routes to `BerniniRecipe` |

A guidance scale of 1 or less runs the fully conditioned forward alone, for a guidance-distilled LoRA. No such LoRA has been run.

## Swarm selection check

On 2026-12-24 an isolated SwarmUI at `786a93a5` with [the backend at `229e8eb`](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend/commit/229e8eb) and HartsyInference 2.0.0-alpha.502 ran on an RTX 3060 12 GB. The input was one second of FFmpeg `testsrc2` at 256×256 and 16 fps, lossless H.264 with an AAC speech track. The reference was a solid blue PNG. The request selected [0.25, 0.75) seconds, preserved audio and asked for blue bars with unchanged geometry and motion. Seed 42, guidance 4 and nine generation frames were common to both runs.

| Checkpoint | Steps | Generation time | Observations |
|---|---:|---:|---|
| Wan 2.1 Bernini-R 1.3B FP16 | 40 | 116.22 s | The blue effect weakened over the selection and the geometry distorted. |
| Wan 2.2 Bernini-R A14B FP8 scaled pair | 3 | 4.94 min | The high and low experts both ran, each with 20 resident and 20 streamed blocks. |

FFmpeg decoded both results to 16 RGB24 frames. Exactly frames 4 through 11 differed from the input in each result. Extracting the AAC streams without transcoding gave identical 8,613-byte ADTS files. A separate interrupted 1.3B request returned no output in 121 ms and all four Swarm queue counters reached zero. The timing is a single observation from a local client.

These checks cover routing, range assembly and audio preservation. Full-step A14B quality, numerical agreement with the released pair and fidelity on natural footage remain open.

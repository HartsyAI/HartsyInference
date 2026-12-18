# HartsyInference

C#/.NET inference libraries for text, images, video, speech, music, vision, 3D, and world models.
Load safetensors, GGUF, and supported PyTorch checkpoints with CUDA, Vulkan, or CPU backends.
Inference does not require a Python runtime; reference-generation tooling may use Python.

**Alpha: pin an exact package version.** Model, checkpoint-format, feature, and backend coverage differ, and
implementation does not imply real-weight verification —
[model status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md)
records verified paths and known gaps.

## Get started

For a UI, use the [SwarmUI backend extension](https://github.com/HartsyAI/SwarmUI-HartsyInference-Backend).
For a .NET application, install the meta-package (or select individual packages):

```bash
dotnet add package HartsyInference --prerelease
```

InferenceEngine owns loading, caches, placement, and generation:

```csharp
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

using InferenceEngine engine = new("cuda");
ImageResult image = await engine.Images.GenerateAsync(
    new ModelSpec { Requested = "sdxl", Modality = Modality.Image, LocalPath = "sdxl.safetensors" },
    new ImageRequest { Prompt = "a castle on a mountain at sunset", Steps = 25 });
// image.Rgb contains image.Width * image.Height * 3 RGB24 bytes.
```

Services include Images, Text, Video, Speech, Transcribe, Music, Vision, Mesh, World, Restore,
VoiceConversion, Fx, Embeddings, Decisions, Signals and LiveMusic. Inspect the service interfaces for their request/result contracts.

Music covers songs, instrumentals and sound effects: ACE-Step, ACE Music V1 Flash, YuE, YuE2, HeartMuLa, MiniMax Music 3, MusicGen, AudioGen,
Stable Audio Open Small and Stable Audio Open 1.0. The full list, with status per model, is in
[supported models](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SUPPORTED_MODELS.md); audio evidence is in
[audio status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md).

`hartsy music "<lyrics or [Instrumental]>" -m acemusicflash -g "<description>"` writes a whole song with ACE Music V1 Flash, up to
ten minutes at 48 kHz stereo, on a 12 GB card. A one-minute song took 62 to 76 s on an RTX 3060, and up to 129 s the first time, when the
file comes from the disk. `--whole-song` renders it in one piece instead of in windows; that is faster and takes more memory as the song
grows. `--cot full` makes the model write an ABC score first: it is off by default, cost 4 to 34 s more for a 60 s song and is not a
quality switch. Music by [ACE Music](https://acemusic.ai); the licence asks every product that uses the
model to show this credit, and a service whose main purpose is making music from its users' prompts needs a separate written licence
([terms](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md#ace-music-v1-flash)).

Live music streams 48 kHz stereo from Magenta RealTime 3 (`magenta-rt3`):
text-to-music with live style changes; audio input and audio style prompts are not part of this version. `hartsy live-music "disco funk" --seconds 60 --then 30:"a jazz piano trio" -o out` renders a
WAV with the style changed at 30 s, and `GET /v1/native/live-music/ws` streams it over a WebSocket that takes style and sampling changes
while it plays. On an RTX 3060 (F32 checkpoint, 9.5 GB) a 60 s stream took 84.4 ms per 40 ms frame, real-time factor 2.11, so the 3060
does not reach real time. Magenta RealTime by Google, CC-BY-4.0
([status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md#magenta-realtime-3)).

Signals encode brain recordings. `hartsy signal eeg.npy --sample-rate 160 --positions positions.npy` runs Meta's Universal Brain base encoder
on an EEG array (channels x samples, volts): the release's filtering, resampling and scaling, then one 768-wide token per channel and half second.
It is a research encoder, not a medical device, and EEG only (MEG, iEEG, fMRI and fNIRS are refused). The weights are about 520 MB and CC-BY-NC-4.0:
non-commercial, so hosting them on a service is not covered. It has been checked against the upstream code on the CPU (float32) and on CUDA (3060: 7e-4 relative RMS to the CPU's tokens with TF32, 1.3 GB of device memory, 55-103 ms per 8 s window). See
[the architecture note](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Research/UNIVERSAL_BRAIN_ARCHITECTURE.md).

Transcribe handles audio longer than one model window. Whisper, distil-Whisper, whisper-streaming, Moonshine and Kyutai
split the clip at silences into windows, decode each one, and join the text. Timestamps are offset onto the clip
timeline. `TranscriptResult` reports `Duration` and `WindowCount`. For these windowed models, clips longer than
`vram.transcribeMaxSeconds` (default 7200) are refused with a named error. SheetSage2 windows internally and has no
such cap.

Cohere Transcribe 2 cuts audio past 35 s at the quietest point of the last 5 s, as its reference does, and joins the chunk texts; `--timestamps` gives one start and end per word, and `--align-text` times a script you already have (one 35 s chunk; the text is assumed to be in the audio). See the [audio status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_AUDIO.md).

Images cover text-to-image, editing and inpainting across the families in
[image status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_IMAGE.md). `hartsy image "a fox in snow" -m flux2-klein-9b`
runs FLUX.2 Klein 9B on a 12 GB card, and `-m flux2-klein-base-9b` the undistilled build; both are under the FLUX Non-Commercial
License and must not be hosted commercially. `-m flux3` runs FLUX.3 Klein (FLUX Kommunity License: non-commercial, with limited
commercial use of the outputs) and edits with up to ten `--reference-image` files; `--prompt-upsampler default` first turns a short
prompt into the full caption the model expects (`hartsy pull flux3-klein-upsampler`, 18.8 GB).
`-m ideogram4.6-dev` runs Ideogram 4.6 for text-to-image, and for editing with `--reference-image photo.png`. Its weights are gated and
non-commercial, and serving the model to others needs an agreement with Ideogram.

Vision covers detection, segmentation, depth, embeddings and foreground mattes. `hartsy vision photo.jpg -m birefnet` writes the
subject with a soft alpha channel. There are 20 BiRefNet checkpoints, among them `birefnet-matting`, `birefnet-portrait`,
`birefnet-hr` (2048 px), the small `birefnet-lite` and the newer `birefnet-v2-dis5k` (DINOv3 License); `rmbg` and `rmbg3` are the
Bria models. On an RTX 3060 a `birefnet` cutout takes about 0.6 s with the default settings (TF32), close to PyTorch; Vulkan takes
12 to 22 s, depending on the CPU.
See [vision status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_VISION.md).

Text covers chat models and vision-language models from GGUF and safetensors checkpoints. `hartsy text "Why is the sky blue?" -m qwen4exp`
fetches Qwen4-35B-A3B (Apache-2.0: the official ggml-org Q4_K_M GGUF plus its mmproj) and runs it on CUDA. The catalog files loaded and ran
on an RTX 3060 and were compared with llama.cpp on one prompt; image questions, the two-card layer split, expert offload to host memory, tool
calls and the SwarmUI chat ran on the owner's `Qwen4-35B-A3B-Uncensored-AD-Q4_K_M` fine-tune of the same model (also Apache-2.0), not on the
catalog files. `hartsy text --image logo.png -m unlimited-svg` turns a picture into an SVG file (Baidu's Unlimited-SVG, MIT): shapes and
large text come out close to exact, but circles in a logo can bend, "&" can become "S" and a shape can take the colour of its neighbour,
so do not rely on a logo, small text or a colour being exact. On an RTX 3060 (12 GB, CUDA) a picture took about 30 s and peaked at
8.34 GiB of VRAM. Not run: speed against upstream (its 2048 px attention does not fit that card), upstream's repeated-20-gram guard and Vulkan end to end (see
[the note](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Research/UNLIMITED_SVG_ARCHITECTURE.md)). Over HTTP send one
`image_url` part to `POST /v1/chat/completions` with `"model": "unlimited-svg"`; the SVG is text and is never run. Read
[LLM status](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_LLM.md) before relying on it.

Typed decisions (Clef-Flash and NVIDIA Nemotron 3.5 Decision 8B NVFP4) answer choice, score and yes/no questions with label probabilities through
`POST /v1/systemone`; there is no CLI command for them. Nemotron's real-weight runs (CPU, and an RTX 3060) matched a transcription of its upstream code; its token ids equal upstream's own class, and its probabilities sit within 4e-4 of upstream's own run on the BF16 release (a measured difference, not parity). On the CPU it needs a machine with about 30 GB of free RAM.

## CLI and HTTP

```bash
dotnet run -c Release -f net10.0 --project src/HartsyInference.Cli -- \
  image "a castle on a mountain at sunset" --model-path sdxl.safetensors -b cuda
dotnet run -c Release -f net10.0 --project src/HartsyInference.API
```

The CLI provides catalog/download tools and modality commands; use --help for current options.
The HTTP application wraps Engine with native routes and OpenAI-compatible routes. See
[endpoint implementations](https://github.com/HartsyAI/HartsyInference/tree/main/src/HartsyInference.API/Endpoints),
[server options](https://github.com/HartsyAI/HartsyInference/blob/main/src/HartsyInference.API/HartsyInferenceServerOptions.cs),
and [deployment](https://github.com/HartsyAI/HartsyInference/blob/main/deploy/README.md).
The HTTP text path does not currently expose the LLM package's continuous-batching scheduler.

Image, video and music families take their defaults from a recipe: a request field left unset takes the recipe's
value where the recipe declares one, and a recipe value of null leaves that choice to the pipeline or loader. Image and video results carry provenance (`ParameterProvenance`) for the settings planning resolves: each
names its source, such as the recipe, the caller, or a normalization of the caller's value. GET /v1/native/recipes lists the image and video
recipes, and POST /v1/native/recipes/describe answers for one model without loading weights; text, speech and
transcription defaults still live in their loaders. Each image or video descriptor also carries a `prompt` block saying what
shapes the model's prompt text (format, negative handling, boxes), and `hartsy merge --model` writes the same facts into the
checkpoint as `modelspec.prompt_*` header keys. See the
recipe registries in [`src/HartsyInference.Engine/Recipes`](https://github.com/HartsyAI/HartsyInference/tree/main/src/HartsyInference.Engine/Recipes).

Video supports preflight at POST /v1/native/video/plan and SSE generation at POST /v1/native/video/stream.
Music supports SSE generation at POST /v1/native/music/stream (stage progress, then the finished WAV); the CLI shows the same progress and takes `--wav-format pcm16|pcm24|float32`.
Plans govern compatibility, artifacts, defaults, and release gates before loading weights. H3 expansion
features remain subject to their individual
[release gates](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_VIDEO.md#minimax-h3).
`hartsy video --preset h3-splat-orbit --init-image subject.png -m minimax-h3` runs ring 1 of H3-Image-to-Splat: a matted
360-degree orbit of the subject (frames, `rgba/` mattes, nominal `cameras.json`), not a splat.

## Bernini-R: video and picture editing

Bernini-R (ByteDance, Apache-2.0) generates and edits clips on Wan weights, conditioned by source videos and reference pictures.
`-m bernini-r-1.3b` is the small build; `-m bernini-r-a14b` is the Wan 2.2 expert pair, which
fills a 24 GB card at the default size and has not been compared with ByteDance's code. What you pass picks the task:

```
hartsy video "add a snowman beside the dog" -m bernini-r-1.3b --ref-video dog.mp4
hartsy video "put the shirt from the picture on the person" -m bernini-r-1.3b --ref-video person.mp4 --ref-image shirt.png
hartsy video "the statue from image0 sits on the bench from image1" -m bernini-r-1.3b --ref-image statue.png --ref-image bench.png
hartsy video "delete the bicycle" -m bernini-r-1.3b --init-image street.png --frames 1
```

An edit takes the size of its source, and its length up to `--frames`. A second `--ref-video` is put into the first. The API takes
the same fields (`referenceVideos`, `referenceImages`, `initImage`) at `POST /v1/native/video/stream`. Reading a source video needs
ffmpeg. Status and evidence: [video models](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS_VIDEO.md#bernini-r).

## HairDeck: hair cards from one image

HairDeck (`hairdeck`) turns one character image into a GLB of hair cards, with per-card colours and optional spring-bone
chains. It runs through `hartsy 3d` and `POST /v1/native/mesh` on the CUDA and CPU backends. Vulkan is rejected for HairDeck,
because none of it has been checked there. Weights are from
[`hyz317/HairDeck`](https://huggingface.co/hyz317/HairDeck) (Apache-2.0). Output is static (hair cards and chain tubes) or
rigged (the cards skinned to the spring chains, with head-motion clips). VRM packaging is not implemented.

### Setup

1. Pull the catalog assets. This fetches the HairDeck checkpoints (about 1.6 GB) and the Vision models it needs:

   ```bash
   dotnet run -c Release -f net10.0 --project src/HartsyInference.Cli -- pull hairdeck
   ```

   Assets are placed under `<paths.modelsRoot>/3D/HairDeck` and `<paths.modelsRoot>/Vision`. The default root is `Models/`
   in the repository. Change it with `hartsy settings set paths.modelsRoot <dir>`.
2. Two of the Vision models are gated on Hugging Face. Request access on
   [`facebook/sam3`](https://huggingface.co/facebook/sam3) (SAM License) and
   [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
   (DINOv3 License) first. Then set `HF_TOKEN` to a token with read access before `pull`. BiRefNet-matting is MIT and
   needs no approval.

### Input

- A PNG with an alpha channel uses that alpha as the person matte. Any other image (including a PNG without alpha) is
  segmented automatically with SAM 3 and BiRefNet-matting.
- One character per image. A request fails with a named error when the hair or face cannot be found.

### CLI

```bash
dotnet run -c Release -f net10.0 --project src/HartsyInference.Cli -- \
  3d character.png -m hairdeck -b cuda --seed 0 -o out/
```

Writes `out/hairdeck-0001.glb`. Options that apply to HairDeck:

| Option | Default | Effect |
|---|---|---|
| `--steps` | 50 | Euler steps of the image model |
| `--seed` | -1 (random) | RNG seed; use a fixed value to repeat a result |
| `--no-colors` | off | Skip the colour model; the cards then have no per-card colour |
| `--no-chains` | off | Skip the spring-bone chains; the GLB has only `hair_cards` |
| `-b` | `auto` | `cuda` or `cpu`. `vulkan` is rejected; `auto` may pick Vulkan on some GPUs, so pass `-b cuda` or `-b cpu` |
| `--rigged` | off | Skin the cards to the spring chains and add four clips: `turn`, `nod`, `jump`, `sway`. Needs chains |

Samples are fixed at one per request (`-n 1`). Rigged output is written to the same `hairdeck-0001.glb` name.

### HTTP

`POST /v1/native/mesh` takes the image as a base64 PNG in `imagePng` (a `data:image/png;base64,` prefix is accepted).
Set either `imagePng` or `request.image`, not both.

```bash
curl -X POST http://localhost:5000/v1/native/mesh -H "Content-Type: application/json" -d '{
  "model": "hairdeck",
  "imagePng": "<base64 PNG>",
  "request": { "prompt": "", "seed": 0, "steps": 50, "colors": true, "chains": true, "rigged": false }
}'
```

The response carries `data` (the GLB, base64), `format` (`glb`) and `savedPath`. Add `"save": false` to return the GLB
without writing it to disk. `POST /v1/native/mesh/stream` returns only the final result for HairDeck; step progress is not streamed yet. Use your server's address; the example assumes the default local port, 5000.

### Output

- `hair_cards`: the hair as ribbons, with per-card colours (`COLOR_0`) when colours are on, ready for a viewer or DCC tool.
- `spring_chains` (when chains are on): the chain tubes. Static output shows where the chains run. Rigged output skins
  the hair cards and the chain tubes to the chains, and the file has one skin and four animations (`turn`, `nod`, `jump`, `sway`) at 60 fps.

### Limits

- Verified on one demo image (`ex01`, seed 0) on CUDA (RTX 3060): the CLI and the API each wrote a 1,099,912-byte static
  GLB, and each wrote a 2,439,976-byte rigged GLB. All four clips move the hair (peak vertex displacement 0.19–0.30 m).
  Other demo images are not run.
- Per-step time and peak VRAM are not measured yet.
- Cancellation stops between sampling steps. It does not stop SAM 3, BiRefNet or DINOv3 in the middle of preprocessing.
- One generation runs at a time per loaded model. A request queued behind an unload gets HTTP 503 and can be retried.
- The cuDNN fast path is not used; convolutions use the cuBLAS fallback.

## Configuration

Settings live in one file, `~/.config/hartsyinference/settings.json`, and are read and written through
`hartsy settings list | get | set`. The engine reads no environment variables; see
[settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md) for the knobs and their scopes.

## Requirements and backends

Libraries target .NET 8 and .NET 10; building/testing uses the .NET 10 SDK.
CUDA requires an NVIDIA GPU supported by the shipped PTX (baseline sm_80, plus per-architecture variants
where a kernel ships one), a compatible driver, and
required CUDA userspace libraries. Turing cards (sm_75, such as the RTX 2060 SUPER) cannot run the shipped
baseline: several kernels use `cp.async` or sm_80 bf16 instructions. The CUDA backend still constructs there with
only the kernels built for that architecture, and `auto` selects Vulkan; use an Ampere-or-newer GPU for CUDA runs.

The CUDA Toolkit is not required. When cuBLAS is missing, the first CUDA backend (or `auto` on a supported card) downloads
NVIDIA's cuBLAS redist for the driver's CUDA version once, about 0.4 GB on Windows and 0.9 GB on Linux, into
`~/.cache/hartsyinference/cublas/`. cuDNN is fetched the same way, about 1 GB, the first time a convolution or attention
path asks for it. Settings: `paths.cublasAutofetch` and `paths.cudnnAutofetch` turn the downloads off;
`paths.cublasDir`/`paths.cudnnDir` point at an existing install; `paths.cublasUrl`/`paths.cudnnUrl` take a mirror URL or a
local archive. Video input and output launch ffmpeg and ffprobe from `PATH`, or from the folder `paths.ffmpegDir` names.
Vulkan requires a compatible runtime and the features queried by the backend; AMD/Intel hardware
validation remains open. CPU has no GPU dependency.

C# model code routes math through IBackend. CUDA uses disk-loaded PTX, Vulkan uses SPIR-V, and CPU uses
SIMD with scalar fallbacks. CUDA kernels include compiled CUDA sources and legacy handwritten PTX.
Vendor-library P/Invoke is used in GPU backends; this is not a ban on native driver/math libraries.

## Community benchmarks

[![Reviewed community benchmark results](https://raw.githubusercontent.com/HartsyAI/HartsyInference/main/benchmarks/generated/overview.svg)](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md)

Run the same frozen workloads on your GPU and submit the complete evidence by PR.
The [benchmark guide](https://github.com/HartsyAI/HartsyInference/blob/main/benchmarks/README.md) covers setup,
methodology and review; the [explorer](https://hartsyai.github.io/HartsyInference/) compares accepted runs on
matching workloads. No historical scores are presented as verified community results. The image above is the
checked-in dataset snapshot; it is replaced by the live explorer once Pages is activated for this repository.

## Documentation

- [Documentation map](https://github.com/HartsyAI/HartsyInference/blob/main/docs/README.md),
  [contributing](https://github.com/HartsyAI/HartsyInference/blob/main/CONTRIBUTING.md),
  [agent instructions](https://github.com/HartsyAI/HartsyInference/blob/main/AGENTS.md).
- [Supported models](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SUPPORTED_MODELS.md),
  [model support](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/MODEL_STATUS.md) and
  [numerical evidence](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/PARITY_VERIFICATION.md).
- [Open work](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/ROADMAP.md),
  [troubleshooting](https://github.com/HartsyAI/HartsyInference/blob/main/docs/Checklists/TROUBLESHOOTING.md).
- [Historical performance scoreboards](https://github.com/HartsyAI/HartsyInference/tree/main/benchmarks/scoreboards)
  — hardware, settings, dates, and external baselines.
- [Multi-GPU configuration](https://github.com/HartsyAI/HartsyInference/blob/main/docs/MULTI_GPU.md),
  [settings](https://github.com/HartsyAI/HartsyInference/blob/main/docs/SETTINGS.md) and
  [embedding the engine in a host application](https://github.com/HartsyAI/HartsyInference/blob/main/docs/HOST_INTEGRATION.md).

Code and packages are [MIT licensed](https://github.com/HartsyAI/HartsyInference/blob/main/LICENSE).
Model weights retain their publishers' licenses; consult the checkpoint's license, including the
[MiniMax-H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE),
before use or redistribution. The Depth Pro 2 weights (`depthpro2-s/-b/-l/-h`) are research-only under the
[Apple Machine Learning Research Model License](https://huggingface.co/apple/DepthPro2-S/blob/main/LICENSE): non-commercial,
personal and revocable, so fetch them yourself with `hartsy pull` and do not host or redistribute them.
The ACE Music V1 Flash weights (`acemusicflash`) need the credit "[ACE Music](https://acemusic.ai)" in every product that uses them, a
notice to the licensor above USD 500,000 of yearly revenue, and a separate licence for a service whose main purpose is making music from
its users' prompts ([licence](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE)).
The Magenta RealTime 3 weights (`magenta-rt3`) are CC-BY-4.0: credit "Magenta RealTime by Google" wherever they are used or shared
([model card](https://huggingface.co/google/magenta-realtime-3)).

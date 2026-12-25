# Supported models

This is the model list for the engine on `main`, built from the code's registries and catalogs (`src/HartsyInference.Engine/Recipes/*RecipeRegistry.cs`, `src/HartsyInference.Engine/Registry/ModelCatalog.cs` and the modality catalogs). It replaces older lists that drifted from the code.

Status words come from the catalog:

- **verified**: the catalog marks the model verified for its path.
- **validation pending**: the model is wired, but its real-weight evidence is not complete.
- **structural**: the loader and graph exist, but the path has not been run end to end on real weights.
- **code only**: a recipe or model class exists with no catalog id, so it is reached only through code.
- **not wired**: code or a catalog entry exists, but no dispatch path calls it yet.

Per-model evidence and known gaps stay in the status documents linked below. A backend column is not shown: the catalog does not record backends per model, and the backend rules are in the README.

## Images

| Family | Model ids | Status |
|---|---|---|
| SDXL, SD 1.5, SD 3 | `sdxl`, `sd15`, `sd3` | verified |
| SDXL refiner | (no id) | code only |
| FLUX.1 | `flux1` (`flux1-fill`) | verified (fill: validation pending) |
| FLUX.2 Klein | `flux2`, `flux2-klein-4b`, `flux2-klein-9b`, `flux2-klein-base-9b` | validation pending (`flux2` verified) |
| FLUX.3 Klein | `flux3`, `flux3-klein-base`, `flux3-klein-upsampler` (prompt upsampler) | validation pending |
| Z-Image | `zimage` | verified |
| Chroma | `chroma`, `chroma-radiance` | verified |
| AuraFlow | `auraflow` | verified |
| F-Lite | `f-lite` | verified |
| Lumina 2 | `lumina2` | verified |
| Qwen-Image | `qwen-image`, `qwen-image-2.1` | verified |
| Qwen-Image Layered, Qwen-Image 2.1 Turbo | `qwen-image-layered`, `qwen-image-2.1-turbo` | validation pending |
| HunyuanImage | `hunyuan-image` | verified |
| OmniGen 2 | `omnigen2` | verified |
| Krea 2 | `krea2` | verified |
| HiDream | `hidream` | verified |
| Ideogram 4 | `ideogram4` | verified (gated, non-commercial weights) |
| Ideogram 4.6 | `ideogram4.6-dev` | validation pending (gated, non-commercial weights) |
| ERNIE-Image | `ernie-image` | verified |
| Kandinsky 5 | `kandinsky5` | verified |
| Anima | `anima` | verified |
| Lance-image | `lance-image` | verified |
| Zeta-Chroma | `zeta-chroma` | verified |
| Boogu | `boogu` | verified |
| Lens | `lens` | verified |
| Fibo 2 | `fibo2-dev`, `fibo2-dev-int8`, `fibo2-edit-turbo-int8` | validation pending |
| Ming-Image | `ming-image` | structural |
| Iris-Z | `iris-z-small` (validation pending), `iris-z-big` (structural) | mixed |
| Open Vision Banana | `open-vision-banana-4b`, `open-vision-banana-9b` | validation pending |
| MiniMax-H3-Image | `minimax-h3-image`, `minimax-h3-image-bf16`, `minimax-h3-image-w4a8` | validation pending |
| MageFlow | `mage-flow` | validation pending |
| Ovis-Image | `ovis-image` | validation pending |
| LongCat-Image | `longcat-image`, `longcat-image-edit`, `longcat-image-edit-turbo` | validation pending |
| MOSS-Image | `moss-image`, `moss-image-sft`, `moss-image-int8`, `moss-image-sft-int8` | validation pending |

## Video

| Family | Model ids | Status |
|---|---|---|
| Wan 2.1 / 2.2 | `wan`, `wan-22-t2v-a14b`, `wan-22-i2v-a14b` | validation pending |
| Wan VACE, Animate, Animate 2, S2V | `wan-vace`, `wan-animate`, `wan-animate-2`, `wan-s2v` | code only |
| Bernini-R | `bernini-r-1.3b`, `bernini-r-a14b` | validation pending |
| LTX-Video | `ltx-video` | validation pending |
| LTX-2 | `ltx-2`, `ltx-2.5`, `ltx-2.5-distilled` | validation pending |
| Lance-video, Kandinsky 5 Video, HunyuanVideo, MovieRoll | `lance-video`, `kandinsky5-video`, `hunyuan-video`, `movieroll` | validation pending |
| FastFrames | `fastframes-s`, `fastframes-l` | validation pending |
| PixVid | `pixvid-t2v-1p3b-480p`, `pixvid-t2v-14b-480p`, `pixvid-t2v-14b-960p` | validation pending |
| MiniMax-H3 (video) | `minimax-h3` | validation pending |
| Duo 1.0 | `duo-v1` (code only), `duo-v1-distill`, `duo-v1-causal`, `duo-v1-2-causal` | mixed |
| LongCat-Video | `longcat-video`, `longcat-video-distilled` | validation pending |
| LongCat-Avatar | `longcat-avatar`, `longcat-avatar-int8`, `longcat-avatar-1.6`, `longcat-avatar-1.6-bf16` | validation pending |
| Cosmos-Predict1 V2W | `cosmos-predict1-5b-v2w`, `cosmos-predict1-13b-v2w` | validation pending (no dispatch path yet) |
| H3-Image-to-Splat | (feature code only) | not wired |

## Music and audio

| Family | Model ids | Status |
|---|---|---|
| MusicGen, AudioGen | `musicgen`, `audiogen` | verified |
| ACE-Step 1.5 | `acestep` and nine variants | verified |
| ACE Music V1 Flash | `acemusicflash` | verified (licence credit required) |
| YuE, YuE2 | `yue`, `yue2`, `yue2-vae-legacy` | verified |
| HeartMuLa | `heartmula` | verified |
| MiniMax Music 3 | `minimaxmusic3` | verified |
| Stable Audio Open 1.0 | `stable-audio-open-1.0` | verified |
| Stable Audio Open Small | `stableaudio` | validation pending |
| ControlFoley | `controlfoley` | structural |
| Magenta RealTime 3 (live) | `magenta-rt3` | validation pending (CC-BY-4.0) |

## Speech

| Kind | Model ids | Status |
|---|---|---|
| Text to speech (most families) | `vibevoice`, `vibevoice:realtime`, `kokoro`, `bark`, `dia`, `orpheus`, `csm`, `neutts`, `piper`, `melotts`, `cosyvoice`, `f5`, `qwen3tts`, `chatterbox`, `kyutaitts`, `sparktts`, `pockettts`, `styletts2`, `zonos`, `gptsovits`, `zipvoice`, `fishspeech` | verified |
| Text to speech (other) | `fishaudio`, `fishaudio-drama3`, `haru`, `haru-122b` | validation pending |
| Text to speech (structural) | `breeze`, `auk`, `indextts`, `indextts2` | structural |
| Text to speech (registered, no catalog row) | `hurston-1` | status not recorded in the catalog |
| Speech to text | `whisper`, `distilwhisper`, `moonshine`, `moonshinestreaming`, `kyutaistt`, `whisperstreaming`, `sheetsage2`, `coheretranscribe` | verified |
| Speech to text | `coheretranscribenano` | validation pending |
| Voice conversion | `rvc`, `openvoice` | verified |
| Audio effects and separation | `demucs`, `kim-vocal-2` | verified |
| 12-source separation | [`deformer:deformer_s`, `deformer:deformer_m`](Research/DEFORMER.md) | verified FP32, local files only, CC BY-NC 4.0 |
| Audio effects and separation | `voice-isolator`, `voice-isolator-realtime`, `resemble-enhance` | validation pending |

## Vision and utilities

| Kind | Model ids | Status |
|---|---|---|
| Embeddings and recognition | `clip`, `siglip`, `dinov2` | verified |
| Embeddings and recognition | `dinov3-vitl16`, `arcface` | validation pending |
| Detection and segmentation | `rtdetr`, `grounding-dino`, `clipseg`, `sam` | verified |
| Detection and segmentation | `sam3` | structural |
| Detection and segmentation | `yolo8`, `yolo11`, `yolov8-face` | validation pending (no dispatch path traced) |
| Depth, edges, matting, upscale | `depth-anything`, `hed`, `lineart`, `normalbae`, `upernet-seg`, `rmbg` | verified |
| Depth, edges, matting, upscale | `rmbg3`, `rmbg3-int8`, `real-esrgan-x4plus`, `real-esrgan-x2plus`, `real-esrgan-anime6b` | validation pending |
| Matting and depth | BiRefNet (20 checkpoints), `da3-s`, `da3-b`, `da3-mono-l`, `da3-metric-l`, `depthpro2-s`, `depthpro2-b`, `depthpro2-l`, `depthpro2-h` | see the catalog for each |
| Image restoration | SeedVR2 (15 variants) | validation pending |
| People removal | `onereward-fill`, `onereward-fill-fp8` | validation pending |

## 3D

| Kind | Model ids | Status |
|---|---|---|
| HairDeck | `hairdeck` | validation pending |
| TRELLIS.2, Pixal3D, SAM 3D Objects | `trellis2`, `pixal3d`, `sam3d-objects` | structural |
| Idol family | `idol`, `idol-turbo`, `budget3d-idol`, `budget3d-idol-turbo` | structural |
| TripoSR, TRELLIS, CoLa3D, UniRig | `triposr`, `trellis`, `cola3d`, `unirig` | structural |
| Hunyuan3D-2 family | `hunyuan3d`, `hunyuan3d-fast`, `hunyuan3d-turbo`, `hunyuan3d-mv`, `hunyuan3d-mini`, `hunyuan3d-paint`, `hunyuan3d-paint21`, `hunyuan3d-omni`, `hunyuan3d-part`, `hunyuan3d-xpart` | structural |
| Grog3D | (no catalog id) | not wired |

## World models

| Model ids | Status |
|---|---|
| `oasis`, `diamond`, `matrix-game-2`, `matrix-game-3`, `hunyuan-gamecraft` | validation pending |
| `sana-wm`, `sana-wm-streaming` (CUDA, BF16 only) | validation pending |

## Language models

| Kind | Model ids | Status |
|---|---|---|
| Dense and MoE text | `qwen2`, `qwen3`, `qwen35`, `qwen35moe`, `qwen3-moe`, `qwen4exp`, `llama3`, `mistral`, `gemma`, `gemma4`, `lfm3`, `spark-x2.6`, `flint`, `nanbeige43`, `nanbeige43-3b`, `nanbeige43-3b-q4km`, `nanbeige43-3b-safetensors`, `dory`, `kolibri1`, `sensenova-loop-9b`, `phi`, `stablelm2`, `granite3`, `granite-moe`, `olmoe`, `gpt2`, `starcoder2`, `mamba`, `rwkv`, `t5`, `gguf` | mixed: verified, validation pending and structural per catalog entry (see the LLM status document); per-architecture dispatch not traced |
| Structural (large or specialised) | `mixtral`, `deepseek-v2-lite`, `deepseek-v3`, `gpt-oss`, `glm4`, `command-r`, `gemma4-moe`, `hy4-flash`, `hy4-flash-fp8`, `hy4-flash-base` | structural |
| Vision-language | `qwen25-vl`, `llama32-vision`, `gemma3-vision`, `smolvlm2`, `llava15`, `llava16`, `unlimited-svg` | mixed (see the LLM status document) |
| Large catalog models | `deepseek-v4.1-flash`, `ernie-5.5-flash-base`, `kimi-k3.1-pro`, `ergo`, `sage-s2.1-flash`, `moss-vl-realtime` (validation pending), `maxwell-v1-flash` (validation pending) | structural (some validation pending) |
| Clef and decisions | `clef-flash`, `nemotron-decision-8b` | structural |
| Clef (base) | `clef` | validation pending |
| Embeddings | `qwen3-embedding` | verified |
| Code-only | Dexter-1 (`Features/DexterModel.cs`, no catalog id), Muse Spark, MiniMax-M3 | code only |

## Not in the code

These appear in older docs but have no registration or dispatch path on `main`: AnimeGen-T2V, DiffRhythm, AudioLDM 2. ACE-Step v1 3.5B has a denoiser class but no registered id.

## Status documents

- [Image](Checklists/MODEL_STATUS_IMAGE.md), [video](Checklists/MODEL_STATUS_VIDEO.md), [audio](Checklists/MODEL_STATUS_AUDIO.md), [LLM](Checklists/MODEL_STATUS_LLM.md), [vision](Checklists/MODEL_STATUS_VISION.md), [3D](Checklists/MODEL_STATUS_3D.md), [world](Checklists/MODEL_STATUS_WORLD.md).
- [Overall model support](Checklists/MODEL_STATUS.md), [numerical evidence](Checklists/PARITY_VERIFICATION.md), [roadmap](Checklists/ROADMAP.md).

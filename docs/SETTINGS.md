# Settings

Use the same dotted ID in JSON, CLI and HTTP. [Core configuration](../src/HartsyInference.Core/Configuration/)
declares each type, default, scope and domain. Engine settings have no general environment fallback.
Integrations can still read variables such as `HF_TOKEN`, `HF_ENDPOINT` and `ESPEAK_DATA_DIR`.
Keep credentials out of settings.

## Where settings live

The default is `~/.config/hartsyinference/settings.json`. Set `KnobFile.ExplicitPath` before the first read
to change it. A malformed file throws. The optional profile applies before explicit settings.

```json
{
  "profile": "reference",
  "settings": {
    "paths.modelsRoot": "/mnt/model-storage/Models",
    "vram.keepModels": false,
    "lora.partialApplication": "allow"
  }
}
```

`lora.partialApplication` defaults to `allow`, which reports skipped units. `refuse` rejects partial
application. A side disabled with strength zero is intentional.

## Changing a setting

```bash
hartsy settings path
hartsy settings list --all
hartsy settings get paths.modelsRoot
hartsy settings set paths.modelsRoot /mnt/models
```

`set` persists. For one invocation use `--set id=value`, `--profile <name>` or select another file
with `--settings-file <path>` (also the write target).

Use `GET /settings` for server and engine settings. `GET /settings/engine/{id}` shows one.
`PUT /settings/engine/{id}` persists a string value such as `{"value":"256"}`. Invalid IDs, types
and ranges fail. Retired IDs warn during their compatibility window. See `hartsy settings list` for
expiry. Saves record the replacement or omit a removed ID.

## Which value wins

[KnobStore](../src/HartsyInference.Core/Configuration/KnobStore.cs) checks the request profile where
allowed, then the run profile, explicit value and declared default. Host writes replace the file value in
memory. Reload clears host overrides and rereads the file, preserving the run profile. SwarmUI sets its
model root as a host override. Inspect the effective source with `settings get` or the API.

## Folders under the models root

`paths.folder.*` maps only the first catalog segment. With an override, try it before the catalog spelling.
Otherwise try the catalog spelling before the [default](../src/HartsyInference.Core/Configuration/ModelFolders.cs).
Downloads use the override or default. Exact names win across candidates. A unique case-only match is reused.
Ambiguous matches warn and keep the engine spelling. Preserve exact subfolder names for hand-placed audio weights.

## Install 3D weights from Hartsy only

Set `paths.hartsy3dPacks` to a comma-separated list of model folders and public Hartsy pack GUIDs.
Replace the placeholders below with the IDs of published packs.

```sh
hartsy settings set paths.hartsy3dPacks "hunyuan3d-mini=<mini-guid>,hunyuan3d-paint=<paint-guid>,unirig=<rig-guid>"
hartsy pull hunyuan3d-mini
hartsy pull hunyuan3d-paint
hartsy pull unirig
```

Each pack must use the engine's exact relative filenames below its model folder. For example,
`hunyuan3d-mini` needs `model.fp16.safetensors` and `config.yaml`. Paint 2.0 needs
`unet/diffusion_pytorch_model.safetensors` and `vae/diffusion_pytorch_model.safetensors`.
For `hunyuan3d-paint21`, use the [verified repacks](../tools/WeightsMirror/README.md) plus
`dino/model.safetensors`. The separate `RealESRGAN_x4plus.pth` sharpening checkpoint is outside
the pack. Use `hartsy pull hunyuan3d-paint21 --set numerics.paintUpscaleViews=false` and pass
the same setting when painting to bake the views directly. In ThreeD, turn off Sharpen Views.

UniRig uses the F32 [ComfyUI-compatible files](https://huggingface.co/apozz/UniRig-safetensors/tree/d0ba4ef9784eee71dd88b47d207f0c2c8f9dd623).
The pack stores `skeleton.safetensors` as `skeleton/articulation-xl_quantization_256/model.safetensors`
and `skin.safetensors` as `skin/articulation-xl/model.safetensors` inside `3D/unirig`.
The engine also accepts the original flat filenames or existing Lightning checkpoints. Shared Vision dependencies
use their own folder keys, such as `rmbg` or `dinov3`.

`hartsy pull trellis2` offers both texture flows, their JSON files and the PBR decoder.
A CLI generation with `--texture` uses the 512 flow at `--grid 512` and the 1024 flow otherwise.
Pixal3D always uses its own 1024 flow for textures. Neither model needs a texture download for
shape-only generation or BiRefNet matting for a PNG with nonopaque alpha.

The setting restricts 3D catalog downloads, including shared files, to Hartsy's public pack and
storage endpoints. Every new file must match the catalog SHA-256. Missing mappings, blocked access,
invalid redirects and hash errors stop installation without trying the mirror or upstream. Existing
files remain in place. Download permissions still apply. Unset the setting to restore normal sources
and manual-only UniRig. Other modalities and explicit repository downloads are outside this setting.

## Scope: when a setting takes effect

`Runtime` permits request overrides. Some values bind when a model loads, including opt-in
`vram.continuousBatching` on eligible text models. Rebuild or restart for `Construction`.
Requests that would change a construction setting fail with HTTP 400. Equal pins are allowed.

## Adding a setting

Declare it in the domain's `EngineKnobs.*.cs` partial. Read `Knob.Value` where used.
Static fields can freeze runtime values.

## Video tools

Set `paths.ffmpegDir` or the service account's PATH. An explicit executable wins. Resolution checks siblings,
configured folder, absolute PATH entries, host hint and verified cache. Probe needs ffprobe, encode needs ffmpeg.
`await FfmpegRuntime.ResolveAsync()` reports paths, sources and versions locally without downloading.

Windows x64 hosts can enable `paths.installFfmpeg` in the file or via `KnobStore.Set`. Default off.
Requests cannot grant consent or select binaries or cache. Local-only mode, CLI refusal or
`paths.allowDownloads=false` blocks installation. Other platforms and synchronous calls use local tools.

On demand `FfmpegRuntime.EnsureAsync` verifies archive and file hashes for
[Gyan Essentials 9.1](https://github.com/GyanD/codexffmpeg/releases/tag/9.1).
Keep `paths.modelCacheRoot/tools/ffmpeg/9.1/win-x64` writable only by the host. The verified tools work offline.
The separate download includes LICENSE and enables GPLv3, libx264 and libx265.
See [FFmpeg licensing](https://ffmpeg.org/legal.html). Optional MP4 failure leaves frames and any WAV available.

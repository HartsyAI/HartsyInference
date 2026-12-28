# Settings

Everything the engine can be configured with is a **setting**: a dotted id (`paths.modelsRoot`,
`vram.keepModels`, `numerics.sageAttn`), declared once in `src/HartsyInference.Core/Configuration/EngineKnobs.*.cs`
with its type, default, scope and domain. The id is the only name a setting has — it is what the file, the CLI
and the API all use.

**The engine reads no environment variables.** Exporting `HARTSY_ANYTHING` does nothing. The only environment
variables anything here reads are third-party conventions we honour but do not own (`HF_TOKEN`, `HF_ENDPOINT`,
`ESPEAK_DATA_DIR`, `NO_COLOR`, `COLORFGBG`), and `tests/HartsyInference.Core.Tests/env-read-allowlist.txt` fails
the build if that list grows.

**Secrets are files, never settings or environment variables.** This engine has no secrets of its own today;
the pattern is exercised by consumers instead — e.g. [HartsyPhone](https://github.com/HartsyAI/HartsyPhone)'s
phone gateway, which reads a SIP password and link/admin tokens once at start-up from absolute, mode
0600/0400 paths its own config names, and refuses one group or others can read.

## Where settings live

One file:

```
~/.config/hartsyinference/settings.json
```

`hartsy settings path` prints it. A host that keeps its settings elsewhere sets `KnobFile.ExplicitPath` before
the first setting is read; there is no search path beyond that, so which file applies never depends on the
directory a process was started from.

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

`lora.partialApplication` decides what a LoRA does with a unit it cannot apply, such as a weight the checkpoint lacks
or a shape from another build. `allow` (the default) applies what fits, skips the rest, and reports each omission.
`refuse` rejects the request by name, so a partly applied LoRA is never generated. A side set to strength 0 is off
by choice, so `refuse` does not count its units as omitted.

`profile` is optional and applied first; `settings` is applied on top. A malformed file **throws** rather than
being skipped — a settings file that is silently ignored is how someone benchmarks a configuration they never
actually applied.

## Changing a setting

**CLI** — `set` persists to the file:

```bash
hartsy settings list                                    # every setting (--all adds diagnostics)
hartsy settings get paths.modelsRoot                    # effective value + where it came from
hartsy settings set paths.modelsRoot /mnt/models        # persists
hartsy settings path                                    # which file
```

For one run only, without touching the file: `--set id=value` and `--profile <name>`. `--settings-file <path>` points
one run at a different settings file (read, and written by `settings set`), so a harness's settings stay out of the
one every HartsyInference process on the machine shares.

**API**:

```
GET  /settings                     server options + every engine setting with its value and source
GET  /settings/engine/{id}         one setting
PUT  /settings/engine/{id}         {"value": "..."} — persists, returns the new state
```

The value is a string in both cases and is parsed with the file's rules, so `"true"`, `"1"` and `"256"` mean
the same thing everywhere. An unknown id, a wrong type or an out-of-range value is rejected at the point of
setting, not at the next startup.

A retired id is not unknown: for 100 releases after it was retired, the file, `--set`, a request and the API accept
it with a warning that names its replacement or says it was removed and is ignored. Saving a renamed id writes its
replacement; saving a removed one writes nothing. `hartsy settings list` ends with the retired ids and the release
each is accepted through.

## Which value wins

```
per-request profile  →  host (KnobStore.Set)  →  settings file  →  declared default
```

`settings get` and the API both report the **source**, which matters because a value can legitimately differ
from what the file says:

**Inside SwarmUI, SwarmUI owns the models folder.** The backend extension calls
`KnobStore.Set(EngineKnobs.ModelsRoot, …)` from SwarmUI's own `ModelRoot` when it initialises, so that is what
governs there, and it persists in SwarmUI's `Settings.fds` like the rest of its configuration. The engine's
settings file governs the CLI, the API and any headless host. Both are deliberate: SwarmUI lists models from
its own tree, so loading them from a different one would be worse than useless. `settings get` reports `host`
for such a value.

## Folders under the models root

The models root is shared with SwarmUI and other tools, which may spell a folder differently from the engine:
SwarmUI's root has `llm/` where the catalog names `LLM/`. Every folder is looked up with the engine's spelling
first. When that folder is missing, the one folder whose name differs from it only in case is used, and a
download goes into it rather than into a second folder beside it. A lookup that searches several places tries the
engine's spelling in all of them before any such folder, so whatever it found before is still what it finds. Two
such folders (`llm/` and `Llm/` with no `LLM/`) are ambiguous: the lookup logs a warning once and keeps the engine's
spelling, so merge them into one. Hand-placed audio checkpoints (RVC voices, YuE2, Demucs) are the exception: their
folders below `audio/` must keep the engine's spelling. Windows and macOS ignore case already, so nothing changes
there.

Each top-level folder has its own setting. `paths.folder.llm`, `paths.folder.audio`, `paths.folder.textEncoders` and
the rest of the `paths.folder.*` family name the folder on disk for one model type. Unset, each uses the name SwarmUI
uses by default (`llm`, `audio`, `Stable-Diffusion`, `VAE`, `text_encoders`, `clip_vision`, `controlnet`, `Lora`,
`Embedding`, `ipadapter`, `Vision`, `Decision`, `Signal`, `Video`, `diffusion_models`, `grounding-dino`, `sam2`, `rtdetr`,
`clipseg`). The catalog keeps its logical names (`LLM/…`, `Audio/…`): only the first path segment is mapped, so a
model's own subfolder (`LLM/nanbeige43/`) sits under whichever folder the setting names.

A lookup tries the folders in order. With a setting, the setting's folder comes first and the catalog's spelling second.
Without one, the catalog's spelling comes first, so a folder that already holds models keeps resolving, and the default
name second. Downloads go to the name the setting or the default chooses, or into an existing folder spelled in another
case. A helper that builds a path itself (a tokenizer, a wake-word model) takes that same folder, so it never starts a
second one beside it.

## Scope: when a setting takes effect

| scope | meaning |
|---|---|
| `Runtime` | read per generation; a per-request profile can override it |
| `Construction` | bound when the engine or a backend is built — **restart to apply** |

`settings set` and the API both say so when the setting is `Construction`. A per-request profile or `set` entry that
would change a `Construction` setting from the value the engine was built with is rejected (400) rather than accepted
and silently ignored; a pin equal to the running value is accepted, so a server started with `--profile reference` takes
per-request `reference` profiles.

One caveat worth knowing: `Runtime` is approximate. Some consumers bind a value into a `static readonly` field
at type-initialisation, which freezes it for the process even though the scope says otherwise.
`KnobScopeIsEnforcedTests` covers the declared cases; the residual gap is real and documented rather than
claimed away.

## Adding a setting

Declare it in the `EngineKnobs.*.cs` partial for its domain and read it through `Knob.Value` at the point of
use. Do not cache a `Runtime` knob in a `static readonly` field — that is the freeze above, and
`KnobScopeIsEnforcedTests` will say so.

## Video tools

Set `paths.ffmpegDir` to a folder containing `ffmpeg` and `ffprobe` or put them on the service account's PATH.
An explicit executable takes precedence. Engine checks sibling tools, the configured folder, absolute PATH entries,
an optional host hint and the verified cache. A probe needs only ffprobe and an encode needs only ffmpeg.
Use `await FfmpegRuntime.ResolveAsync()` for a local diagnostic. It returns paths, sources and versions without
loading a model or downloading anything. Keep paths in host diagnostics.

Windows x64 hosts can set `paths.installFfmpeg` to `true` in the settings file or with
`KnobStore.Set(EngineKnobs.InstallFfmpeg, true)`. The default is off. Request profiles cannot grant consent,
choose executables or relocate the tool cache. Local-only scopes, CLI refusals and `paths.allowDownloads=false`
block installation. Enabling model downloads alone never enables tool downloads.

On a media operation, `FfmpegRuntime.EnsureAsync` can fetch the pinned
[Gyan Essentials 9.1 archive](https://github.com/GyanD/codexffmpeg/releases/tag/9.1) directly from its publisher.
The Windows build enables GPL version 3, libx264 and libx265. See the bundled LICENSE and
[FFmpeg licensing guidance](https://ffmpeg.org/legal.html). HartsyInference packages contain no FFmpeg binaries.
Engine checks the archive and file hashes and installs the two executables and LICENSE under
`paths.modelCacheRoot/tools/ffmpeg/9.1/win-x64` (default root `~/.cache/hartsyinference`).
Use a cache writable only by the trusted host. A verified installation works offline. Synchronous operations
and other platforms use local tools. When optional MP4 output fails, the PNG sequence and any WAV remain available.

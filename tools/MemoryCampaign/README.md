# Offline memory campaign

Use a trusted local model tree, .NET 10 and Python 3.12 or later. The campaign distinguishes physical files, catalog entries, memory forecasts and executions. A projection or a readable header alone says nothing about output quality.

Use [one checkpoint per architecture](VERIFICATION.md#architecture-coverage-on-december-28-utc) to plan live runs. Keep the per-file inventory and per-attempt reports for diagnosis.

## Inventory and catalog

From the repository root on Windows, with an existing results directory, run

```powershell
python tools/MemoryCampaign/inventory.py E:/Models artifacts/memory/raid.csv
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- artifacts/memory/raid.csv artifacts/memory/scan E:/Models/HartsyInference E:/Models/SwarmUI E:/Models
```

The inventory keeps aliases and skips linked directories, Git, virtual environments, node_modules and Python caches. It includes safetensors, GGUF, PyTorch checkpoint extensions, ONNX, TFLite and generic binary files. Expect fixtures, model components and raw voice banks among the results. Inspect the inventory for read errors or missing locations before counting coverage.

- `catalog.jsonl` records each catalog ID and variant under each root, including missing declared assets. For image, video and mesh entries it requests the engine estimate at 512 by 512 with default frames and batch 1. Mesh uses its default profile. A resolved entry can still lack inputs or weights required for execution.
- `headers.jsonl` records physical files once per scan. On resume use the **last row per Identity** for the current inventory. Unchanged successful single-file headers are reused by path, identity, length and write time. GGUF is rechecked because sibling shards can change. A GGUF descriptor count can cover several shards. ONNX counts graph initializers, TFLite counts graph tensors, and PyTorch ZIP uses the engine’s restricted lazy reader. Other binary layouts remain uninspected. The scanner exits with code 1 on reader errors and retains the evidence. Start a new output directory when changing reader implementations.
- GGUF observations record whether the header declares a Hartsy cache source or a tokenizer token table. No metadata value from either key is exported. A cache may require its original model directory. Windows reports the sparse-file flag separately. This flag is a reason to verify the payload before counting the file as real weights. Other platforms leave this field unknown.
- A file can have multiple names or hold a different format from its extension. The scanner checks for safetensors magic before falling back to format-specific readers. Neither the descriptor byte sum nor the file length is an allocation peak.

## Explicit path previews

For a moved checkpoint, supply a CSV with a header and one path per request. Leave Variant empty when using model defaults. Verify the model identity and sidecars separately when discovering candidates by file name.

```csv
Modality,Model,Variant,Path
Image,sd15,,E:/Models/HartsyInference/Stable-Diffusion/SD15/v1-5-pruned-emaonly-fp16.safetensors
Text,qwen35,,E:/Models/HartsyInference/LLM/qwen35/Qwen3.5-0.8B-Q4_K_M.gguf
```

```powershell
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- preview artifacts/memory/local.csv artifacts/memory/preview.jsonl E:/Models/HartsyInference
```

This passes the explicit path to the engine resolver and requests CPU assessment for text, image, video, mesh, vision and embedding. For recipes with a host profile, `HostBytes` records the owned bytes. Mapped pages are accounted for separately by the engine. Text uses assumed context. Other modalities record resolution only. A missing capacity reading can return Unknown. Compare the recorded reasons against the current machine before starting inference.

## MusicGen CPU reuse

With the combined F32 MusicGen small checkpoint installed and host guards in place, run

```powershell
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- warm-music <model-root>
```

This offline check runs the same one-second click with a cold runner, a warm runner and a fresh reload. The last two calls request unload. It compares all WAV bytes in memory and verifies the cache state before each call and after the final unload. The CSV records the decoder minimum, pre-call free readings and post-call process counters. The working set peak is cumulative. No waveform is saved.

## Batch speech reuse

For an installed Whisper variant and an existing short speech clip, run

```powershell
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- warm-asr whisper:tiny E:/Models/HartsyInference clip.wav cpu
```

The command disables model downloads. Each of two cycles keeps a cold runner, transcribes again with
`retention=unload` and checks that the next preview is cold. It verifies identical nonempty transcripts without
writing them. The CSV records working set and private bytes after each request. The process peak is cumulative.
A partial memory estimate can be unknown. Run this check with separate host and device safeguards on shared machines.

## Bark checkpoint lifecycle

For a converted Bark package, set `HARTSY_BARK_STANDIN_BIN` to its local `pytorch_model.bin` with a safetensors header and `HARTSY_BARK_VOCAB` to the matching BERT `vocab.txt`. Run the engine test `AudioCheckpointMappingTests.InstalledBarkRunnerReleasesItsConvertedCheckpointAfterEachLoad`. It opens both files directly and verifies the runner releases the mapping twice. It does not generate speech.

## FastFrames-S component tests

The engine integration tests accept three optional paths. Set `FF_REAL_CONVERSION_PT` to the local `framewise-2step.pt` training checkpoint to check F16 staging and F32 loading sequentially. Set `FF_REAL_COMPANIONS` to that same path to compare the loaded refiner and pixel decoder against their headers. Set `FF_REAL_UMT5` to the local scaled FP8 umT5-XXL safetensors file to test the shared video encoder loader and its disposal.

```powershell
dotnet test tests/HartsyInference.Engine.Tests -c Release -f net10.0 --filter "FullyQualifiedName~FastFramesConversionTests&Category=Integration" --logger "console;verbosity=detailed"
```

These checks open the actual weights on CPU. Allow room for the largest test process and other work. The [measured working sets](VERIFICATION.md#fastframes-s-training-archive) are from one Windows machine. No test downloads a model. The command excludes the separate converted-file comparison.

## Replay

Build the CLI first. Supply a JSON array of trusted workloads like this one. Include every weight, sidecar and input affecting the command in Files. Use the working directory in which the paths resolve.

```json
[
  {
    "Modality": "Vision",
    "Model": "yolo11",
    "Root": "E:/Models/HartsyInference",
    "Files": [
      "tests/HartsyInference.LLM.Tests/Fixtures/MossVl/Preprocess/shapes_256x256.png",
      "E:/Models/HartsyInference/yolov8/yolo11n.safetensors"
    ],
    "Arguments": [
      "vision", "tests/HartsyInference.LLM.Tests/Fixtures/MossVl/Preprocess/shapes_256x256.png",
      "-p", "yolo-yolo11n", "--model-path", "E:/Models/HartsyInference/yolov8/yolo11n.safetensors"
    ],
    "Extension": ".txt",
    "TimeoutSeconds": 240,
    "Backend": "cpu"
  }
]
```

```powershell
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- run artifacts/memory/new/HartsyInference.Cli.exe artifacts/memory/cases.json artifacts/memory/replay
```

Use CLI verbs accepting model, backend and output directory options. The runner supplies those options, disables model downloads, and starts one process per case. Use test inputs suitable for local logs. Keep result directories private. Backend defaults to CPU and timeout to 600 seconds. Ctrl+C cancels admission or stops the current worker.

### Shared machines

Add an optional `HostGuard` object to each workload. These example thresholds allow room for the worker's own allocations after launch.

```json
{
  "HostGuard": {
    "LaunchRamMiB": 16384,
    "LaunchCommitMiB": 17408,
    "MinimumRamMiB": 6656,
    "MinimumCommitMiB": 8704,
    "WaitSeconds": 180,
    "MaximumProcessMiB": 8192
  }
}
```

The running floors default to 2,048 MiB and cannot be lower. Launch thresholds default to their corresponding floors and can only be higher. Free RAM uses the engine's host reading, including Linux cgroup constraints. Windows also checks available commit without page-file growth. Other systems skip the commit check. An unavailable reading on an applicable system blocks launch or stops the worker.

Admission waits up to `WaitSeconds` (default zero), checking once a second. The case timeout starts separately after admission. During execution the serial guard waits 200 ms between checks without queuing behind redirected output. `ProcessSamples` counts completed process readings. `LongestSampleGapMilliseconds` includes the time before the first check and the tail until exit detection. Short jobs with very few samples or long gaps can substantially understate peak memory. It cannot prevent allocations between samples. Only the worker's process tree is stopped. Re-run the same campaign when more room is available.

Optional `MaximumProcessMiB` takes a positive integer. At each sample the runner also checks the CLI worker's peak working set and private bytes. If either reaches the threshold, the runner stops that worker with status `process-limit`, even when host memory is plentiful. The limit applies to each reading separately. The report records the threshold in MiB and the observed peaks in bytes as `PeakWorkingSet` and `SampledPrivateBytes`. Sampling can miss short spikes or stop after an overshoot. Omitting the field leaves the check disabled and preserves earlier case fingerprints, including those with other guard settings.

`result.json` includes `WaitMilliseconds`, the final `LaunchCheck` and any `StopCheck`. Each reading gives free RAM and commit in bytes and whether commit applies. Status names begin with `host-` for RAM or `commit-` for commit. A suffix of `unavailable` means the launch threshold was missed, `pressure` means a running floor was crossed and `unknown` means the reading was missing.

Completed cases with intact nonempty files are skipped on rerun. Omitting `HostGuard` preserves existing resume keys. Changing guard settings creates a new case. The key includes settings and file stamps for the CLI, HartsyInference assemblies and declared inputs. Use a fresh output directory after changing environment, device, cache state, undeclared inputs or other dependencies. Failed runs keep separate logs. The exit code is 1 if a case fails or cannot run.

`result.json` records exit status, elapsed wall time, sampled process peak working set and private bytes. A short-lived worker can finish between samples. These figures exclude child processes and GPU allocations. Completion requires a zero exit code and a nonempty output with the expected extension. Compare hashes or run a numerical parity test separately.

## Warm requests and device forecasts

Use the same local checkpoint and explicitly name the backend to run two load, reuse and unload cycles.

```powershell
dotnet run -c Release --project tools/MemoryCampaign -- warm <local.gguf> cpu
dotnet run -c Release --project tools/MemoryCampaign -- warm-stream <local.gguf> cpu [--ram-limit 18GiB]
dotnet run -c Release --project tools/MemoryCampaign -- switch-cpu <first.gguf> <second.gguf>
dotnet run -c Release --project tools/MemoryCampaign -- preview <paths.csv> <results.jsonl> <model-root> cuda
```

The optional `--ram-limit` applies the same policy to preview and generation on every `warm` or `warm-stream` pass. The harness verifies that the loaded mode, device and saved projection bytes agree with preview. `ProjectionCopyBytesAvoided` shows how many bytes of optional combined projections the CPU loader omitted. A warm forecast counts incremental RAM while the process readings include the model.

The switch test alternates two local checkpoints in one CPU slot without unloading between requests. Pass zero selects the first file and pass one the second. Each file must reproduce its own completion digest in the next cycle. The preview may include provisional `ReplaceableHostBytes`. The loaded placement must use a fresh reading with no provisional credit. The last unload must empty the slot list.

The streaming variant records elapsed milliseconds to the first nonempty visible text chunk from the engine. This includes prompt setup and any model load after preview. It excludes preview and client transport. The model may sample a token before the first visible chunk. Missing chunks leave the field blank. Decode throughput uses the engine timing for tokens after the first. The warm check compares the planned and loaded device and mode, requires a stable greedy output digest, and checks that no placement remains after unloading. Per-request memory samples are taken at completion. They are distinct from the process peaks reported by the separate case runner. The backend argument to preview defaults to CPU.

See [local verification](VERIFICATION.md), [CUDA evidence](CUDA.md) and the [Auto placement review](AUTO_PLACEMENT.md) for coverage and omissions.

[COVERAGE.csv](COVERAGE.csv) lists the 324 catalog keys from the December 26 local scan, grouped by modality, model ID and variant. Missing counts are for the best catalog root. A CUDA forecast is included only for a matching key and local candidate path. A blank field means no matching observation. The CUDA sweep also included standalone headers and duplicate fixtures, so its 136 cases do not correspond one-to-one with catalog rows. It returned 62 resident, 13 streamed, 19 infeasible and two unknown forecasts. Another 38 only resolved a path. Two old build-tree fixtures disappeared between inventory and assessment.

The same 136 inputs ran again on the shared machine with engine commit `6c87a4197`. The CUDA probe reported about 3.93 GiB free. The later CUDA results were 25 resident, nine streamed, 60 infeasible and two unknown. CPU reported nine resident, four infeasible and 83 unknown. Each backend had 38 resolution-only checks and the same two missing files. `CudaSharedPreview` and `CpuSharedPreview` record those later forecasts where the selected path matched. The two CUDA snapshots used different free budgets and builds. They demonstrate how decisions vary under pressure. Neither snapshot certifies execution.

The CPU replay at `5e619d27d` also assessed vision and embedding requests. The same 136 paths produced 11 resident, 11 infeasible and 103 unknown forecasts, nine resolution-only checks and two errors for missing tiny Qwen4 test fixtures. See the [primary checkpoint audit](VERIFICATION.md#guarded-cpu-follow-up-on-december-27) for a second grouping by checkpoint rather than catalog key.

With the `21686053a` engine, the same 136 CPU inputs returned nine resident forecasts, 17 refusals, 99 unknowns and nine resolutions without a forecast. The same two missing Qwen4 fixture paths caused a nonzero exit. The nine resident forecasts include five paths to small Haru test files, the DINOv3 ViT-L/16 encoder and three other GGUF paths. These are path counts. They include test fixtures and do not establish checkpoint completeness, output correctness or the number of distinct models.

Of the 324 distinct catalog keys, 48 had CLI attempts. There were 34 completed across nine modalities, 12 timeouts, one pressure stop and one dispatch failure. The two Nanbeige completions confirm execution only. Of 276 keys without CLI attempts, 213 were unresolved, 45 had catalog paths, 13 had explicit candidate paths only and five had incomplete catalog paths. These are catalog keys, not a count of unique runnable models on disk. Checkpoint-level coverage is incomplete.

## Follow-up executions

`python -B tools/MemoryCampaign/followup.py` reads the guarded CPU replay reports under `artifacts/memory/raid-runs`. It writes [FOLLOWUP.csv](FOLLOWUP.csv) separately from the initial snapshot. The case column is an opaque fingerprint. A new physical checkpoint can have the same catalog key as an earlier run. A preflight refusal has no worker time or peak. A pressure stop ends that case's own worker. Only a successful exit with an output counts as completed. The script exports no checkpoint paths, prompts, generated files or raw exception messages.

Run `python -B tools/MemoryCampaign/followup.py --table-only` to refresh the [modality table](VERIFICATION.md#guarded-cpu-follow-up-on-december-27) from both tracked CSV files. This works without local checkpoints. Check the accompanying narrative separately.

The additional, streaming, guarded and retry batches used the CLI at `0e1d61922` with the guard from `43ecbdcf2`. Use the case-level results for execution coverage. The DINOv3 batch used `71a514169`. The idle batch and speaker packs used `1032b151e`. Later changes need separate checks against the revised binaries.

The `ab9u-branch` rows are the two worktree passes from the [alternating CPU comparison](VERIFICATION.md#alternating-windows-cpu-comparison-on-december-27). The speech and vision retries include the full Cohere run, Bark pressure checks and DA3 Mono Large. The [Nova HD replays](VERIFICATION.md#rvc-v2-pitch-alignment-and-format-replay) produced output before and after the fix. The `rvc11d` and `rvc11d2` batches isolate the pitch alignment correction and `rvc11g` uses the rebuilt CLI. Completion alone cannot establish numerical agreement.

## Speaker and visual manifests

`recipes.py` builds a new manifest from a completed header scan and an installed root. It checks companion files, expected tensor shapes, file lengths and write times. Rerun the scan if any weight changed. The visual profiles cover DA3 Small, DepthPro2 Small, SDXL, Flux2 Klein 4B, Z-Image, Flux3 and PixVid T2V 1.3B. Supply `--weights` to identify a primary checkpoint outside the root, and `--image` for depth. The launch thresholds are campaign safeguards. A blocked launch gives no evidence about the model's actual runtime limit.

The example uses an installed PocketTTS root and the same CLI executable throughout. For Kokoro, use `kokoro` and set `ESPEAK_DATA_DIR` to its installed espeak-ng-data directory before preparing and running the manifest. Add `--voice` and a local English voice ID to select one speaker.

```powershell
python -B tools/MemoryCampaign/recipes.py $headers pockettts $root $manifest
dotnet run -c Release --project tools/MemoryCampaign -- run $cli $manifest $reports
python -B tools/MemoryCampaign/audit_speakers.py $cli $reports $manifest
python -B -m unittest discover -s tools/MemoryCampaign
```

The auditor matches case fingerprints using the same path spellings and file times as the runner. It checks the WAV format and decoded samples, flags duplicate audio and distinguishes an unfinished attempt from one that never ran. The checked-in [speaker table](SPEAKERS.csv) adds elapsed milliseconds, sampled process peaks and launch-time memory from each matching `result.json`. Memory columns are bytes. The table excludes the generated audio and local filesystem paths.

### Haru speech replay on CPU

Use the existing audio cache root containing `tts/higurashi-ai--Haru-4B`. Choose a nonconstant mono PCM16 WAV at 24 kHz with a standard 44-byte header and at most 76,800 samples. Keep the manifest, logs and response local.

```powershell
python -B tools/MemoryCampaign/recipes.py $headers haru $root $manifest --recording $recording
& $runner run $cli $manifest $results
```

This case exercises the native duplex loader. The manifest checks the recorded inventory and both companion hashes. The CLI checks the original checkpoint under the worker guard. The runner disables downloads, uses an empty settings file and rejects stand-ins. The 24-frame bound covers the recording and reply. The language model still allocates its normal context. Launch requires at least 24 GiB of free RAM and 30 GiB of commit. Stop at 8 GiB of remaining RAM, 10 GiB of remaining commit, a 16 GiB worker limit or 1,800 seconds. These are test safeguards. They do not predict the model's peak. Completion requires one nonconstant mono WAV with the input length rounded up to 3,200-sample frames. This does not assess conversation quality.

### Magenta RT3 on CPU

Point `$root` at the installed Magenta RealTime 3 release containing `checkpoints/mrt3_base.safetensors` and `resources/spectrostream/decoder.safetensors`. Use the current header scan and a fresh manifest.

```powershell
python -B tools/MemoryCampaign/recipes.py $headers magenta-rt3 $root $manifest
& $runner run $cli $manifest $results
```

The worker opens a stream without a text style and runs two greedy steps. SpectroStream withholds the first 40 ms for lookahead. Completion and resume both require one 48 kHz stereo PCM16 WAV with a silent first frame and a nonconstant second frame on each channel. This checks one output frame. It does not exercise MusicCoCa or establish audio quality.

The worker skips immediately below 28 GiB of available RAM or 32 GiB of available Windows commit. It stops below 8 GiB of remaining RAM or 10 GiB of remaining commit, at a sampled process limit of 22 GiB or after 1,200 seconds. These thresholds are test safeguards.

### PixVid sampler on CPU

To isolate the real 1.3B transformer and convolutional pixel head from the large text encoder, point `HARTSY_PIXVID_1P3B` to the existing 480p safetensors file with its config and index alongside it. On an idle host with sufficient RAM and commit, run the following check with a process monitor.

```powershell
dotnet test tests/HartsyInference.Diffusion.Tests -c Release -f net10.0 --filter "FullyQualifiedName~PixVidCpuSamplingTests" --logger "console;verbosity=detailed"
```

The test uses synthetic zero text features and one denoising step. It checks the 128 × 96 pair before and after RGB conversion and prints process and native memory samples. An unset or missing checkpoint skips the test. Record a passing run as a sampler check only. The separate CLI workload still needs the real umT5 encoder.

### Idol splats on CPU

Use an existing, single-frame RGBA cutout PNG up to 512 × 512. Pillow checks the alpha channel before the run, so the input does not trigger an unlisted matting model. Supply a new manifest path for each model. The recipe checks the catalog denoiser, DINOv3 and both VAEs against the local scan. The standalone Turbo variant also requires both phase adapters.

```powershell
$env:DOTNET_PROCESSOR_COUNT = '2'
$headers = 'artifacts/memory/scan/headers.jsonl'
$root = 'E:/Models/HartsyInference'
$image = 'artifacts/memory/cutout.png'
$manifest = 'artifacts/memory/idol-turbo.json'
python -B tools/MemoryCampaign/recipes.py $headers idol-turbo $root $manifest --image $image
if ($LASTEXITCODE -ne 0) { throw 'Idol preflight failed' }
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- run $cli $manifest artifacts/memory/idol-turbo
```

Choose `idol`, `idol-turbo`, `budget3d-idol` or `budget3d-idol-turbo`. Each smoke case uses one step and 32,768 splats. The budgeted variants use 6.25% of the latent tokens. Inspect the resulting PLY for finite vertex attributes. A one-step run cannot validate both Turbo phases or full sampling quality. The worker requires 15 GiB free RAM and 19 GiB free commit to start, with an 8 GiB sampled process limit.

### Hunyuan3D shape and FastFrames-S on CPU

Use the current scanner's `headers.jsonl`, a trusted catalog installation and a new manifest filename per case. Run one case at a time. The recipes pin the primary checkpoint under the supplied root and include companion files in the resume key. Omit `--weights`. From the repository root, set `$cli` to the CLI executable and run the following in a dedicated PowerShell session.

```powershell
$env:DOTNET_PROCESSOR_COUNT = '2'
$headers = 'artifacts/memory/scan/headers.jsonl'
$root = 'E:/Models/HartsyInference'
$image = 'tests/HartsyInference.LLM.Tests/Fixtures/MossVl/Preprocess/shapes_256x256.png'
$manifest = 'artifacts/memory/shape-fast.json'
python -B tools/MemoryCampaign/recipes.py $headers hunyuan3d-fast $root $manifest --image $image
if ($LASTEXITCODE -ne 0) { throw 'Shape preflight failed' }
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- run $cli $manifest artifacts/memory/shape-fast
```

The shape choices are `hunyuan3d`, `hunyuan3d-fast`, `hunyuan3d-mini`, `hunyuan3d-mv` and `hunyuan3d-turbo`. Each uses one PNG up to 512 × 512, one step, grid 16 and seed 42. MV uses only the front view. Each build needs its stock `config.yaml`. Turbo also needs the FlashVDM decoder and configuration in `3D/hunyuan3d-vae-turbo`.

```powershell
$manifest = 'artifacts/memory/fastframes-s.json'
python -B tools/MemoryCampaign/recipes.py $headers fastframes-s $root $manifest
if ($LASTEXITCODE -ne 0) { throw 'Video preflight failed' }
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- run $cli $manifest artifacts/memory/fastframes-s
```

FastFrames-S needs a successful PyTorch header scan for `framewise-2step.pt` and safetensors scans for the KV refiner, pixel decoder and scaled FP8 umT5. Rescan if the archive was marked `uninspected-format`. Check for five 832 × 480 files named `frame_0001.png` through `frame_0005.png` in the trial's frame directory. MP4 muxing is optional. The runner checks for a successful exit and at least one nonempty matching file anywhere under the trial. Verify frame count, GLB geometry and quality separately.

| Case | Launch RAM / Windows commit | Process stop | Timeout |
|---|---|---|---|
| Mini | 20 / 24 GiB | 12 GiB | 20 min |
| Other shape builds | 24 / 28 GiB | 16 GiB | 20 min |
| FastFrames-S | 30 / 34 GiB | 22 GiB | 60 min |

These trials skip immediately without launch headroom. The [sampled guards](#shared-machines) stop a worker below 8 GiB free RAM or 10 GiB free Windows commit, or when either process reading reaches its threshold. Peaks may overshoot between samples. The thresholds are trial limits. Complete generation peaks remain unverified for the larger builds.

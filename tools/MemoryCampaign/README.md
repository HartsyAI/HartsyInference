# Offline memory campaign

Use trusted local weights, Python 3.12+ and .NET 10 from the repository root. Keep prompts, logs and outputs private.
Check [admission limits](AUTO_PLACEMENT.md) and select [one checkpoint per graph](VERIFICATION.md) before running.
A resolved path, forecast, completed output and numerical match are separate observations.

## Inventory and catalog

Create `artifacts/memory` first. Adapt these Windows paths.

```powershell
python tools/MemoryCampaign/inventory.py E:/Models artifacts/memory/raid.csv
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- artifacts/memory/raid.csv artifacts/memory/scan E:/Models/HartsyInference E:/Models/SwarmUI E:/Models
```

- The inventory keeps file aliases and skips linked directories, caches and development environments. Check for read errors.
- `catalog.jsonl` lists variants and missing assets per root. Image, video and mesh estimates use 512×512, default frames and batch 1.
- In `headers.jsonl` use the last row per physical `Identity`. The scanner reuses successful single-file headers by path, identity,
  length and timestamp. GGUF siblings can change, so these get rechecked. Start a fresh directory after changing readers.
- Verify sparse payloads, renamed files, cache sources and sidecars separately. Descriptors and file length cannot predict allocation peaks.
  Reader errors retain results and exit 1.

## Explicit path previews

Supply one checkpoint per CSV row. An empty variant selects the default. Append `cuda` to override the CPU default.

```csv
Modality,Model,Variant,Path
Image,sd15,,E:/Models/HartsyInference/Stable-Diffusion/SD15/v1-5-pruned-emaonly-fp16.safetensors
Text,qwen35,,E:/Models/HartsyInference/LLM/qwen35/Qwen3.5-0.8B-Q4_K_M.gguf
```

```powershell
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- preview artifacts/memory/local.csv artifacts/memory/preview.jsonl E:/Models/HartsyInference
```

Text assumes a context length. Image, video, mesh, vision and embedding also request assessments.
Some entries only resolve a path. Compare live capacity and recorded reasons before running. `HostBytes` excludes mapped pages.

## Replay

Build the CLI. Include all weights, sidecars and inputs in `Files`. Choose a verb accepting model, backend and output directory.
The [runner](CaseRunner.cs) supplies those options, disables downloads and launches one worker per case (CPU, 600 s by default).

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

Completion requires exit 0 and nonempty expected output. Check hashes or tolerances separately. Ctrl+C interrupts admission or
the worker. Rerun with the same manifest and destination to reuse intact successes. Resume keys include settings and file stamps
for the CLI, HartsyInference assemblies and declared inputs. Use fresh results after device, environment or cache changes.
Failures keep separate logs and cause exit 1.

### Shared machines

Add `HostGuard` inside each workload. Launch thresholds should leave room for worker allocations.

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

Free RAM includes Linux cgroups. Only Windows checks available commit without page-file growth. Running floors default to
2,048 MiB and cannot go lower. Launch thresholds default to those floors. Admission checks once per second up to `WaitSeconds`
(default 0), before the worker timeout. Missing readings block launch or stop the worker.

Check `result.json` for wait time and launch/stop readings. `host-` and `commit-` identify the constrained resource.
`unavailable` means below launch threshold, `pressure` below running floor, `unknown` missing data.
Optional `MaximumProcessMiB` stops the worker tree at either peak working set or private byte threshold (`process-limit`).
Samples about 200 ms apart can miss peaks or overshoot. Check `ProcessSamples` and `LongestSampleGapMilliseconds`.
Process counters exclude GPU allocations and children.

## Warm requests and device forecasts

Pass one of these forms after `dotnet run -c Release -f net10.0 --project tools/MemoryCampaign --`.
Supply independent host and GPU guards for warm checks. Process peaks are cumulative.

| Arguments | What to check |
|---|---|
| `warm <local.gguf> cpu [--ram-limit 18GiB]` | Two load, reuse and unload cycles. Match planned device, mode, saved projection bytes and greedy digest. Warm forecasts count incremental bytes. |
| `warm-stream <local.gguf> cpu [--ram-limit 18GiB]` | Also time first visible text including load after preview, excluding transport. Blank means no visible chunk. Decode rate excludes first token. |
| `switch-cpu <first.gguf> <second.gguf>` | Alternate files in one slot. Each reproduces its digest. Provisional `ReplaceableHostBytes` disappears on load. Final unload empties slots. |
| `warm-asr whisper:tiny E:/Models/HartsyInference clip.wav cpu` | Two cold and reused pairs. Compare nonempty transcripts in memory and inspect cold preview after unload. |
| `warm-music <model-root>` | MusicGen Small combined F32. Compare WAV bytes for cold, warm and reloaded one-second clicks in memory. |

## Speaker and visual manifests

Set `$headers` to the current `headers.jsonl`, `$root` to the installed model root and `$cli` to the built executable.
Choose fresh `$manifest` and `$reports` paths. [Recipes](recipes.py) check companions, shapes, lengths and timestamps.
Rescan changed weights and run one case at a time.

```powershell
python -B tools/MemoryCampaign/recipes.py $headers pockettts $root $manifest
if ($LASTEXITCODE -ne 0) { throw 'Manifest preflight failed' }
dotnet run -c Release -f net10.0 --project tools/MemoryCampaign -- run $cli $manifest $reports
python -B tools/MemoryCampaign/audit_speakers.py $cli $reports $manifest
```

The speaker auditor checks WAV samples and duplicates using the original paths and timestamps. For `kokoro` set
`ESPEAK_DATA_DIR` before preparation and replay. Replace `pockettts` and append any required flags for other recipes.
Skip the speaker audit for other output types.

| Recipe | Inputs and limits |
|---|---|
| `haru` | Root containing `tts/higurashi-ai--Haru-4B`. Add `--recording <wav>`, nonconstant mono PCM16 at 24 kHz, 44-byte header, ≤76,800 samples. |
| `magenta-rt3` | Base and SpectroStream weights. Two greedy 40 ms frames at 48 kHz stereo. Expect silent lookahead then varying PCM on each channel. |
| `idol`, `idol-turbo`, `budget3d-idol`, `budget3d-idol-turbo` | Add `--image <rgba.png>`, one cutout ≤512² with alpha verified by Pillow. Check 32,768 finite splats after one step. Budgeted variants keep 6.25% of tokens. |
| `hunyuan3d`, `-fast`, `-mini`, `-mv`, `-turbo` | Append suffix to base name. Stock config and `--image <file.png>` ≤512². One step, grid 16, seed 42. MV uses front view only. |
| `fastframes-s` | Rescan `framewise-2step.pt` with PyTorch header support and check refiner, decoder and scaled FP8 umT5. Expect five 832×480 files. |

| Case | Launch RAM / Windows commit | Process stop | Timeout |
|---|---|---|---|
| Mini | 20 / 24 GiB | 12 GiB | 20 min |
| Other shape builds | 24 / 28 GiB | 16 GiB | 20 min |
| FastFrames-S | 30 / 34 GiB | 22 GiB | 60 min |
| Magenta RT3 | 28 / 32 GiB | 22 GiB | 20 min |

## Installed component checks

- Bark mapping release twice, no synthesis. Set `HARTSY_BARK_STANDIN_BIN` to the converted safetensors `pytorch_model.bin`
  and `HARTSY_BARK_VOCAB` to BERT `vocab.txt`. Run `AudioCheckpointMappingTests.InstalledBarkRunnerReleasesItsConvertedCheckpointAfterEachLoad`.
- FastFrames-S. Set `FF_REAL_CONVERSION_PT` and `FF_REAL_COMPANIONS` to `framewise-2step.pt` and `FF_REAL_UMT5`
  to scaled FP8 umT5-XXL. Allow RAM for real CPU loads.
- PixVid. Set `HARTSY_PIXVID_1P3B` to 480p weights with sibling config and index. One 128×96 step uses zero text features.

```powershell
dotnet test tests/HartsyInference.Engine.Tests -c Release -f net10.0 --filter "FullyQualifiedName~FastFramesConversionTests&Category=Integration" --logger "console;verbosity=detailed"
dotnet test tests/HartsyInference.Diffusion.Tests -c Release -f net10.0 --filter "FullyQualifiedName~PixVidCpuSamplingTests" --logger "console;verbosity=detailed"
```

## Follow-up executions

Use `python -B tools/MemoryCampaign/followup.py` on guarded CPU reports under `artifacts/memory/raid-runs`.
Update [the table](VERIFICATION.md#guarded-cpu-follow-up-on-december-27) from both published CSVs with
`python -B tools/MemoryCampaign/followup.py --table-only`. Check its narrative and run
`python -B -m unittest discover -s tools/MemoryCampaign`.

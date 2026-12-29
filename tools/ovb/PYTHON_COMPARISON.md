# OVB comparison with diffusers

Use the release's `Flux2KleinPipeline` with the OVB transformer, BF16, CFG 3.5 and 28 steps. Compare the engine at identical prompts, noise, sigma schedule and image. See [GPU job](GPU_JOB.md) for authorization and the separate COCO protocol.

## Inputs and setup

Use Python 3.12. Set paths without spaces for the commands below. Record revisions, hashes and driver. The [4B input manifest](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/ovb/PYTHON_COMPARISON.md#L15-L31) pins components and photos for the 12 GB 3060 results.

| Bash variable | Contents |
|---|---|
| `VENV`, `OVB_SRC` | New venv and upstream decoder checkout |
| `BASE` | FLUX.2-klein-base-4B encoder, tokenizer, VAE and scheduler at `a3b4f4849157f664bdbc776fd7453c2783562f4d` |
| `DIT` | FunAILab/Open-Vision-Banana 4B zeroshot transformer (`checkpoint-87500-95000-w25`) at `558ea8abe9818b2f72932f6a828cc28e58ccbc6b` |
| `MODELS_ROOT` | Engine models tree including `text_encoders/qwen_3_4b.safetensors` and `VAE/Flux/flux2-vae.safetensors` |
| `ROOT`, `PROMPTS` | Fresh output directory and `$ROOT/prompts` |
| `IMG` | COCO val2017 `000000032887.jpg`, then `000000065350.png` for a second segment run in a separate output directory |

```bash
# Windows, Git Bash (venv executables live in Scripts/). On Linux use bin/python.
py -3.12 -m venv $VENV
$VENV/Scripts/python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
$VENV/Scripts/python.exe -m pip install diffusers==0.39.0 transformers==4.57.6 accelerate==1.14.0 tokenizers==0.22.2 \
  safetensors==0.8.0 numpy==2.5.4 pillow==13.0.0
git clone https://github.com/OpenVisionBanana/OpenVisionBanana $OVB_SRC && git -C $OVB_SRC checkout d457d3f7fe3a871d757956167ed552a1b4762ad8
```

## Run 4B

From the repository root in Git Bash (on Linux use `bin/python` and POSIX paths). First generate exact prompts, then capture reference stages and three timings. Model offload fits the 12 GB card.

```bash
PY=$VENV/Scripts/python.exe; T=tests/HartsyInference.Diffusion.Tests/HartsyInference.Diffusion.Tests.csproj
# 1. The prompts as the engine builds them (CPU).
OVB_PARITY_PROMPTS_OUT="$(cygpath -w $PROMPTS)" CUDA_VISIBLE_DEVICES=-1 dotnet test $T -c Release \
  --filter "FullyQualifiedName~TheEnginePromptsAreWrittenForTheReference"
TASKS="--task segment=$PROMPTS/segment.txt --task depth=$PROMPTS/depth.txt --task normal=$PROMPTS/normal.txt"
# 2. diffusers bf16, the release's settings, three warm timed runs of the segment task.
$PY -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/bf16 --offload model --timed-runs 3
```

Exercise [the engine tests](../../tests/HartsyInference.Diffusion.Tests/Parity/OvbRealWeightParityTests.cs) in order. The GPU test writes `engine.safetensors` next to each reference. The separate CPU check then reads those files. Treat skips as missing evidence.

```bash
export HARTSY_REQUIRE_REAL_WEIGHTS=1 OVB_PARITY_TIMED_RUNS=3
export OVB_PARITY_DIT="$(cygpath -w "$DIT/diffusion_pytorch_model.safetensors.index.json")"
export OVB_PARITY_REF="$(cygpath -w "$ROOT/bf16/index.json")"
export OVB_PARITY_MODELS_ROOT="$(cygpath -w "$MODELS_ROOT")"
dotnet test "$T" -c Release --no-build --filter "FullyQualifiedName~TheEngineStagesAreWrittenBesideTheDiffusersReference" --logger "console;verbosity=detailed"
dotnet test "$T" -c Release --no-build --filter "FullyQualifiedName~TheEngineLaneReachesThePadLane"
```

Compute the FP32 DiT floor on the saved BF16 inputs, then the CPU text floor (about 16 GB host RAM each). Pass the engine's VAE so the scorer uses its F32 BatchNorm stats.

```bash
$PY -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/fp32-release --dtype fp32 --offload group --inputs-from $ROOT/bf16
$PY -u tests/python-reference/dump_ovb_reference.py --base $BASE --text-floor $TASKS --out $ROOT/fp32-release
# 5. Score, and gate the lanes that must match (exit 1 on a failed bound).
$PY tests/python-reference/compare_ovb_reference.py --ref $ROOT/bf16 --floor $ROOT/fp32-release \
  --legend $PROMPTS/segment_legend.json --vae $MODELS_ROOT/VAE/Flux/flux2-vae.safetensors --release $OVB_SRC \
  --gate-lanes dit,pad --max-final-relrms 0.10 --min-decode-psnr 45
```

## Bounds the test and the gate enforce

| Check | Bound | Measured on the 3060 (000000032887 segment / depth / normal; 000000065350 segment) |
|---|---|---|
| Token ids, cond and uncond | equal | equal |
| dit lane final latent vs diffusers bf16 (relRMS) | ≤ 0.10 | 0.022 / 0.033 / 0.035; 0.063 (diffusers' own bf16 is 0.022–0.035 from fp32) |
| pad lane final latent | ≤ 0.10 | 0.022 / 0.041 / 0.058; 0.042 |
| engine lane final latent (`TheEngineLaneReachesThePadLane`) | ≤ 0.16 segment, 0.15 depth, 0.21 normal | 0.038 / 0.118 / 0.170; 0.131 with the padding rows at their own index (0.25 / 0.55 / 0.66; 0.44 with all of them at position 1, which misses every bound) |
| decode lane PSNR vs diffusers' image | ≥ 45 dB | 61.4 / 53.7 / 50.2; 58.9 |

The 3060 columns are segment, depth and normal on 32887, then segment on 65350. [Full before/after measurements](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/ovb/PYTHON_COMPARISON.md#L287-L318) show why the engine's separate per-task bounds matter.

- `dit` uses reference features and reference tokens. Step zero isolates one forward. Later steps include trajectory drift.
- `pad` replaces only padding rows with the reference's. `engine` uses its own features and reference-image tokens. Check conditional and unconditional token IDs exactly.
- Decode uses the reference's final latent through engine normalization and VAE. The C# test measures unpacked latents. Python scores normalized packed ones.
- Bisect the first stage exceeding the BF16-to-FP32 floor. Inspect content rows separately because the first three template rows dominate RMS. See [text-encoder diagnostics](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/ovb/PYTHON_COMPARISON.md#L171-L266) for weight, tap and quantization commands.

## Timing

Save `engine_timings.json` before repeating the GPU test with `OVB_PARITY_COLD_ENCODE=1`. Diffusers re-encodes each prompt. Sample whole-card memory alongside stage times. `OVB_PARITY_LOG=debug` adds placement and timing logs.

On the 3060 segment run, cache hits took 56.6–58.0 s and misses 99.1–104.3 s. Diffusers took 71.8 s on 0.39/torch 2.11 and 63.7 s on 0.43/torch 2.15. The cause of the high cold cost was unresolved. [Timing breakdown](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/ovb/PYTHON_COMPARISON.md#L115-L132).

## 9B on a 24 GB card

Use authorized local FLUX.2-klein-base-9B components (gated), `checkpoint-coco86750-w25` (4 FP32 shards, 36.3 GB), and a fresh output root. Set `OVB_PARITY_VARIANT=open-vision-banana-9b` before the engine test. Record the selected Qwen3-8B encoder, any fallback, `OVB_PARITY_LOWVRAM` setting and actual peak memory. The [9B results](../../docs/Checklists/MODEL_STATUS_IMAGE.md#open-vision-banana) distinguish FP4-mixed and FP8 encoders.

Use model offload for the reference. Allow ~37 GB host RAM for the FP32 DiT and ~33 GB for the CPU text floor. Report omitted checks. Treat the C# bounds as 4B baselines. Score 9B without `--gate-lanes` until its own tolerances are established. See [9B path examples](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/ovb/PYTHON_COMPARISON.md#L157-L169).

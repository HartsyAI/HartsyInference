# OVB against diffusers: how to run the comparison

The engine's Open Vision Banana output and speed against the release's own Python path (`Flux2KleinPipeline` with the OVB
transformer, guidance 3.5, 28 steps, bf16, the prompt verbatim; OpenVisionBanana @ d457d3f `common/flux2_runtime.py` and the
README quickstart). Three pieces, run in this order:

| Piece | What it does |
|---|---|
| [`dump_ovb_reference.py`](../../tests/python-reference/dump_ovb_reference.py) | The diffusers call once per task, with every stage captured from inside it (noise, embeddings, reference tokens, per-step latents and velocities, image), plus warm timed runs. `--inputs-from <dump> --dtype fp32` repeats the DiT loop at fp32 on the same inputs (the precision floor); `--text-floor` encodes the prompts with the fp32 text encoder on the CPU. |
| [`OvbRealWeightParityTests`](../../tests/HartsyInference.Diffusion.Tests/Parity/OvbRealWeightParityTests.cs) | The engine's pipeline, built by `Flux2Recipe` as the service builds it, run stage by stage on the saved inputs: an engine lane (its own encoders, the saved noise), a pad lane (diffusers' padding rows of the prompt features), a DiT lane (the saved embeddings and reference tokens) and a decode lane (the saved final latent). Writes `engine.safetensors` beside each reference and `engine_timings.json`. Its second fact writes the prompts exactly as the vision route builds them. |
| [`compare_ovb_reference.py`](../../tests/python-reference/compare_ovb_reference.py) | Relative RMS per stage, per-step latents and velocities, decoded-image differences, and the release's own decoders on both pictures (mask IoU, depth, normals), with `OvbDecoder` checked against them. |

## Environment

The reference venv uses the release's own pins (OpenVisionBanana `requirements.txt` @ d457d3f): torch 2.11.0+cu128,
torchvision 0.26.0+cu128, diffusers 0.39.0, transformers 4.57.6, accelerate 1.14.0, tokenizers 0.22.2, safetensors 0.8.0. A second
venv with torch 2.15.0+cu132, torchvision 0.29.2+cu132, diffusers 0.43.0 and transformers 5.25.0 gives bit-identical fp32 text
features and ran 16% faster per step on the 3060; time both and compare the engine with the faster one.

```bash
python -m venv $VENV && $VENV/bin/python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
$VENV/bin/python -m pip install diffusers==0.39.0 transformers==4.57.6 accelerate==1.14.0 tokenizers==0.22.2 safetensors==0.8.0 numpy pillow
```

The release checkout (for its decoders): `git clone https://github.com/OpenVisionBanana/OpenVisionBanana $OVB_SRC && git -C $OVB_SRC checkout d457d3f7fe3a871d757956167ed552a1b4762ad8`.

## 4B on a 12 GB card (what the 3060 ran)

Base components from `black-forest-labs/FLUX.2-klein-base-4B` @ `a3b4f4849157f664bdbc776fd7453c2783562f4d` (ungated): every
file except `transformer/diffusion_pytorch_model.safetensors` and the BFL single file. diffusers needs model offload here: the
bf16 text encoder (8.0 GB) and DiT (7.75 GB) do not fit together (`--offload none` only runs by spilling into Windows shared
memory: three steps did not finish in 10 minutes).

```bash
ROOT=/data/ovb-parity; PROMPTS=$ROOT/prompts; IMG=/data/coco2017/jpg/000000032887.jpg
BASE=/models/hf/FLUX.2-klein-base-4B; DIT=/models/OpenVisionBanana/OVB-4B-zeroshot   # config.json + 2 fp32 shards
# 1. The prompts as the engine builds them (CPU).
OVB_PARITY_PROMPTS_OUT=$PROMPTS CUDA_VISIBLE_DEVICES=-1 dotnet test tests/HartsyInference.Diffusion.Tests -c Release \
  --filter "FullyQualifiedName~TheEnginePromptsAreWrittenForTheReference"
TASKS="--task segment=$PROMPTS/segment.txt --task depth=$PROMPTS/depth.txt --task normal=$PROMPTS/normal.txt"
# 2. diffusers bf16, the release's settings, three warm timed runs of the segment task.
$VENV/bin/python -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/bf16 --offload model --timed-runs 3
# 3. The engine on the same inputs (GPU lane; skipped, not passed, when a variable is unset).
OVB_PARITY_DIT=$DIT/diffusion_pytorch_model.safetensors.index.json OVB_PARITY_REF=$ROOT/bf16/index.json \
OVB_PARITY_MODELS_ROOT=$MODELS_ROOT OVB_PARITY_TIMED_RUNS=3 \
  dotnet test tests/HartsyInference.Diffusion.Tests -c Release --no-build \
  --filter "FullyQualifiedName~TheEngineStagesAreWrittenBesideTheDiffusersReference" --logger "console;verbosity=detailed"
# 4. The fp32 floor: the same DiT loop on the bf16 run's inputs (group offload; about 16 GB of host RAM for the 4B DiT).
$VENV/bin/python -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/fp32 --dtype fp32 --offload group --inputs-from $ROOT/bf16
$VENV/bin/python -u tests/python-reference/dump_ovb_reference.py --base $BASE --text-floor $TASKS --out $ROOT/fp32   # CPU, ~16 GB RAM
# 5. Score.
$VENV/bin/python tests/python-reference/compare_ovb_reference.py --ref $ROOT/bf16 --floor $ROOT/fp32 \
  --legend $PROMPTS/segment_legend.json --vae $MODELS_ROOT/VAE/Flux/flux2-vae.safetensors --release $OVB_SRC
```

`--vae` is the engine's VAE file, not the diffusers one: the scorer undoes the engine's per-step un-normalize with its own
BatchNorm stats (F32 there, bf16 in the diffusers repo, up to 0.36% apart). `$MODELS_ROOT` holds the engine's side models (`text_encoders/qwen_3_4b.safetensors`, `VAE/Flux/flux2-vae.safetensors`); the
test turns side-model downloads off. Run an `nvidia-smi` sampler beside step 3 for the engine's whole-card peak; the dumper
records diffusers' own (nvidia-smi and torch).

## 9B on a 24 GB card

Not run. The same five steps with these changes:

- **Base components.** `black-forest-labs/FLUX.2-klein-base-9B` is **gated** (FLUX Non-Commercial licence). It needs an HF
  account that has accepted the licence on the GPU box; do not substitute files without saying so. It holds the Qwen3-8B text
  encoder (bf16, about 16 GB), the tokenizer, the scheduler config and the VAE.
- **Transformer.** `DIT=/models/OpenVisionBanana/OVB-9B-zeroshot/transformer` (4 fp32 shards, 36.3 GB; checkpoint
  `final_models/9B/zeroshot/checkpoint-coco86750-w25`). Loading it at bf16 needs about 20 GB of host RAM.
- **diffusers memory.** Model offload: the bf16 DiT is about 18 GB and the encoder about 16 GB, which do not fit 24 GB
  together. Record whether `--offload none` fails (it should) and use `--offload model` as the release README does.
- **Engine.** `OVB_PARITY_VARIANT=open-vision-banana-9b` and `OVB_PARITY_DIT=$DIT/diffusion_pytorch_model.safetensors.index.json`.
  The engine's 9B side model is `text_encoders/qwen_3_8b.safetensors` (Comfy-Org fp4-mixed Qwen3-8B). The 9B DiT is about 18 GB
  at F16 and `Flux2EditPipeline` preloads it whole, so on 24 GB it needs the block-streaming work for FLUX.2 or must be shown
  to fit; the harness logs the engine's `[VRAM]` lines.
- **Floor.** fp32 group offload of the 9B needs about 37 GB of host RAM; the text floor (Qwen3-8B fp32 on the CPU) about 33 GB.
  Skip either if the box cannot hold it and say so.

```bash
BASE=/models/hf/FLUX.2-klein-base-9B; DIT=/models/OpenVisionBanana/OVB-9B-zeroshot/transformer; ROOT=/data/ovb-parity-9b
$VENV/bin/python -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/bf16 --offload model --timed-runs 3
OVB_PARITY_VARIANT=open-vision-banana-9b OVB_PARITY_DIT=$DIT/diffusion_pytorch_model.safetensors.index.json \
OVB_PARITY_REF=$ROOT/bf16/index.json OVB_PARITY_MODELS_ROOT=$MODELS_ROOT OVB_PARITY_TIMED_RUNS=3 \
  dotnet test tests/HartsyInference.Diffusion.Tests -c Release --no-build \
  --filter "FullyQualifiedName~TheEngineStagesAreWrittenBesideTheDiffusersReference" --logger "console;verbosity=detailed"
$VENV/bin/python -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/fp32 --dtype fp32 --offload group --inputs-from $ROOT/bf16
$VENV/bin/python tests/python-reference/compare_ovb_reference.py --ref $ROOT/bf16 --floor $ROOT/fp32 \
  --legend $PROMPTS/segment_legend.json --vae $MODELS_ROOT/VAE/Flux/flux2-vae.safetensors --release $OVB_SRC
```

## Reading the numbers

- Text, reference and image rows give a relative RMS against diffusers bf16 and, with the floor, against fp32. The engine
  matches when its distance to fp32 is about what diffusers' own bf16 is (`*_vs_fp32` against `bf16_vs_fp32`).
- Step 0 of the DiT lane has identical inputs on both sides: `v_dit_vs_bf16` and `v_dit_vs_fp32` there are a single
  real-weight forward comparison. Later steps also carry each side's trajectory, which drifts under CFG 3.5.
- The decode lane isolates the VAE decoder: diffusers' final latent through the engine's decoder against diffusers' image.
- Do not change a tolerance to make a row pass; bisect the first stage whose `*_vs_fp32` clearly exceeds `bf16_vs_fp32`.

## The three lanes, and checking an engine fix

One run of step 3 writes every lane into `engine.safetensors`, and step 5 scores each one. Nothing needs selecting.

| Lane | Prompt features | Reference tokens | Answers |
|---|---|---|---|
| `engine` | the engine's own | the engine's own | the engine as shipped |
| `pad` | the engine's for the real tokens, diffusers' for the padding rows | the engine's own | the engine with diffusers' padding rows |
| `dit` | diffusers' | diffusers' | the denoise loop and decode alone |

To check a change to the text encoder, rebuild the test project and repeat steps 3 and 5 against the existing reference
dumps (no Python rerun is needed: the reference does not depend on the engine). A change that makes the padding rows match
diffusers' moves the `engine` lane onto the `pad` lane. The 3060 values on this commit, for COCO `000000032887`:

| Metric | `engine` | `pad` | `dit` |
|---|---|---|---|
| Prompt features, padding rows, relRMS vs fp32 (segment cond) | 0.95 | 0 by construction | 0 by construction |
| Step-0 velocity, relRMS vs fp32 (segment / depth / normal) | 0.48 / 0.55 / 0.54 | 7.2e-3 / 1.1e-2 / 1.5e-2 | 1.5e-3 / 1.9e-3 / 2.3e-3 |
| Final latent, relRMS vs fp32 | 0.25 / 0.55 / 0.66 | 1.5e-2 / 3.4e-2 / 5.2e-2 | 3.2e-3 / 4.7e-3 / 6.7e-3 |
| Person IoU vs diffusers bf16 | 0.946 | 0.998 | 0.997 |
| Depth MAE vs diffusers bf16 | 0.085 | 0.0023 | 0.0014 |
| Normals, mean angle vs diffusers bf16 | 22.0° | 2.2° | 1.6° |

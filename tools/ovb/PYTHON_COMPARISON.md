# OVB against diffusers: how to run the comparison

The engine's Open Vision Banana output and speed against the release's own Python path (`Flux2KleinPipeline` with the OVB
transformer, guidance 3.5, 28 steps, bf16, the prompt verbatim; OpenVisionBanana @ d457d3f `common/flux2_runtime.py` and the
README quickstart). Three pieces, run in this order:

| Piece | What it does |
|---|---|
| [`dump_ovb_reference.py`](../../tests/python-reference/dump_ovb_reference.py) | The diffusers call once per task, with every stage captured from inside it: noise, prompt features, the `input_ids` the text encoder received, reference tokens, per-step latents and velocities, sigmas, image. Also warm timed runs. `--inputs-from <dump> --dtype fp32` repeats the DiT loop at fp32 on the same inputs (the precision floor); `--text-floor` encodes the prompts with the fp32 text encoder on the CPU. |
| [`OvbRealWeightParityTests`](../../tests/HartsyInference.Diffusion.Tests/Parity/OvbRealWeightParityTests.cs) | The engine's pipeline, built by `Flux2Recipe` as the service builds it, run stage by stage on the saved inputs in four lanes (below). Writes `engine.safetensors` beside each reference and `engine_timings.json`, and **asserts** the bounds below. `TheEngineLaneReachesThePadLane` asserts the engine lane; it is skipped by name until the padding-position fix lands. `TheEnginePromptsAreWrittenForTheReference` writes the prompts exactly as the vision route builds them. |
| [`compare_ovb_reference.py`](../../tests/python-reference/compare_ovb_reference.py) | Relative RMS per stage, per-step latents and velocities, decoded-image differences, and the release's own decoders on both pictures (mask IoU, depth, normals), with `OvbDecoder` checked against them. With `--gate-lanes`, `--max-final-relrms` and `--min-decode-psnr` it exits 1 when a bound fails. |

The 4B ran on this PC's RTX 3060 12 GB only; it was **not** run on the 4090. The 9B was not run anywhere (section below).

## Inputs (as used for the 3060 run)

| Input | Source | sha256 |
|---|---|---|
| OVB 4B transformer, shard 1 of 2 (fp32) | `FunAILab/Open-Vision-Banana` @ `558ea8abe9818b2f72932f6a828cc28e58ccbc6b`, `final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer/diffusion_pytorch_model-00001-of-00002.safetensors` | `e0eb9850ca1be16a9e48f5d00dd5309c4d024c7592f56d61c33efdeb6a74a0a0` |
| shard 2 of 2 | same folder, `-00002-of-00002` | `4f55e02ea4862375e4250205ba9d83a0fb035f83475a7467f80ce9baa36c5e72` |
| `config.json` / `…safetensors.index.json` | same folder | `391fe4f48ffff46b0ed08b003490dd89de0d8381fa1152c2eeaab730e79d8e5d` / `d7fd9ef8cfa0b60d804f043f0660c21e23c7d8787f7301c45d804f88479fc6c1` |
| diffusers base components (text encoder, tokenizer, VAE, scheduler) | `black-forest-labs/FLUX.2-klein-base-4B` @ `a3b4f4849157f664bdbc776fd7453c2783562f4d` (ungated): every file except `transformer/diffusion_pytorch_model.safetensors` and `flux-2-klein-base-4b.safetensors` | as published at that revision |
| Engine text encoder `text_encoders/qwen_3_4b.safetensors` | `Comfy-Org/z_image_turbo`, `split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors` (`SideModels.Qwen3_4B`) | `72450b19758172c5a7273cf7de729d1c17e7f434a104a00167624cba94f68f15` |
| Engine VAE `VAE/Flux/flux2-vae.safetensors` | `Comfy-Org/flux2-dev`, `split_files/vae/flux2-vae.safetensors` (`SideModels.Flux2Vae`) | `d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5` |
| COCO val2017 `000000032887.jpg` | COCO val2017 | `f85c17ab33d54631410d6335a5eaa1de780904b777f1da15f9c06ce6e61d3520` |
| `000000065350.png` | the PNG in `E:/Datasets/coco2017/images_png` (COCO val2017 `000000065350.jpg`, 640×427) | `27ee202cf8526e9ab7d4d1332bcdb55e5b21cc45c1304bfe8314dc68f5b714eb` |
| Release checkout for its decoders | `https://github.com/OpenVisionBanana/OpenVisionBanana` @ `d457d3f7fe3a871d757956167ed552a1b4762ad8` | git revision |

The prompts and the saved dumps (bf16 references, the fp32 floor, the text floor and the 65350 reference) are listed with their
sha256 in `E:\Datasets\ovb-parity\SHA256SUMS.txt` on the 3060 PC. Whether diffusers reproduces them bit for bit on a rerun was not
checked.

## Environment and variables

The reference venv uses the release's own pins (OpenVisionBanana `requirements.txt` @ d457d3f), plus numpy and pillow as
installed. Python 3.12. A second venv with torch 2.15.0+cu132, torchvision 0.29.2+cu132, diffusers 0.43.0 and transformers
5.25.0 gives bit-identical fp32 text features and ran 16% faster per step on the 3060; time both and compare the engine with the
faster one.

| Variable | Meaning | 3060 run |
|---|---|---|
| `VENV` | the reference venv | `E:/venvs/ovb-release` (`E:/venvs/ovb-ref` for the newer pins) |
| `OVB_SRC` | the release checkout above | `E:/Models/hf/OpenVisionBanana-src` |
| `BASE` | the diffusers base components | `E:/Models/hf/FLUX.2-klein-base-4B` |
| `DIT` | the OVB transformer folder | `E:/Models/HartsyInference/Stable-Diffusion/OpenVisionBanana/OVB-4B-zeroshot` |
| `MODELS_ROOT` | the engine's models root (side models: encoder and VAE) | `C:/Users/AI Overlord/Desktop/Projects/HartsyInference/Models` (a junction to `E:/Models/HartsyInference`) |
| `ROOT` | output root for dumps and scores | `E:/Datasets/ovb-parity` |
| `PROMPTS` | `$ROOT/prompts` | |
| `IMG` | the photo | `E:/Datasets/coco2017/jpg/000000032887.jpg` |

```bash
# Windows, Git Bash (venv executables live in Scripts/). On Linux use bin/python.
py -3.12 -m venv $VENV
$VENV/Scripts/python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
$VENV/Scripts/python.exe -m pip install diffusers==0.39.0 transformers==4.57.6 accelerate==1.14.0 tokenizers==0.22.2 \
  safetensors==0.8.0 numpy==2.5.4 pillow==13.0.0
git clone https://github.com/OpenVisionBanana/OpenVisionBanana $OVB_SRC && git -C $OVB_SRC checkout d457d3f7fe3a871d757956167ed552a1b4762ad8
```

## 4B on a 12 GB card (the 3060 run, as run on Windows in Git Bash)

diffusers needs model offload here. The bf16 text encoder (8.0 GB) and DiT (7.75 GB) do not fit together: `--offload none`
only runs by spilling into Windows shared memory, and three steps did not finish in 10 minutes. On the shared PC each GPU
step ran under the GPU lock (`mkdir …/.claude/gpu-lock.d`). It was preceded by an `nvidia-smi` free check (under 3.5 GB used)
and a host-RAM check.

```bash
PY=$VENV/Scripts/python.exe; T=tests/HartsyInference.Diffusion.Tests/HartsyInference.Diffusion.Tests.csproj
# 1. The prompts as the engine builds them (CPU).
OVB_PARITY_PROMPTS_OUT="$(cygpath -w $PROMPTS)" CUDA_VISIBLE_DEVICES=-1 dotnet test $T -c Release \
  --filter "FullyQualifiedName~TheEnginePromptsAreWrittenForTheReference"
TASKS="--task segment=$PROMPTS/segment.txt --task depth=$PROMPTS/depth.txt --task normal=$PROMPTS/normal.txt"
# 2. diffusers bf16, the release's settings, three warm timed runs of the segment task.
$PY -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/bf16 --offload model --timed-runs 3
# 3. The engine on the same inputs: all four lanes, the assertions, three timed runs (GPU lane; skipped, not passed,
#    when a variable is unset; HARTSY_REQUIRE_REAL_WEIGHTS=1 makes a missing input fail).
OVB_PARITY_DIT="$(cygpath -w $DIT)\\diffusion_pytorch_model.safetensors.index.json" OVB_PARITY_REF="$(cygpath -w $ROOT/bf16)\\index.json" \
OVB_PARITY_MODELS_ROOT="$(cygpath -w "$MODELS_ROOT")" OVB_PARITY_TIMED_RUNS=3 \
  dotnet test $T -c Release --no-build --filter "FullyQualifiedName~TheEngineStagesAreWrittenBesideTheDiffusersReference" \
  --logger "console;verbosity=detailed"
# 3b. The same with every timed run missing the prompt cache, as diffusers' always does (the cold-cache speed figure).
OVB_PARITY_COLD_ENCODE=1 …same command as step 3…
# 4. The fp32 floor: the same DiT loop on the bf16 run's inputs (group offload; about 16 GB of host RAM), and the fp32 text
#    encoder on the CPU (about 16 GB of host RAM).
$PY -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/fp32-release --dtype fp32 --offload group --inputs-from $ROOT/bf16
$PY -u tests/python-reference/dump_ovb_reference.py --base $BASE --text-floor $TASKS --out $ROOT/fp32-release
# 5. Score, and gate the lanes that must match (exit 1 on a failed bound).
$PY tests/python-reference/compare_ovb_reference.py --ref $ROOT/bf16 --floor $ROOT/fp32-release \
  --legend $PROMPTS/segment_legend.json --vae $MODELS_ROOT/VAE/Flux/flux2-vae.safetensors --release $OVB_SRC \
  --gate-lanes dit,pad --max-final-relrms 0.10 --min-decode-psnr 45
```

`--vae` is the engine's VAE file, not the diffusers one. The scorer undoes the engine's per-step un-normalize with the engine's
own BatchNorm stats, which are F32 there and bf16 in the diffusers repo (up to 0.36% apart). The test turns side-model
downloads off. For the engine's whole-card peak, run an `nvidia-smi` sampler beside step 3: the harness writes wall-clock stage
marks to `engine_timings.json` so the trace can be split by stage. The dumper records diffusers' own peaks (nvidia-smi and
torch).

## Bounds the test and the gate enforce

| Check | Bound | Measured on the 3060 (000000032887 segment / depth / normal; 000000065350 segment) |
|---|---|---|
| Token ids, cond and uncond | equal | equal |
| dit lane final latent vs diffusers bf16 (relRMS) | ≤ 0.10 | 0.022 / 0.033 / 0.035; 0.063 (diffusers' own bf16 is 0.022–0.035 from fp32) |
| pad lane final latent | ≤ 0.10 | 0.022 / 0.041 / 0.058; 0.042 |
| engine lane final latent (`TheEngineLaneReachesThePadLane`) | ≤ 0.16 segment, 0.15 depth, 0.21 normal | 0.038 / 0.118 / 0.170; 0.131 with the padding rows at their own index (0.25 / 0.55 / 0.66; 0.44 with all of them at position 1, which misses every bound) |
| decode lane PSNR vs diffusers' image | ≥ 45 dB | 61.4 / 53.7 / 50.2; 58.9 |

The C# test computes the latent distance in its own layout: un-normalized with the engine's stats, then unpacked. The scorer
works in diffusers' packed, normalized space. The two agree within 2% of each other: dit 0.0218 against 0.0222, engine
0.251 against 0.254 (segment).

## Speed: compare like with like

diffusers re-encodes the prompt on every call; its bf16 encoder stays in process RAM and model offload moves it on and off
the card. The engine caches prompt features per slot. So the engine's step-3 timed runs (same prompt) hit that cache, and step
3b's (`OVB_PARITY_COLD_ENCODE=1`) miss it as diffusers always does. Report both:

| Engine figure (segment, 000000032887, 3060) | Per run |
|---|---|
| Prompt cache hit (repeated prompt), step 3 | 57.1 / 56.6 / 58.0 s (text 0.0 s) |
| Prompt cache miss, step 3b | 104.3 / 99.1 / 103.2 s (text 48.0 / 43.2 / 46.6 s for the two encodes) |
| One cache-miss encode with the encoder file in the page cache (earlier runs) | 1.3–1.5 s |
| diffusers 0.43 / torch 2.15, and 0.39 / torch 2.11 | 63.7 s and 71.8 s (text 2.5 s and 2.0 s) |

The engine's encoder (5.6 GB fp8) is uploaded from its file mapping each time a cache miss reloads it. Why a miss cost about
22 s in step 3b, where a miss right after another took 1.5 s in earlier runs, is not established: step 3b ran with 29 GB of
host RAM free, so the earlier statement here that another agent's 25 GB process evicted the file was wrong (that process
started after the run). The cold-encode work measures the file bytes read per miss to settle it. Steady s/step is unaffected:
1.87–2.05 s for the engine across runs, 1.96 and 2.34 s for diffusers.

## 9B on a 24 GB card

Not run. The same steps with these changes:

- **Base components.** `black-forest-labs/FLUX.2-klein-base-9B` is **gated** (FLUX Non-Commercial licence). It needs an HF
  account that has accepted the licence on the GPU box; do not substitute files without saying so. It holds the Qwen3-8B text
  encoder (bf16, about 16 GB), the tokenizer, the scheduler config and the VAE.
- **Transformer.** `DIT=/models/OpenVisionBanana/OVB-9B-zeroshot/transformer`: 4 fp32 shards, 36.3 GB, from checkpoint
  `final_models/9B/zeroshot/checkpoint-coco86750-w25` at the same repo revision. Loading it at bf16 needs about 20 GB of host
  RAM.
- **diffusers memory.** Use model offload: the bf16 DiT (about 18 GB) and the encoder (about 16 GB) do not fit 24 GB together.
  Record whether `--offload none` fails (it should) and use `--offload model`, as the release README does.
- **Engine.** Set `OVB_PARITY_VARIANT=open-vision-banana-9b` and `OVB_PARITY_DIT=$DIT/diffusion_pytorch_model.safetensors.index.json`.
  - The engine's 9B side model is the FP8 Qwen3-8B, `text_encoders/Qwen3-8B-FP8/` (two shards from
    `nvidia/Qwen3-8B-FP8`). With only `text_encoders/qwen_3_8b.safetensors` (Comfy-Org fp4-mixed) under the models root it
    loads that file and logs a warning. `numerics.flux2Qwen8bEncoder` names the build (`fp8`, `fp8-l6bf16` or `fp4mixed`):
    set it for every 9B run and record it. The load logs `[SideModel] Qwen3-8B text encoder: build '…'` with the reason.
  - The 9B DiT is about 18 GB at F16 and `Flux2EditPipeline` preloads it whole. On 24 GB it needs the block-streaming work
    for FLUX.2, or must be shown to fit; the harness logs the engine's `[VRAM]` lines.
- **Bounds.** The 4B bounds are not established for the 9B: read the numbers first and set the 9B's own.
- **Floor.** fp32 group offload of the 9B needs about 37 GB of host RAM, and the text floor (Qwen3-8B fp32 on the CPU) about
  33 GB. Skip either if the box cannot hold it, and say so.

```bash
BASE=/models/hf/FLUX.2-klein-base-9B; DIT=/models/OpenVisionBanana/OVB-9B-zeroshot/transformer; ROOT=/data/ovb-parity-9b
$PY -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/bf16 --offload model --timed-runs 3
OVB_PARITY_VARIANT=open-vision-banana-9b OVB_PARITY_DIT=$DIT/diffusion_pytorch_model.safetensors.index.json \
OVB_PARITY_REF=$ROOT/bf16/index.json OVB_PARITY_MODELS_ROOT=$MODELS_ROOT OVB_PARITY_TIMED_RUNS=3 \
  dotnet test $T -c Release --no-build \
  --filter "FullyQualifiedName~TheEngineStagesAreWrittenBesideTheDiffusersReference" --logger "console;verbosity=detailed"
$PY -u tests/python-reference/dump_ovb_reference.py --base $BASE --transformer $DIT --image $IMG $TASKS \
  --out $ROOT/fp32 --dtype fp32 --offload group --inputs-from $ROOT/bf16
$PY tests/python-reference/compare_ovb_reference.py --ref $ROOT/bf16 --floor $ROOT/fp32 \
  --legend $PROMPTS/segment_legend.json --vae $MODELS_ROOT/VAE/Flux/flux2-vae.safetensors --release $OVB_SRC
```

## Text-encoder diagnostics

These tools isolate the prompt encoder from the rest of the pipeline. All run on the CPU; the engine test also has a CUDA fact.

1. `compare_text_encoder_weights.py`: per-weight error of a quantized Qwen3 file against the bf16 weights.
2. `dump_klein_text_taps.py`: diffusers' features at every layer.
3. `OvbTextEncoderTapTests`: the engine's features at every layer.
4. `compare_ovb_text_taps.py`: the per-layer score.

`fetch_safetensors_subset.py` fetches a few layers of a remote checkpoint so (1) can check a candidate without downloading it.
`compare_checkpoint_identity.py` checks that two shard folders hold the same weights bit for bit.

The Klein 9B text encoder is bit-identical to `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218` (Apache-2.0,
ungated), as step 0 checks. Either folder serves as the bf16 reference. The runs below used the ungated
`Runware/BFL-FLUX.2-klein-base-9B` repack of BFL's `text_encoder`.

The padding rows these tools score describe the edit path (`Flux2EditPipeline`: Open Vision Banana and Iris-Z), whose DiT
reads all 512 prompt rows. The FLUX.2 text-to-image pipeline is not measured here.

| Variable | Meaning | Run |
|---|---|---|
| `TE` | the bf16 encoder shard folder (`model.safetensors.index.json`) | `E:/Models/hf/Runware-BFL-FLUX.2-klein-base-9B/text_encoder` |
| `QWEN` | the official `Qwen/Qwen3-8B` folder at the revision above | `E:/Models/hf/Qwen3-8B` |
| `TOK` | the Qwen3 tokenizer folder (the same for 4B and 8B) | `E:/Models/hf/FLUX.2-klein-base-4B/tokenizer` |
| `OUT` | output folder | `E:/Datasets/ovb-parity/text9b` |

`PY`, `T`, `MODELS_ROOT` and `PROMPTS` are as in the 4B steps above.

```bash
# 0. The Klein 9B encoder against the official Qwen3-8B: every tensor bit for bit (reads about 33 GB), the config keys, the
#    tokenizer files. Exit status 1 when a tensor differs.
$PY tests/python-reference/compare_checkpoint_identity.py --a $QWEN --b $TE --tokenizer-a $QWEN --tokenizer-b $TOK
# 1. Weight error of the fp4-mixed 9B encoder (Comfy: NVFP4 and FP8; `numerics.flux2Qwen8bEncoder=fp4mixed`) on layers 0, 9
#    and 27; a few GB of RAM.
$PY tests/python-reference/compare_text_encoder_weights.py --quantized $MODELS_ROOT/text_encoders/qwen_3_8b.safetensors \
  --bf16 $TE --layers 0,9,27
# 1b. Remote candidates without downloading them: layers 0, 9 and 27 of each, fetched by byte range at a pinned commit, then
#     checked. fetch_safetensors_subset.py creates the output folder.
C=$OUT/candidates
$PY tests/python-reference/fetch_safetensors_subset.py --repo nvidia/Qwen3-8B-FP8 \
  --rev 2cebc4c89e25abc17668c81b01dceaf3d8b914d5 --layers 0,9,27 --out $C/nvidia_fp8_tensor.safetensors
$PY tests/python-reference/fetch_safetensors_subset.py --repo Qwen/Qwen3-8B-FP8 \
  --rev 220b46e3b2180893580a4454f21f22d3ebb187d3 --layers 0,9,27 --out $C/qwen_fp8_block.safetensors
$PY tests/python-reference/fetch_safetensors_subset.py --repo RedHatAI/Qwen3-8B-FP8-dynamic \
  --rev 05233ce1e0565b5fdc9cfa000ab840152ed30c70 --layers 0,9,27 --out $C/redhat_fp8_channel.safetensors
$PY tests/python-reference/fetch_safetensors_subset.py --repo Comfy-Org/Flux-2-Klein-9B \
  --rev 1138ce884c8e977cdacacbe779784fec4426bb3f --file split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors \
  --layers 0,9,27 --out $C/comfy_fp8mixed.safetensors
$PY tests/python-reference/fetch_safetensors_subset.py --repo Comfy-Org/Flux-2-Klein-9B \
  --rev 1138ce884c8e977cdacacbe779784fec4426bb3f --file split_files/text_encoders/qwen_3_8b.safetensors \
  --layers 0,9,27 --out $C/comfy_bf16.safetensors
for n in nvidia_fp8_tensor qwen_fp8_block redhat_fp8_channel comfy_fp8mixed comfy_bf16; do
  $PY tests/python-reference/compare_text_encoder_weights.py --quantized $C/$n.safetensors --bf16 $TE --layers 0,9,27
done
# 1c. What the engine's own Fp8Scaled converter (per-tensor absmax/448) would lose, on the bf16 candidate from 1b.
$PY tests/python-reference/compare_text_encoder_weights.py --quantized $C/comfy_bf16.safetensors \
  --bf16 $TE --layers 0,9,27 --simulate-fp8-scaled
# 2. diffusers' features at layers 1-35 for the segment prompt and the empty prompt. --max-cpu-gib caps resident RAM with
#    accelerate disk offload (about 6 GB resident; 5-6 min per prompt for the 8B in bf16). --compute fp32 is the floor.
$PY tests/python-reference/dump_klein_text_taps.py --encoder $TE --tokenizer $TOK --prompt-file $PROMPTS/segment.txt \
  --compute bf16 --out $OUT/py_bf16.safetensors --max-cpu-gib 6 --offload-folder $OUT/offload
$PY tests/python-reference/dump_klein_text_taps.py --encoder $TE --tokenizer $TOK --prompt-file $PROMPTS/segment.txt \
  --compute fp32 --out $OUT/py_fp32.safetensors --max-cpu-gib 6 --offload-folder $OUT/offload32
# 3. The engine's features at layers 1-35 (about 10 min for the 8B on the CPU). OVB_TEXT_SIZE: 4b or 9b. OVB_TEXT_ENCODER: a
#    file or a transformers shard folder. OVB_TEXT_LANE: shipped (the recipe's options), nvfp4-f16 (NVFP4 unpacked to F16, not
#    FP8) or f16 (every weight dequantized to F16). OVB_TEXT_REF makes the token ids equal diffusers'. ...OnCuda runs the card.
CUDA_VISIBLE_DEVICES=-1 OVB_TEXT_ENCODER=$MODELS_ROOT/text_encoders/qwen_3_8b.safetensors OVB_TEXT_PROMPT=$PROMPTS/segment.txt \
OVB_TEXT_OUT=$OUT/engine_shipped.safetensors OVB_TEXT_SIZE=9b OVB_TEXT_LANE=shipped OVB_TEXT_REF=$OUT/py_bf16.safetensors \
  dotnet test $T -c Release --no-build --filter "FullyQualifiedName~TheEncoderFeaturesAreWrittenAtEveryLayerOnCpu"
# 4. Score each engine lane per tap: real, content (the first three template rows left out) and padding rows.
#    --all-layers prints every layer, to bisect where a lane leaves the floor; --hidden 2560 for the 4B.
$PY tests/python-reference/compare_ovb_text_taps.py --ref-bf16 $OUT/py_bf16.safetensors --ref-fp32 $OUT/py_fp32.safetensors \
  --engine shipped=$OUT/engine_shipped.safetensors --hidden 4096
```

## Reading the numbers

- **Against bf16 and fp32.** Text, reference and image rows give a relative RMS against diffusers bf16 and, with the floor,
  against fp32. The engine matches when its distance to fp32 is about diffusers' own bf16 distance (`*_vs_fp32` against
  `bf16_vs_fp32`).
- **Prompt features: read the content rows.** Qwen3 puts massive activations (|x| about 2e4 against an RMS of about 30) on
  the first three template rows, the chat template's user header, so a relative RMS over every real row ("valid") measures those three rows.
  "content" leaves them out. On the 4B segment prompt the engine's fp8 encoder is 1.5e-3 to 4.5e-3 from fp32 flat at taps 9 / 18
  / 27, but 3.7e-2 / 4.8e-2 / 4.1e-2 on the content rows, against bf16's 0.9e-2 / 1.4e-2 / 1.2e-2: three to four times the bf16
  floor, not inside it. The loss is in the encoder file's FP8 weights (2.65% from bf16 per weight,
  `compare_text_encoder_weights.py`).
- **The fp32 floor's conditioning.** The floor runs on diffusers' prompt features and reference tokens. So the engine and pad
  lanes' fp32 numbers include their own text-feature differences; only the dit lane is a like-for-like precision comparison.
- **Step 0 of the dit lane.** Both sides have identical inputs there, so `v_dit_vs_bf16` and `v_dit_vs_fp32` at step 0 are a
  single real-weight forward comparison. Later steps also carry each side's trajectory, which drifts under CFG 3.5.
- **The decode lane** is diffusers' final latent through the engine's un-normalize and VAE decoder, against diffusers' image.
  It includes the BatchNorm-stats difference (engine F32, diffusers bf16), so it is not the decoder alone.
- **Engine velocities** are derived with diffusers' saved sigmas. That assumes the engine steps the same schedule, which
  `Flux2EditParityTests` checks.
- **Tolerances.** Do not change a tolerance to make a row pass; bisect the first stage whose `*_vs_fp32` clearly exceeds
  `bf16_vs_fp32`.

## The lanes, and checking an engine fix

One run of step 3 writes every lane into `engine.safetensors` and asserts the dit and pad lanes; step 5 scores all of them.

| Lane | Prompt features | Reference tokens | Answers |
|---|---|---|---|
| `engine` | the engine's own | the engine's own | the engine as shipped |
| `pad` | the engine's for the real tokens, diffusers' for the padding rows | the engine's own | the engine with diffusers' padding rows |
| `dit` | diffusers' | diffusers' | the denoise loop and the decode alone |
| decode | — | — | diffusers' final latent through the engine's un-normalize and VAE decoder |

To check a change to the text encoder:
1. Rebuild the test project.
2. Repeat step 3 against the existing reference dumps (`$ROOT/bf16`, and `$ROOT/img65350` for the second image). No Python
   rerun is needed: the reference does not depend on the engine.
3. Run `TheEngineLaneReachesThePadLane` (CPU; it reads the `engine.safetensors` step 3 wrote, and needs `OVB_PARITY_REF` and
   `OVB_PARITY_MODELS_ROOT`).
4. Score with `--gate-lanes pad,dit`. The scorer has one `--max-final-relrms` for every gated lane, so the engine lane's
   per-task bounds are the C# fact's.

A change that makes the padding rows match diffusers' moves the `engine` lane toward the `pad` lane. The 3060 values for COCO
`000000032887`, with every padding row at rotary position 1 (before the padding fix) and with each at its own index:

| Metric | `engine`, position 1 | `engine`, own index | `pad` | `dit` |
|---|---|---|---|---|
| Prompt features, padding rows (segment cond), relRMS vs diffusers bf16 | 0.95 | 0.42 | 0 (diffusers' rows) | 0 (diffusers' rows) |
| Prompt features, padding rows, relRMS vs fp32 | 0.95 | 0.40 | 0.16 (diffusers' bf16 floor) | 0.16 (diffusers' bf16 floor) |
| Step-0 velocity, relRMS vs fp32 (segment / depth / normal) | 0.48 / 0.55 / 0.54 | 0.031 / 0.044 / 0.065 | 7.2e-3 / 1.1e-2 / 1.5e-2 | 1.5e-3 / 1.9e-3 / 2.3e-3 |
| Final latent, relRMS vs fp32 | 0.25 / 0.55 / 0.66 | 0.034 / 0.119 / 0.170 | 1.5e-2 / 3.4e-2 / 5.2e-2 | 3.2e-3 / 4.7e-3 / 6.7e-3 |
| Person IoU vs diffusers bf16 / vs fp32 | 0.946 / 0.946 | 0.994 / 0.994 | 0.998 / 0.998 | 0.997 / 1.000 |
| Depth MAE vs diffusers bf16 / vs fp32 | 0.085 / 0.085 | 0.0056 / 0.0058 | 0.0023 / 0.0019 | 0.0014 / 0.0003 |
| Normals, mean angle vs diffusers bf16 / vs fp32 | 22.0° / 21.9° | 6.6° / 6.6° | 2.2° / 1.8° | 1.6° / 0.34° |

For scale, diffusers' own bf16 against fp32 gives person IoU 0.997, depth MAE 0.0014 and normals 1.5°.

The `engine` lane does not reach the `pad` lane, for two reasons that both sit in the padding rows (the DiT reads them, and
they amplify small encoder differences):

- **The engine's encoder file is fp8-mixed.** Per row it is about 4x diffusers' bf16 error against fp32 on every row; on the
  padding rows that is 0.24–0.40. With diffusers' own bf16 encoder weights (the two `text_encoder` shards merged into one
  file under another `OVB_PARITY_MODELS_ROOT`) the same engine gives padding rows 0.02–0.04 from fp32, final latents
  0.032 / 0.081 / 0.120 from the bf16 dump, person IoU 0.995, depth MAE 0.0030 and normals 4.9°.
- **The bf16 dump's own padding rows are 0.04–0.16 from fp32.** diffusers' bf16 DiT given the fp32 text features
  (`--inputs-from` a copy of the dump whose `cond` and `uncond` are `text_fp32.safetensors`) lands 0.034 / 0.080 / 0.123 from
  the bf16 dump. Against that fp32-text dump the engine is 0.041 / 0.118 / 0.169 with the fp8-mixed file and
  0.030 / 0.057 / 0.089 with the bf16 weights.

So a bound of 0.10 against the bf16 dump is not a test of the engine's text path on its own: the normal task misses it with
exact text features. The engine lane therefore has its own bounds, set from the own-index measurements above: 0.16
(segment), 0.15 (depth) and 0.21 (normal). They catch a wrong padding convention and leave room for encoder precision and
the reference's noise; they are not a claim that the engine lane equals the pad lane.

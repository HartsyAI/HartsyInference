# LongCat pipeline reference

Use the [DiT fixture](../longcat_dit/) and its pinned LongCat checkout in the CPU reference environment.
Set `/src` to the complete upstream tree and `/b1/ckpt` to the tiny checkpoint.
Run Python here and .NET from the repository root. Share absolute dump paths between them.

```bash
python dump_longcat_pipeline.py --repo /src --ckpt /b1/ckpt --out /out/longcat_pipeline_reference_tensors
HARTSY_LONGCAT_PIPELINE_DIR=/out/longcat_pipeline_reference_tensors dotnet test tests/HartsyInference.Diffusion.Tests \
  --filter FullyQualifiedName~LongCatPipelineParityTests
```

Compare schedules, velocities, stepped and final latents at relRMS 1e-5 in `pipeline-parity-report.txt`.
T2V, distillation, I2V, continuation and two segments exercise the reference pipeline with SDPA, fixed embeddings
and queued latents. Shift 3 is a fixture choice. VAE, umT5, pixel round trips and shipped shift remain outside scope.

Use cached continuation. It scales CFG on noisy frames only. The no-cache reference includes conditioning rows
then discards those predictions, producing final relRMS 1.2 on the tiny model.

## Refinement dump

The CPU stand-in uses upstream 4×4×4 blocking, top-k and SDPA. It checks latent refinement with and without
image conditioning. Pixel preparation and VAE are excluded.

```bash
TORCHDYNAMO_DISABLE=1 python dump_longcat_refine.py --repo /src --ckpt /b1/ckpt --out /out/longcat_refine_reference_tensors
HARTSY_LONGCAT_REFINE_ATTENTION=stand-in HARTSY_LONGCAT_REFINE_DIR=/out/longcat_refine_reference_tensors \
  dotnet test tests/HartsyInference.Diffusion.Tests --filter FullyQualifiedName~LongCatRefinementParityTests
```

For the kernel reference append `--triton`, set `TRITON_F32_DEFAULT=ieee` and omit the stand-in selector.
Requires CUDA, Triton, C compiler, Torch, einops, safetensors, tqdm, Pillow and regex. DiT stays on CPU.

## Real-weight runner

[run_base_reference.py](run_base_reference.py) frees umT5 before DiT offload, uses SDPA and records deviations,
latents, PNGs and `report.json`. Use Torch 2.6.0, Transformers 4.41.0, diffusers 0.35.1,
accelerate 1.6.0, einops, ftfy and loguru. Replay the same noise.

`hartsy video "<prompt>" -m longcat-video -n "<negative prompt>" --seed 1234 --set diagnostics.longcatNoiseNpy=<out>/noise.npy`.

`make_tiny_base_checkpoint.py` checks the runner with random weights (`--lora-dim 4` for distilled).

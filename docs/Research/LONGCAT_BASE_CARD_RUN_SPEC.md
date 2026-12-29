# LongCat base timing checks

Use [LongCat measurements](../Checklists/Parity/LongCat.md) for prior runs. The 735 s
load came from a 480×272, 17-frame Swarm run. Keep it separate from the reported
217 s/step figure under investigation. Host copies shipped in `469036af4` (#1494).
This protocol does not authorize a GPU run or a download.

## Controls

Use an approved idle card with fresh PTX. Record engine SHA, GPU, driver, host RAM,
commands, knobs and actual placement. Limit host memory with
`systemd-run --user --scope -p MemoryMax=48G`. Start with the local 54.3 GB F32
checkpoint. Keep prompt, 832×480, 93 frames and seed 1234 fixed. Alternate arms
at least twice each. Save latents, wall times and peak memory.

## Comparisons

1. Run two steps with defaults. Record the selected attention path. For an F32 tile
   comparison set `numerics.longcatAttentionF16=false` on both arms, then compare
   `numerics.tileFromDevice=false` and `true`. Report output differences. The tiled
   F32 path may be absent under the CUDA F16 default.
2. Attempt 50 steps only if the projected total including load fits 7,800 s.
3. With a local **mapped BF16** release, compare `vram.streamHostCopyMb=0` against
   a budget covering all streamed blocks, two steps per arm. Require bit-identical
   latents. Check the effective cap in the VRAM log. `LongCatRecipeSupport.KeepStreamedBlocksInRam`
   can raise it even from zero, reserving 6 GiB for the host. Equal effective caps
   give no comparison. F32 converted by `HoldDenseAsBf16` uses owned storage.

## Measurements

- Record checkpoint open, conversion, weight policy, DiT, VAE, UMT5, side-model
  acquisition and first forward separately. Sample working set and committed bytes
  at load, step one and exit.
- For tiled attention record sequence lengths, heads, free and total VRAM, `Br` and
  `ceil(sq / Br)` per call. Compare attention time and total calls per step.
- For streamed blocks split `CudaStreamingWeightCache` waits, host copies and H2D
  enqueue time. Record bytes per step. Keep scratch instrumentation off the release
  branch and distinguish measurements from inferred bottlenecks.

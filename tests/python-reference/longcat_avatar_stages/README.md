# LongCat-Video-Avatar 1.6: per-stage comparison on released weights (CPU)

The engine's step-0 DiT forward on a two-block cut of the released 1.6 INT8 release, against the pinned reference
(meituan-longcat/LongCat-Video @ `58eb336`) on the same cut and inputs, stage by stage. Both sides run on the CPU. The reference's
GPU BF16 arithmetic is replaced by stand-ins (`reference_stages.py` docstring), and a second reference run in F64 gives the rounding floor.

Needs: the release files `base_model_int8/` (all four shards and the index), `loraA/` and `loraB/` from
`meituan-longcat/LongCat-Video-Avatar-1.6` @ `acfc628244201fc53fb6fe8a8903c5bac9bdf68f` (sha256 pinned in the engine's ModelCatalog), a checkout of
the reference at `58eb336`, and torch 2.6.0 (CPU) with safetensors, numpy, einops and diffusers.

Steps, in one work folder `W`:

1. `python make_depth2.py <release root> W/release-depth2` writes the two-block cut, with its LoRAs.
2. `python instrument.py <reference root> W/reference-src` copies the reference and adds the stage hooks. It asserts the pinned line text.
3. `python reference_stages.py W/reference-src W/release-depth2 W W/progress.log` saves the inputs (`W/inputs/`, seed 1234) and the reference
   stages (`W/reference/`). Run it again with `HARTSY_LONGCAT_STAGE_FLOOR=1` to get the F64 floor (`W/reference-f64/`).
4. The engine side: `HARTSY_LONGCAT_STAGE_INPUTS=W/inputs/inputs.json dotnet test tests/HartsyInference.Diffusion.Tests -c Release --filter
   FullyQualifiedName~LongCatReleasedStageDumpTests` writes `W/engine-off/` and `W/engine-on/` (`numerics.longcatBf16Residual`). Set
   `CUDA_VISIBLE_DEVICES=-1`. It takes about 8 min and 6 GB of host memory per arm.
5. `python compare_stages.py W` writes `W/stage-table.md`: the relative RMS per stage for each arm, and the floor.

`HARTSY_LONGCAT_STAGE_NO_LORA=1`, on both sides, is the lane with neither LoRA enabled. Results: PARITY_VERIFICATION.md, row
"LongCat-Video-Avatar 1.6 per-stage on released weights".

# LongCat Avatar 1.6 released-weight stage check

Compare step 0 on a two-block INT8 cut against `meituan-longcat/LongCat-Video` at `58eb336`.
CPU arithmetic substitutes for GPU BF16. Measure the F64 rounding floor separately.
Use all four `base_model_int8/` shards, index and `loraA/` and `loraB/` from
`meituan-longcat/LongCat-Video-Avatar-1.6` at `acfc628244201fc53fb6fe8a8903c5bac9bdf68f`.
Install CPU Torch 2.6.0, safetensors, NumPy, einops and diffusers.

Use one absolute working directory `W` throughout. Run Python here and .NET from the repository root.

1. `python make_depth2.py <release root> W/release-depth2` writes the two-block cut, with its LoRAs.
2. `python instrument.py <reference root> W/reference-src` copies the reference and adds the stage hooks. It asserts the pinned line text.
3. `python reference_stages.py W/reference-src W/release-depth2 W W/progress.log` saves the inputs (`W/inputs/`, seed 1234) and the reference
   stages (`W/reference/`). Run it again with `HARTSY_LONGCAT_STAGE_FLOOR=1` to get the F64 floor (`W/reference-f64/`).
4. Set `CUDA_VISIBLE_DEVICES=-1` and `HARTSY_LONGCAT_STAGE_INPUTS=W/inputs/inputs.json`.
   Run `dotnet test tests/HartsyInference.Diffusion.Tests -c Release --filter FullyQualifiedName~LongCatReleasedStageDumpTests`.
   `HARTSY_LONGCAT_STAGE_KNOBS` defaults to `off,on` for `numerics.longcatBf16Residual`.
5. `python compare_stages.py W` writes relative RMS per stage and the floor to `W/stage-table.md`.

Set `HARTSY_LONGCAT_STAGE_NO_LORA=1` on both sides for the no-LoRA control.

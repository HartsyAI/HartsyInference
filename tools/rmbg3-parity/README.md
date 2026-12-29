# RMBG 3.0 parity tools

Compare with diffusers `BriaFibo2Pipeline` at `98dfc1aa4146e0d8bcbdb2d00ff68e698ce3304c`. See [evaluation](../../docs/Research/RMBG3_EVALUATION.md) for photos, criteria and results.

## CPU fixture

Run from the repository root. This rewrites the tracked preprocessing fixture and saves pixels under the mounted scratch directory. It needs no model weights.

```powershell
docker build -f tools/rmbg3-parity/Dockerfile.ref -t hartsy-ref:rmbg3 tools/rmbg3-parity
docker run --rm -v "${PWD}:/wt" -v "<scratch>:/out" -e HF_HOME=/out/hf hartsy-ref:rmbg3 python -I /wt/tools/rmbg3-parity/prep_reference.py --out /out --fixture /wt/tests/HartsyInference.Engine.Tests/Fixtures/rmbg3_prep_diffusers.json
```

## GPU reference

Use the public Comfy repack. The comparison establishes no equivalence with the gated original. The CPU converter splits fused projections, checks zero SwiGLU padding before trimming and validates 8,127,342,213 parameters against the transformer config (`ml-resources/RMBG-3.0`, `e7c78ea`).

Mount `<out>/transformer` as `<converted>`, the BF16 `black-forest-labs/FLUX.2-klein-4B` VAE as `<vae folder>` and supply the Qwen3-VL-4B-Instruct processor cache. The scheduler uses `ml-resources/Fibo-2.0-edit-turbo` at `fce030b`. [Version and tensor checks](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/rmbg3-parity/README.md#L29-L40).

```powershell
docker build -f tools/rmbg3-parity/Dockerfile.gpu -t hartsy-ref:rmbg3-gpu tools/rmbg3-parity
docker run --rm -v "${PWD}:/wt:ro" -v "<RMBG3 staging folder>:/models:ro" -v "<out>:/out" hartsy-ref:rmbg3 python -I /wt/tools/rmbg3-parity/convert_comfy_to_diffusers.py --comfy /models/diffusion_models/rmbg3_bf16.safetensors --config /wt/tools/rmbg3-parity/transformer_config.json --out /out/transformer
docker run --rm --gpus all -v "${PWD}:/wt:ro" -v "<RMBG3 staging folder>:/models:ro" -v "<converted>:/tf:ro" -v "<vae folder>:/vae:ro" -v "<photos>:/img:ro" -v "<hf cache>:/hf" -e HF_HOME=/hf -v "<out>:/out" hartsy-ref:rmbg3-gpu python -I /wt/tools/rmbg3-parity/dump_reference.py --images /img/<photo> --out /out --mode sequential --staged --transformer-dir /tf --encoder-file /models/text_encoders/qwen3vl_4b_bf16.safetensors --vae-dir /vae
```

Use `--mode sequential --staged` to limit memory on 12 GB. Exclude offload timings from throughput comparisons. For timing on 24 GB use `--mode resident --staged`. Inspect the output JSON and saved stage tensors.

## Engine comparison

1. Set `diagnostics.fibo2NoiseNpy` to `<out>/<stem>.noise.npy` (F32, `1×32×H/8×W/8` at trained size) and `diagnostics.fibo2StageDump` to a fresh directory.
2. Run `hartsy vision <photo> --model rmbg3 --mode matting -o <matte>` with the same input.
3. Compare `.reference.safetensors` to the dump with `compare_stages.py` (relative RMS, maximum error, cosine). Run `compare_alpha.py` on the 8-bit mattes for pixel, boundary and overlap metrics.

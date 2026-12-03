# RMBG 3.0 parity tools

Offline scripts; Python never enters the engine. Reference: huggingface/diffusers @ `98dfc1aa4146e0d8bcbdb2d00ff68e698ce3304c` (`BriaFibo2Pipeline`).
Protocol, image set, metrics and what has been measured: [docs/Research/RMBG3_EVALUATION.md](../../docs/Research/RMBG3_EVALUATION.md).

| Script | Runs on | Needs | Writes |
|---|---|---|---|
| `prep_reference.py` | CPU, in the `hartsy-ref:rmbg3` container (`Dockerfile.ref`) | no model weights | the fixture `tests/HartsyInference.Engine.Tests/Fixtures/rmbg3_prep_diffusers.json` (trained sizes, mu, sigmas, edit prompt, token ids, crop and vision hashes, matte) and the pixel arrays for the gated test |
| `convert_comfy_to_diffusers.py` | CPU, in the `hartsy-ref:rmbg3` container | `rmbg3_bf16.safetensors` of the ungated Comfy repack and the transformer `config.json` (below) | a diffusers-layout transformer folder (4 shards) for `BriaFibo2Transformer2DModel`; checked against the diffusers model's key set, shapes and the Hub parameter count 8,127,342,213 |
| `dump_reference.py` | a GPU, container `hartsy-ref:rmbg3-gpu` (`Dockerfile.gpu`) or a host with the same packages | the converted transformer, the local `qwen3vl_4b_bf16.safetensors`, a diffusers-layout VAE folder, the processor files of `Qwen/Qwen3-VL-4B-Instruct` (ungated, small): **no gated download, no token** | per image: saved noise, every stage tensor, picture, matte, timings, peak memory |
| `compare_stages.py` | anywhere with numpy and safetensors | `dump_reference.py`'s `.reference.safetensors` and the engine's `diagnostics.fibo2StageDump` folder | per stage relative RMS, max abs and cosine: text bundles, reference latent, sigmas, each step's velocity and latent, decoded |
| `compare_alpha.py` | anywhere with numpy and Pillow | two 8-bit mattes | matte metrics (mae, rmse, max, pearson, share above 2/8/32 levels, area ratio, edge-band mae, IoU) |

CPU fixture (needs Docker):

```powershell
docker build -f tools/rmbg3-parity/Dockerfile.ref -t hartsy-ref:rmbg3 tools/rmbg3-parity
docker run --rm -v "${PWD}:/wt" -v "<scratch>:/out" -e HF_HOME=/out/hf hartsy-ref:rmbg3 python -I /wt/tools/rmbg3-parity/prep_reference.py --out /out --fixture /wt/tests/HartsyInference.Engine.Tests/Fixtures/rmbg3_prep_diffusers.json
```

GPU reference (`--help` has the modes; `--staged` encodes first and frees the encoder, for hosts that cannot hold both models in RAM):

```
python -I tools/rmbg3-parity/dump_reference.py --images <photos> --out <dir> --mode model --staged
```

Engine side on the same noise: set `diagnostics.fibo2NoiseNpy` to `<dir>/<stem>.noise.npy` (float32, `(1, 32, H/8, W/8)` at the trained size; the engine checks
shape, dtype and order and logs a warning), and `diagnostics.fibo2StageDump` to a folder, then `hartsy vision <photo> --model rmbg3 --mode matting -o <out>`, `compare_stages.py` and `compare_alpha.py`.
`dump_reference.py` has not run on real weights as of 2026-12-03: its first run is a dry run, and nothing it writes counts as evidence until its json is read.

## Reference weights: no gated repo

The reference runs on the ungated Comfy repack, converted, not on the gated diffusers-layout original; that file was not read, so equality with it is not shown.

- Transformer: `convert_comfy_to_diffusers.py` (mapping in its docstring: fused `qkv`/`to_kv`/`w13` split, SwiGLU padding 9,728 to 9,536 cut after checking it is zero). `config.json` is the oid-matched public mirror's `ml-resources/RMBG-3.0` @ `e7c78ea` `transformer/config.json`, a 0.7 KB text file used for the reference only (never by the catalog). The meta-device diffusers model built from it has exactly the Hub's 8,127,342,213 parameters.
- Encoder: `qwen3vl_4b_bf16.safetensors` (Comfy repack; HF key names; loads into `Qwen3VLForConditionalGeneration` with only the tied `lm_head` missing). Config and processor: `Qwen/Qwen3-VL-4B-Instruct` with Fibo's image size limits (mirror `processor_config.json`).
- VAE: `black-forest-labs/FLUX.2-klein-4B` `vae/` (ungated, diffusers layout, bf16). Its 250 float tensors equal the Comfy `flux2-vae.safetensors` (sha 868fe7b3...) rounded to bf16, checked.
- Scheduler: the config of the public mirror `ml-resources/Fibo-2.0-edit-turbo` @ `fce030b`.

Resolved versions in `hartsy-ref:rmbg3-gpu`: torch 2.7.1+cu126, diffusers 0.44.0.dev0 at 98dfc1aa (zip sha256 6c2ad3f6...), transformers 5.25.1, huggingface_hub 2.5.0, accelerate 1.16.0, safetensors 0.8.0, numpy 2.5.5, pillow 13.0.0.

```powershell
docker build -f tools/rmbg3-parity/Dockerfile.gpu -t hartsy-ref:rmbg3-gpu tools/rmbg3-parity
docker run --rm -v "${PWD}:/wt:ro" -v "<RMBG3 staging folder>:/models:ro" -v "<out>:/out" hartsy-ref:rmbg3 python -I /wt/tools/rmbg3-parity/convert_comfy_to_diffusers.py --comfy /models/diffusion_models/rmbg3_bf16.safetensors --config /wt/tools/rmbg3-parity/transformer_config.json --out /out/transformer
docker run --rm --gpus all -v "${PWD}:/wt:ro" -v "<RMBG3 staging folder>:/models:ro" -v "<converted>:/tf:ro" -v "<vae folder>:/vae:ro" -v "<photos>:/img:ro" -v "<hf cache>:/hf" -e HF_HOME=/hf -v "<out>:/out" hartsy-ref:rmbg3-gpu python -I /wt/tools/rmbg3-parity/dump_reference.py --images /img/<photo> --out /out --mode sequential --staged --transformer-dir /tf --encoder-file /models/text_encoders/qwen3vl_4b_bf16.safetensors --vae-dir /vae
```

`--mode sequential` is for a 12 GB card (slow, no speed claim); on a 24 GB card use `--mode resident --staged` for the speed comparison.

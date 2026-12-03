# RMBG 3.0 parity tools

Offline scripts; Python never enters the engine. Reference: huggingface/diffusers @ `98dfc1aa4146e0d8bcbdb2d00ff68e698ce3304c` (`BriaFibo2Pipeline`).
Protocol, image set, metrics and what has been measured: [docs/Research/RMBG3_EVALUATION.md](../../docs/Research/RMBG3_EVALUATION.md).

| Script | Runs on | Needs | Writes |
|---|---|---|---|
| `prep_reference.py` | CPU, in the `hartsy-ref:rmbg3` container (`Dockerfile.ref`) | no model weights | the fixture `tests/HartsyInference.Engine.Tests/Fixtures/rmbg3_prep_diffusers.json` (trained sizes, mu, sigmas, edit prompt, token ids, crop and vision hashes, matte) and the pixel arrays for the gated test |
| `dump_reference.py` | a GPU, host or container with diffusers at the pinned commit | the two HF gates accepted (`briaai/RMBG-3.0`, `briaai/Fibo-2.0-edit-turbo`), `hf auth login` on that machine, about 25.5 GB | per image: saved noise, every stage tensor, picture, matte, timings, peak memory |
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

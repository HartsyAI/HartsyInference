# FastFrames GPU checks

Use an idle CUDA card, .NET 10, 64 GB host RAM and about 50 GB disk. Allow 24 GB VRAM for
S. The script requires **79,000 MiB total** for `clip-l` and skips L in `all` on smaller cards.
The synthetic checks need no full checkpoint.

## Weights

Place every file under the models root, in the folders the catalog expects (`FastFrames/fastframes-s`, `FastFrames/fastframes-l`,
`text_encoders`). The generator and its two companions must sit in the same folder.

| File | Source | Bytes | sha256 |
|---|---|---|---|
| `FastFrames/fastframes-s/framewise-2step.pt` | `zhuhz22/Causal-Forcing`, `causal-forcing++/framewise-2step.pt` | 5,676,220,819 | `8f899a016dffb9539788fac82c6200e43ef6e23b6e61ec6b885bb507a760ce42` |
| `FastFrames/fastframes-s/kv_refiner.safetensors` | `apple/FastFrames-S`, `fastframes-s/kv_refiner.safetensors` | 692,418,448 | `b4f36d00effd78a60435526dcc2b1a0e6bbed0f09621ee8ab4019460769a7bbb` |
| `FastFrames/fastframes-s/pixel_decoder.safetensors` | `apple/FastFrames-S`, `fastframes-s/pixel_decoder.safetensors` | 255,494,944 | `815682581f6376d2cdacc60568facf1bd979112091e4157fb6c00ae946b89b32` |
| `FastFrames/fastframes-l/dit.safetensors` | `apple/FastFrames-L` (revision `d18ec5f054bb03f6b8e561a63d52af3142b5b81d`), `fastframes-l/dit.safetensors` | 28,577,096,680 | `cd0ec8980516663d623186fafe4b2a3ca9398e7ed29ccce1c65581640bef15de` |
| `FastFrames/fastframes-l/kv_refiner.safetensors` | same repo, `fastframes-l/kv_refiner.safetensors` | 1,780,342,784 | `841047b9226cf770ca19f99ef718edcb57db29c29ee58a64f9ae5dc1d6fbdf74` |
| `FastFrames/fastframes-l/pixel_decoder.safetensors` | same repo, `fastframes-l/pixel_decoder.safetensors` | 286,952,688 | `75e6c99c358a3d8b87476add2c732b0853aef76279bae4c807a6157e95555f55` |
| `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `Comfy-Org/Wan_2.1_ComfyUI_repackaged`, `split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6,735,906,897 | `c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68` |

Check each file's sha256 before the run (`tools/fastframes/run_pod.sh verify` does this). Do not load a `.pt` file any way except the
engine's own reader: the generator is a pickle.

## Run

Set `MODELS` to the models root and run from the checkout under test.

```bash
set -euo pipefail
export MODELS="${MODELS:?set the models root}" REPO="$PWD" OUT="$PWD/Output/fastframes-run"
for stage in build verify decoder streamed renorm clip-s
do
  bash tools/fastframes/run_pod.sh "$stage"
done
# Only when the card meets the threshold
bash tools/fastframes/run_pod.sh clip-l
```

- Stop on hash mismatch, missing tests, skips or backend guards. Check both decoder lanes.
  Require exact-lane relative difference **<1e-5**, streamed/resident agreement and zero
  renorm device-to-host synchronizations before generating clips. Stop on S OOM at 24 GB.
- Preserve commit, test or CLI logs, exact difference, step times, peak VRAM from 2 s
  samples and all 81 PNG frames per clip. Record any refusal.
- S at 832×480 on RTX 4090 used 20.0 GB with all 30 blocks resident, 93 s total,
  0.85–1.1 s per step. L peaked at 79.5 GB on H100.
- Separately, streamed L ran 81 frames on RTX 4090 at `0019bb086` (#1530, 2026-12-03)
  in 419 s with 23.3 GB peak and a 25.6 GB F16 host-pinned cache. That established
  feasibility only. See [troubleshooting](TROUBLESHOOTING.md) for the earlier slowdown.

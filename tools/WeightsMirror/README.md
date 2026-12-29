# Hosting repacked 3D weights

The engine tries `paths.weightsMirrorUrl` for catalog assets with a mirror path. It falls back to the upstream file on errors, including region blocks and wrong hashes. Unset or clear the URL to disable mirroring. Existing local files take precedence.

## Stage and verify

Use a fresh folder outside the repo and Models tree. From the repo root, replace placeholders in these commands.

```sh
dotnet run --project tools/WeightsMirror -c Release -- run --plan tools/WeightsMirror/mirror-plan.json --models-root "<Models>" --staging "<staging>"
dotnet run --project tools/WeightsMirror -c Release -- verify --plan tools/WeightsMirror/mirror-plan.json --models-root "<Models>" --staging "<staging>"
dotnet run --project tools/WeightsMirror -c Release -- check --staging "<staging>"
dotnet run --project tools/WeightsMirror -c Release -- notices --staging "<staging>"
dotnet run --project tools/WeightsMirror -c Release -- licenses --staging "<staging>"
```

`run` checks local pickle hashes against the [plan](mirror-plan.json). `verify` compares tensors to their sources. Require all ten files to match `manifest.json` (28,696,874,440 bytes). Record independent checks with `annotate --staging <staging> --ids id,id --text "<check>"`.

| Path under the mirror base | Bytes | sha256 | Licence |
|---|---|---|---|
| `hunyuan3d-paint21/unet/diffusion_pytorch_model.safetensors` | 3,924,737,656 | `01736c5f5800528fd8487bcf01f541d29e86b6be04ff57800b7dd3f9206075a8` | Tencent 3D 2.1 |
| `hunyuan3d-paint21/vae/diffusion_pytorch_model.safetensors` | 334,643,532 | `ed31a6bcc917e4da1b694281b7242f1246ffb5adba47eb81133d1bbae7a7ac3b` | Tencent 3D 2.1 |
| `hunyuan3d-omni/model/pytorch_model.safetensors` | 12,203,113,408 | `1418d6af744d0f4a55a6b161c6f10f231dd9adf199c1267852b14ac09d720fcd` | Tencent 3D Omni |
| `hunyuan3d-omni/vae/pytorch_model.safetensors` | 1,311,033,724 | `53c96d1691201da7d72823f3f4415500a6b7f32e7a5f48235d6192245145f5f6` | Tencent 3D Omni |
| `hunyuan3d-omni/cond_encoder/pytorch_model.safetensors` | 463,840 | `a119c75aaca803e7567e8bcd06e32fe173ba5b582cd2c36ecddb001cae2bde03` | Tencent 3D Omni |
| `pixal3d/naf_release.safetensors` | 2,654,296 | `383095c45e08e5d8025251254f068d6cd3215722f54df5389944afb0b2c1fba2` | Apache-2.0 (the NAF repository only) |
| `hunyuan3d-21/dit/model.fp16.safetensors` | 7,365,944,442 | `88978c701cc5e6ac9b95acf1c2dc77c506a62c76309f70a4cc8f42c3dfb34a67` | Tencent 3D 2.1 |
| `hunyuan3d-21/vae/model.fp16.safetensors` | 655,539,450 | `34c8c81898514408b2bb9c0fe345ecfc7a70f586b02a9321412b708a2b700c00` | Tencent 3D 2.1 |
| `unirig/skeleton/articulation-xl_quantization_256/model.safetensors` | 1,440,605,624 | `7f89ca91db8394d9ccb5c3b2a9a8010978c7e40bd65759027b81fcc1a3dbba70` | MIT |
| `unirig/skin/articulation-xl/model.safetensors` | 1,458,138,468 | `789206ca282f4d813c6b367f24ef69ea67a88404bdf301c8edabecdfd93b50ef` | MIT |

## Before publishing

- Obtain owner approval for the exact files and host. Review [distribution terms](../../docs/Research/WEIGHTS_HOSTING_3D.md) and the pinned licences. The staging list alone grants no permission.
- Place the [six pinned licence and notice texts](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/WeightsMirror/README.md#L38-L53) beside the weights. Copy the 2.1 pair to both 2.1 folders. Require `licenses` to verify all eight copies and `notices` to produce each `CHANGES.txt`.
- For Tencent assets enforce territory exclusions (EU, UK, South Korea), pass on the AUP, identify the provider, avoid endorsement and review the 1M monthly user and training restrictions.
- Credit Articulation-XL2.0 (CC BY 4.0) for UniRig. Resolve Michelangelo GPL applicability and NAF's separate release terms before distribution.

## Publish and test

Provide HTTPS GET with Content-Length. Avoid authentication, query strings, HTTP downgrades and proxy limits below the largest file (12.2 GB). Loopback accepts HTTP for testing. Sync only approved directories with notices.

```
rsync -av --partial --checksum "<staging>/hunyuan3d-paint21/" <user>@<host>:<web root>/<mirror path>/hunyuan3d-paint21/
```

From another host check final status, length and SHA-256 for each file. Set the base URL after all checks pass.

```
curl.exe -sIL https://<host>/<mirror path>/<path>                              # a final 200 and the Content-Length above
curl.exe -sL https://<host>/<mirror path>/<path> -o check.bin
(Get-FileHash check.bin -Algorithm SHA256).Hash                                # equals the sha256 above, case aside
```

```
hartsy settings set paths.weightsMirrorUrl https://<host>/<mirror path>
```

For repack regressions see `StreamingPickleRepackTests` and `StreamingPickleRepackLayoutTests`. Only [four smaller repacks](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/WeightsMirror/README.md#L100-L104) had repeat-hash checks.

# Hunyuan3D-Omni controls

Tencent-Hunyuan/Hunyuan3D-Omni `4d47c0cc2bd0c4281963a7314ab330a5af36bfa8`, weights
`tencent/Hunyuan3D-Omni` `70e803bfb4e127d534049d8ab8c8cb511780d485`. Source and headers
read 2026-11-11/12.

## What it is

Image-to-shape like Hunyuan3D-2.1, plus one extra control signal: a point cloud, a voxel set, a 3D bounding box or a skeleton (bone endpoints). It "inherits the structure of Hunyuan3D 2.1" (README), and the configs confirm it: the delta from the 2.1 shape model is a small control encoder and fine-tuned DiT weights.

## Licence

Tencent Hunyuan 3D Omni Community License Agreement (release 2025-09-26, root `License.txt` and `Notice.txt`): the same family as the 3D 2.1 and 3D-Part licences. The grant covers the Territory only (worldwide excluding the EU, UK and South Korea), more than 1M monthly active users needs a licence from Tencent, the Works and Output may not be used to improve another AI model, distribution carries the licence text and a Notice, and a product or service built on the Works must disclose to all end users the full legal name and entity of its actual provider and state conspicuously that Tencent is not affiliated with, sponsoring or endorsing it, and must not show any Tencent name, logo or mark in a way that suggests otherwise (3e). Hong Kong law. The code files carry a stale "Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE" header in `hy3dshape/models/denoisers/__init__.py`; the root licence governs the release.

## The control encoder (`hy3dshape/models/conditioners/omni_encoder.py`, `OmniEncoder`)

All of it is small. `cond_encoder/pytorch_model.bin` is 464,828 bytes.

- `pe`: a Fourier embedder (8 frequencies, `include_pi` false); `linear`: `Linear(pe.get_dims(6), 1024)`, `RMSNorm(1024)`, GELU.
- `cond_signal_embedding`: `Embedding(4, 8)` then `cond_signal_linear`: `Linear(8, 1024)`. The signal id is pose 0, bbox 1, voxel 2, point 3, and its embedding is repeated for 10 tokens.
- The context is `cat([dino tokens (1370), control tokens, 10 signal tokens], dim=1)`:
  - pose: the bone endpoints `[x1 y1 z1 x2 y2 z2]` go straight through `pe` (6 values per bone, one token per bone);
  - bbox: the three extents (length, height, width, each 0 to 1) are repeated to 6 values, one token;
  - voxel: the input points are quantised to a 16 x 16 x 16 grid, the unique voxel centres in [-1, 1] are repeated to 6 values, one token per occupied voxel;
  - point: the points repeated to 6 values, one token per point.
- Classifier-free guidance: the unconditional branch replaces only the DINO tokens (`unconditional_embedding`) and keeps the control and signal tokens, so the conditional and unconditional batches differ in the image part only. The replacement is zeros: `DinoImageEncoder.unconditional_embedding` returns `torch.zeros(batch, patch_nums, hidden_size)` with `patch_nums` 37 x 37 + 1 = 1370 and `hidden_size` 1024 (read 2026-11-12), so the 2.1 zero-conditioning CFG path applies with the control and signal tokens appended to both branches.
- `sampled_point` (pose bone starts, bbox corners, voxel centres, points) is returned for visualisation; the denoiser does not read it.
- Training-only paths (`drop_point`, `random_noise`, `noise_ratio`) are off at inference (`disable_drop = True`).

## Weights (`tencent/Hunyuan3D-Omni` at the pin)

| File | Bytes | sha256 (HF tree API) |
|---|---|---|
| `model/pytorch_model.bin` | 12,203,119,470 | `01c95e5f2588e324ebc05268231c92b3b1d9e83e5163723100ac958226c12a24` |
| `model/pytorch_model_ema.bin` | 12,203,277,342 | `1071255f12a0dfa5c2a2785bb7114dee280dc32f3844119445bf234bdb6a48d2` |
| `vae/pytorch_model.bin` | 1,311,145,138 | `379995ca170d8a899019125f389ba8692b2e35625ff64ddc3fdaa8c9302ac340` |
| `cond_encoder/pytorch_model.bin` | 464,828 | `f3f308e73153000ed566e985e2b1e38e9b40c12e23b7e6ecf89ce3ea1699c432` |
| the `config.json` files, `image_processor/config.json` | 78 to 1,217 B | not LFS |

## Checkpoint comparison

The non-EMA model has 752 bare F32 keys matching 2.1 shapes. The weights were not compared.
The `sal.` VAE's 410 F32 tensors all differ from 2.1 after F16 rounding. Load Omni's own VAE
with scale 1.0079887561230991, versus 1.0039506 for 2.1. The six F32 control tensors are shared
by point cloud, voxel, box and skeleton inputs. The EMA file was outside this comparison.

## Script differences

Use CFG 4.5 as in `inference.py`. The pipeline signature defaults to 7.5. Upstream uses grid 512 and
seed 1234. The engine default grid is 384. Pin the seed for repeatable geometry.

### Runs through the CLI (2026-11-12, RTX 3060, origin/main `3c38d3cd7`)

`hartsy 3d <image> -m hunyuan3d-omni --control ...` with the upstream demo inputs and the engine defaults (guidance 4.5, grid 384, mc_level 0, shared repair with small floating pieces dropped), one process at a time, exit 0 each:

| Control | Input | Total | Peak (card total, desktop 0.96 GB) | Mesh |
|---|---|---|---|---|
| bbox 0.8, 0.64, 1 | `demos/bbox/furniture0.png` | 307 s (load 13 s, DiT 2.04 s per step) | 7.8 GB | 1,088,924 faces, watertight, 1 component, extent ratios 0.816 / 0.660 / 1 |
| point (2,048 points) | `demos/point/imgs/008.png`, `plys/008.ply` | 315 s | 7.8 GB | 970,268 faces, watertight, 1 component; control points on average 0.016 from the surface (p90 0.030, longest side 2) |
| pose (51 bones) | `demos/pose/263.png`, `a_pose_bone.txt` | 310 s | 8.2 GB | 216,408 faces, watertight, 1 component; joint x-extent 1.252 against 1.256 for the mesh, 96 of 102 joint points inside the mesh box |

These are render checks. DINOv2-large relative L2 against transformers was 2.3e-6
(preprocessing versus torchvision 1.6e-7). See [3D status](../Checklists/MODEL_STATUS_3D.md) for control coverage.

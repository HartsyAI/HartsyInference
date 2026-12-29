# Hunyuan3D Part

`Tencent-Hunyuan/Hunyuan3D-Part` @ `e96be065375438962375b55326416291342958a7`,
weights `tencent/Hunyuan3D-Part` @ `677174466c53571e8bacd5050dff5948734a1a4d`, 2026-11-11.
See [3D status](../Checklists/MODEL_STATUS_3D.md) for whole-pipeline limits.

## Licence

Tencent Hunyuan 3D-Part Community License Agreement (release 2025-09-23), root `LICENSE` and `NOTICE` of the repository and the weights repository. Same shape as the 3D 2.1 licence: the grant covers the Territory only (worldwide excluding the EU, UK and South Korea), and using or distributing the Works or the Output outside it is unlicensed (5c); more than 1M monthly active users needs a licence from Tencent (4); the Works and Output must not be used to improve any other AI model (5b); distribution needs the licence text and a Notice file (3); a product or service built on the Works must disclose to all end users the full legal name and entity of its actual provider and state conspicuously that Tencent is not affiliated with, sponsoring or endorsing it, and must not show any Tencent name, logo or mark in a way that suggests otherwise (3e). Tencent claims no rights in Output (6d). Hong Kong law. Behaviour that follows: a hosted service may not offer these models in the EU, UK or South Korea, and nothing generated here may be used as training data.

Dependencies: Sonata (`facebook/sonata`, a Pointcept PTv3 pretraining; the model card carries no licence text; the Sonata repository (`facebookresearch/sonata`, read 2026-11-12) says the code is Apache-2.0 and the weights are CC-BY-NC 4.0, restricted by the non-commercial terms of datasets such as HM3D and ArkitScenes, and the engine lists that as a restriction of both part models) and the Hunyuan3D shape VAE family (already in this repository).

## Pipeline

```
mesh -> P3-SAM (point-prompted 3D segmentation, 400 FPS prompts, NMS, face labels, AABBs)
     -> X-Part (conditioned flow-matching DiT: one latent per part, decoded by a shape VAE)
```

## P3-SAM (`P3-SAM/model.py`, `P3-SAM/demo/auto_mask.py`)

- Weights: `p3sam/p3sam.safetensors` 450,968,044 B, sha256 `eb76550cfbe06f154c6e9b17167ccfc28222bb4a216ec7b12ac2bf7d762de38c`, plus `p3sam/config.json` (134 B). Header read 2026-11-11 (ranged read of the first 53,448 bytes, JSON only, the file was not saved): 513 F32 tensors, no metadata. The Sonata backbone is inside: `sonata.embedding` (5 tensors) and `sonata.enc` (448 tensors, 108.46 M parameters), so `facebook/sonata` is not needed. The heads are `mlp` (1.16 M), `seg_mlp_1..3` (0.53 M each), `seg_s2_mlp_g` and `seg_s2_mlp_1..3` (0.27 M each), `iou_mlp` (0.33 M) and `iou_mlp_out` (0.13 M), each 6 tensors (three Linear weights and biases), which matches the module definitions in `model.py`. The full key list is in the session scratchpad, not in the repository.
- Feature extractor: Sonata (PTv3 encoder, `in_channels` 9 = coord, color (ones), normal; stages 48/96/192/384/512 with depths 3/3/3/12/3, heads 3/6/12/24/32, patch 1024, serialisation orders z, z-trans, hilbert, hilbert-trans with shuffling, stride 2 pooling, `enc_mode`). `get_feat`: sample 100,000 surface points, normalise to the unit cube, run Sonata, unpool by concatenating each parent's features with its children's (`pooling_parent`/`pooling_inverse`) down to the finest level, giving 1232 channels, then an MLP 1232 -> 512 -> 512 -> 512, then gather per point.
- Heads (plain MLPs, GELU): stage 1, three mask heads over `[feat 512, point xyz, prompt xyz]` (518 -> 512 -> 512 -> 1); stage 2, a global MLP over `[.., stage-1 logits]` (521 -> 256 x3), max over points, concatenated back, then three mask heads (777 -> 256 -> 256 -> 1); an IoU head (max-pooled, 256 -> 3). `iter=1` stage-2 passes. Outputs: three masks per prompt (sigmoid > 0.5) and three predicted IoUs.
- Auto mask (`mesh_sam`): clean the mesh, build face adjacency, sample 100k points and their face normals, 400 farthest-point-sampling prompts (`fpsample`), prompts in batches of 32, sort by predicted IoU, mask NMS by IoU, assign faces from points, fix labels by connected regions over face adjacency (with AABB checks), optional post-process (merge parts whose integral area exceeds 0.95 and that are under 1 % of the area), then per-part AABBs.

## P3-SAM checks

`hartsy 3d <mesh.glb> -m hunyuan3d-part` runs segmentation. Compare the sampled points,
Sonata features, mask and IoU head before comparing auto-mask boxes.

## GPU run and TF32 (2026-11-12, RTX 3060)

- Parity of the Sonata features on CUDA (6000-point fixture): defaults (TF32 GEMMs, TF32 attention) relRMS 3.6e-2; `ForceF32Gemm` on the encoder weights 2.1e-2; `HighPrecisionGemm` 2.1e-2; `numerics.sdpaNoTf32` alone 2.9e-2; `HighPrecisionGemm` (or `numerics.noTf32`) together with `numerics.sdpaNoTf32` **7.1e-5**, correlation 1.000000, 1.83 s in every setting (at 100k points 3.45 s with the TF32 defaults, 3.54 s exact). The `reference` knob profile gives the same 7.1e-5. `P3SamFeatures.ExactGemm` (default on) scopes `HighPrecisionGemm` around the encoder; the attention half is a construction-time knob (`numerics.sdpaNoTf32` in the settings file, or `--profile reference`).
- Heads on CUDA (F32 GEMMs through `ForceF32Gemm`): masks max diff 2.4e-6, IoU 3.3e-7.
- Full size, 100k points and 400 prompts, procedural robot of 8 convex parts (33k faces): surface points 0.03 s, features 3.5 s, prompts and setup 0.22 s, masks 43 s (0.108 s per prompt), labels 0.33 s, 48 s in all; peak VRAM 4.3 GB (3.1 GB above the 1.1 GB baseline). All 8 parts were recovered, each 99 to 100 % pure. The mesh is synthetic; a real-world mesh and a Python comparison of the auto-mask geometry are still open.

## X-Part weights and key layout (2026-11-12)

Downloaded (user-approved, `tencent/Hunyuan3D-Part` @ `677174466c`, `.part` then rename, size and sha256 checked against the HF tree API) into `Models/3D/hunyuan3d-part/`: `model/model.safetensors` 6,630,571,584 B (sha256 `4ca47998e1357432302d7de0ec85f7e4076b8e64037935f033b881e2fd9973e0`), `shapevae/shapevae.safetensors` 655,539,474 B (`3d46179a603c529c42ce8c1eac6d56667700b1f16626e4bc5bc319c99a4f3b88`), `conditioner/conditioner.safetensors` 1,755,920,004 B (`730518ae5f2b6af51db12137ed0dc0ac791ee04d927cf8e4f2043db9c8218251`), and the four small configs (`model`, `shapevae`, `conditioner`, `scheduler`). Headers read only.

| File | Tensors, dtype | Layout |
|---|---|---|
| `model/model.safetensors` (DiT) | 942, all BF16 | `x_embedder` 64 to 2048; `t_embedder.mlp.0/2` (2048 to 8192 to 2048); `part_embed` [50, 2048]; 21 `blocks.N` with `attn1` (self, separate `to_q/to_k/to_v` as in the 2.1 file, `q_norm`/`k_norm` [128]), `attn2` and `attn2_2` (the two cross-attentions, `to_k/to_v` 1024 to 2048, each with its own `norm2`/`norm2_2` and out_proj bias), `norm1`, `norm3`; a dense `mlp.fc1/fc2` (8192) in 15 blocks and `moe` (`gate` [8, 2048], 8 `experts.N.net.0.proj`/`net.2`, `shared_experts`) in 6; `skip_linear` [2048, 4096] and `skip_norm` in 10 blocks (11 to 20); `final_layer.norm_final` and `.linear` 2048 to 64 |
| `shapevae/shapevae.safetensors` | 410, all BF16 | `encoder` (142: `input_proj` [1024, 55] = 3 x (2 x 8 + 1) Fourier + 4 point features, `cross_attn`, `self_attn.resblocks.0..7`, `ln_post`), `pre_kl` and `post_kl` (4), `transformer.resblocks.0..15` (240, the decoder stack) and `geo_decoder` (24: `cross_attn_decoder`, `query_proj`, `ln_post`, `output_proj`), 142 + 4 + 240 + 24 = 410. The decoder side has exactly the key layout `Hunyuan3DShapeVae` loads; the encoder side is new |
| `conditioner/conditioner.safetensors` | 1,283: 824 BF16, 459 F32 | `geo_encoder.local_encoder.*` (410 = encoder 142 + transformer 240 + geo_decoder 24 + KL 4: a complete ShapeVAE for the part in its box, 4096 latents (`num_tokens_cond: 4096` in `infer.yaml`, the query count for the conditioner paths); its key set equals `shapevae.safetensors`) and `geo_out_proj` (to 1024); `obj_encoder.*` (410, the same breakdown and key set, the object ShapeVAE, 4096 latents) and `obj_out_proj`. Upstream conditioning uses only `encoder` of each copy: `infer.yaml` sets `local_feat_type: latents_shape`, so `PartEncoder.forward` calls `local_encoder.encode_shape` (`part_encoders.py`), and `Conditioner.forward` calls `obj_encoder.encode_shape`; `encode_shape` is `self.encoder(pc, feats)` only (`autoencoders/model.py`), with no `pre_kl`, `post_kl`, decoder transformer or `geo_decoder`. So 268 of the 410 tensors of each copy (4 KL + 240 + 24) are never used and can be skipped on load; `seg_feat_encoder.sonata.*` (453 F32, the Sonata backbone with stem 9 to 48, stages 48/96/..., cpe 3x3x3 convs) and `seg_feat_encoder.mlp.0/2/4` (1232 to 512 to 512 to 512, F32) |

What differs from the 2.1 DiT the engine already runs (`Hunyuan3DPlainDit`, `Hunyuan3DPlainBlock`): a second cross-attention with its own norm per block (the 2.1 `model.*` group has 752 tensors; `attn2_2` plus `norm2_2` add 9 x 21 = 189 and `part_embed` 1, which gives the 942), the learned part embedding (random part ids at inference upstream, see the parity trap above), the bounding-box token allocation (`allocate_tokens`), and BF16 weights (the 2.1 file is F16; BF16 widens exactly to F32). The conditioner holds F32 Sonata weights beside BF16 VAE weights.

Run shape upstream (`partformer_pipeline.py`): the mesh is normalised to a 0.8 box, P3-SAM's auto-mask boxes give K parts, 81,920 surface points of the object and of each part inside its box feed the two conditioners, the DiT denoises K latents of 1024 x 64 as a batch (one latent set per part; `guidance_scale` -1, the default, means no classifier-free guidance) over 50 flow-matching Euler steps (`num_inference_steps` 50; `sigmas = np.linspace(0, 1, 50)` ascending, the scheduler appends a terminal 1, the DiT gets `t / 1000` where `t = sigma * 1000` (the scheduler's `timesteps = sigmas * num_train_timesteps`), so the sigma itself, which `partformer_dit.py`'s `TimestepEmbedder` embeds directly with `Timesteps(hidden_size)`, `scale` 1 and no `time_factor`: the same as the 2.1 plain DiT (`Hunyuan3DPlainDit` embeds the sigma as given, and `Hunyuan3DFlowSchedule.DitTimestep` returns it), so that code is reused unchanged; only the 2.0 Flux-style `Hunyuan3DDit` applies a `time_factor`; the update is `prev = sample + (sigma_next - sigma) * model_output`, the same convention as `Hunyuan3DScheduler`, where t = 0 is noise), each part latent is decoded and extracted at octree resolution 512, and the parts are mapped back to the input frame.

## X-Part

`hunyuan3d-xpart` generates parts from the segmentation boxes. Upstream chooses part ids with
`torch.randperm(valid_num)[:num_parts]` during inference. Save that permutation and identical
surface points, initial latents and boxes before comparing the solver.

### Auto-mask geometry against upstream (2026-11-12)

`P3SamPartLabeler` is compared with upstream's own `mesh_sam` run end to end on the CPU with a fake network (`tests/python-reference/dump_p3sam_geometry.py`, `P3SamGeometryParityTests`): on a mug and on the bust, with and without post-processing, the face labels and the part boxes are identical (0 of 16,678 and of 38,611 faces differ). The network's masks, the farthest-point prompts of the real `fpsample` and the surface sampling are not part of that comparison.

### Flow loop against upstream (2026-11-12)

The Euler loop is `XPartPipeline.Integrate`; `XPartFlowParityTests` compares it with upstream's own `FlowMatchEulerDiscreteScheduler` and the denoising loop of `XPartPipeline.__call__` (oracle `tests/python-reference/dump_xpart_flow.py`) with the same noise and a toy velocity in place of the DiT: 50 steps and 7 steps agree to relative L2 8.2e-9 and 5.4e-9, with identical sigmas and timesteps within 6e-8. Read against the source, not run: the part-in-box face rule and the mesh normalisation. A whole-pipeline comparison is not possible: upstream's samples come from `trimesh.sample.sample_surface` and numpy's generator, so this repository's seeded sampler draws other points, and one 3-part forward on the C# CPU backend takes over half an hour.

### FlashVDM

`numerics.xpartFastDecode` is optional. Upstream decodes densely. The fast 512 setting uses
63/126/252/504 cells and attention over 341 of 1024 latents. On the RTX 3060 bust (2026-11-12),
three parts decoded in 113 s, peak 9.57 GB for the run. Mean sampled Chamfer distances to **dense
256** were 0.44%, 0.41% and 0.69% of extent. The thin moustache reached 8.5% at p99 and retained
small openings. Resolution confounds that comparison. Check the same dense grid, full attention
and the coarse band width before changing defaults.

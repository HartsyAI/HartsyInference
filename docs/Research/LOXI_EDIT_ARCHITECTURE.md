# Loxi-Edit reference and integration notes

The [official release](https://github.com/Soul-AILab/Loxi-Edit/tree/94e91ee5edc5d67ac985325dc48250caa17b8c24)
edits a driving video using one reference character. The [paper](https://arxiv.org/abs/2612.12697)
and [model card](https://huggingface.co/Soul-AILab/Loxi-Edit/tree/e1b108f9da487a4a7cc8cf5b11abf4964e7c7825)
describe a four-step autoregressive model. Start with an offline file and a single authorized reference.
The engine does not yet load this model. Keep it out of the picker until the two noise experts,
conditioning and causal codec pass a real comparison.

## Checkpoint inventory

Hugging Face metadata checked on 2026-12-26. Each link pins the exact revision. Byte counts and
SHA-256 values come from LFS metadata, without downloading the weights. All five repositories reported
ungated access. Licenses below are card labels. Check the underlying terms before redistribution.
Use the official BF16 pair for the first reference. Its
[configuration](https://huggingface.co/Soul-AILab/Loxi-Edit/blob/e1b108f9da487a4a7cc8cf5b11abf4964e7c7825/high_noise_model/config.json)
says WanModel and t2v even though the driver uses fixed editing context. Generic Wan detection alone
cannot identify this recipe.

The [context file](https://github.com/Soul-AILab/Loxi-Edit/blob/94e91ee5edc5d67ac985325dc48250caa17b8c24/replace.npz)
is a separate 459,020-byte Git blob `6c809c738a5192c4650018661205cfbe488bc738`. Verify its bytes before
accepting an alternative copy. The two experts, original VAE and this context total 6,184,223,556 bytes.

### [Soul-AILab/Loxi-Edit](https://huggingface.co/Soul-AILab/Loxi-Edit/tree/e1b108f9da487a4a7cc8cf5b11abf4964e7c7825)

Card license apache-2.0.

| File | Bytes | SHA-256 |
|---|---:|---|
| `Wan2.1_VAE.pth` | 507609880 | `38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981` |
| `high_noise_model/diffusion_pytorch_model.safetensors` | 2838077328 | `44448b5587802054b9d4e183ac39677591a1e243b25a64d7cb715a6a3c09d416` |
| `low_noise_model/diffusion_pytorch_model.safetensors` | 2838077328 | `4dfdbd832ac4d2eaa2900cd0dc03e42f3a3d8e74d7a11b386b1dec543326203a` |

### [locraftapp/loxi-edit-fp8](https://huggingface.co/locraftapp/loxi-edit-fp8/tree/935b1a16458dce5d2e0b8218564d54d4243d42fc)

Card license apache-2.0.

| File | Bytes | SHA-256 |
|---|---:|---|
| `lightvaew2_1_bf16.safetensors` | 16090518 | `b0684f7e4099d2c0f4799502230737596d290631c2f5a7d8491149fea0532f7c` |
| `loxi_high_fp8_e4m3.safetensors` | 1382889232 | `bb6ceffe264add181ef95ad4eba6d3141b00974f49397c3e21c9de9c8a74c2ae` |
| `loxi_low_fp8_e4m3.safetensors` | 1382889232 | `0849186a5757755d0c994845afc6209b50cb5f4ef5abc2443e1e8f367e670e88` |
| `wan21_vae_bf16.safetensors` | 253806246 | `a506bb08599a262f843f9c13c9a8c17e4ebdb07cc0e3612e19f79f29f9db1669` |

### [smthem/Loxi-Edit-int8](https://huggingface.co/smthem/Loxi-Edit-int8/tree/eb1a5ee3f767a9d72b3b95dc146047136f88fea1)

Card license mit.

| File | Bytes | SHA-256 |
|---|---:|---|
| `loxi_high_int8_convrot.safetensors` | 1448905744 | `9e880db6a6b674c24a9d545ef2aabdf3fda4eeb6ae3dc016220f3cfa304ccfcf` |
| `loxi_low_int8_convrot.safetensors` | 1448905744 | `592a7f93333347ba0919a258fb874af4743fbe51c9df974f5d287f3662b6ec76` |

### [locraftapp/loxi-edit-mlx](https://huggingface.co/locraftapp/loxi-edit-mlx/tree/60f085d7583a6ddbf71cf992f3cd4ba92f652494)

Card license unspecified.

| File | Bytes | SHA-256 |
|---|---:|---|
| `lightvaew2_1_bf16.safetensors` | 16090518 | `b0684f7e4099d2c0f4799502230737596d290631c2f5a7d8491149fea0532f7c` |
| `loxi_high_mlx_int8_g64.safetensors` | 1461061400 | `b060de954de3559999df183480983a1bff44e867d0c52e9e9793a65ee18bdca8` |
| `loxi_low_mlx_int8_g64.safetensors` | 1461061399 | `0f3df56991b803144f0030d9546e19a2eb2b4cb832f06badc7601ca44dc85a65` |
| `wan21_vae_bf16.safetensors` | 253806246 | `a506bb08599a262f843f9c13c9a8c17e4ebdb07cc0e3612e19f79f29f9db1669` |

### [DeepBeepMeep/Loxi-Edit](https://huggingface.co/DeepBeepMeep/Loxi-Edit/tree/b0738f0b83edd904c5d4e73727d724ed21e51e14)

Card license apache-2.0.

| File | Bytes | SHA-256 |
|---|---:|---|
| `loxi_edit/replace.npz` | 459020 | `ceb694fb86b7dcca4acf7e97ad4ab75c12fb5a8d03cd923fe3d62045d20da93d` |
| `loxi_edit_high_noise_bf16.safetensors` | 2838077328 | `44448b5587802054b9d4e183ac39677591a1e243b25a64d7cb715a6a3c09d416` |
| `loxi_edit_high_noise_int8_convrot.safetensors` | 1448921221 | `95b97bc2250ab09cf8c1b8e2bb5fd064d1e477bd3a0b376bf70926f3dce6709a` |
| `loxi_edit_high_noise_nvfp4.safetensors` | 837156184 | `d377b8daac312e3413e94421f9d629e06f164449cf8c9bb65d637447a1c835e0` |
| `loxi_edit_high_noise_w4a4_convrot.safetensors` | 793663864 | `3405a9c40b6b20e9190e5f32b9d7734793d9c93338309cfc4429a16a0edd0783` |
| `loxi_edit_high_noise_w4a8.safetensors` | 839994370 | `dd1163fbf8b1669bab9bd43d76880605ea6573722c9aa6631664064571535ce1` |
| `loxi_edit_low_noise_bf16.safetensors` | 2838077328 | `4dfdbd832ac4d2eaa2900cd0dc03e42f3a3d8e74d7a11b386b1dec543326203a` |
| `loxi_edit_low_noise_int8_convrot.safetensors` | 1448921221 | `8d75c2cb924293f85fe58f0098bac3c778c7c7dae085ee56bdbe88ddda48b8cd` |
| `loxi_edit_low_noise_nvfp4.safetensors` | 837156184 | `cd6faa88f1a6821a5db125e31f09d304d5e900070b0dbc72cd8a602539f804d7` |
| `loxi_edit_low_noise_w4a4_convrot.safetensors` | 793663864 | `fb328f265361bcf3998722ccd61e03747645c320070c367163b680b019583a74` |
| `loxi_edit_low_noise_w4a8.safetensors` | 839994370 | `b99a2916d63f31f1874b1bc4cdf8a963ee37b9e863bc502b1f33d4e8fb40c6ac` |

No dedicated GGUF or Comfy-Org, Kijai or city96 repack surfaced in the repository-name search.
The FP8, ConvRot, MLX and NVFP4 labels above describe candidate formats. Their tensor layouts and
output quality have not been checked.

# Ergo reference tools

Reference outputs for the engine's Ergo path. Every fixture in `tests/HartsyInference.LLM.Tests/Fixtures/Ergo` that came from Python comes from one of these scripts.

| Script | Reference | Output |
|---|---|---|
| `make_tiny.py` | transformers `ErgoForCausalLM` at commit `b5345886ab5aeb7e58397a928ca225633a2f4b0c` (PR 51575; release v5.25.0 is `100a003cfc8854ef2d743c259304ae05d4b97b1e`) | `Fixtures/Ergo/tiny/{bf16,mxfp4,reference}`: a tiny checkpoint in Amazon's native layout (both repo layouts) and per-layer, logits and cached-decode dumps |
| `make_tokenizer_fixtures.py` | HuggingFace `tokenizers` 0.19.1 | `tokenizer_tiny.json`, `tokenizer_tiny.cases.json`, `tokenizer_real.cases.json` |
| `make_template_fixtures.py` | jinja2 3.1.6 in transformers' chat-template environment | `template.cases.json` |

## Environment

```powershell
py -3.12 -m venv --system-site-packages ergo-ref-venv     # reuses a host torch
ergo-ref-venv\Scripts\python.exe -m pip install https://github.com/huggingface/transformers/archive/b5345886ab5aeb7e58397a928ca225633a2f4b0c.zip
```

`make_tiny.py` needs torch, safetensors, numpy and that transformers; run it with `CUDA_VISIBLE_DEVICES=-1`. The tokenizer and template scripts only need `tokenizers` and `jinja2` (`py -3.12 -I`).

## The tiny model

8 layers (layers 3 and 7 global), hidden 64, 4 heads / 2 KV heads, head_dim 16, window 8, 8 experts with top-3 routing, widths 64 / 128 / 96 / 160 (hidden, dense, expert, shared), vocab 352 (the tiny tokenizer fixture's size, so one directory can run end to end), RoPE base 10000, `rms_norm_eps` 1e-12. The router bias is nonzero, norm rows are not 1, residual gates reach ±12, and expert 5 of layer 2 is all zero.
The expert matrices are random E2M1 nibbles with E8M0 scales, so the BF16 and MXFP4 checkpoints hold the same numbers exactly; every other matrix is rounded to BF16 once. `reference/f32` is a float32 forward on those values, `reference/bf16` the BF16 run of the released checkpoint (matrices bfloat16, norms, router, gates and embedding float32).

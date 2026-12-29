# Ergo reference fixtures

Regenerate [Ergo fixtures](../../tests/HartsyInference.LLM.Tests/Fixtures/Ergo) offline.

| Script | Reference | Output |
|---|---|---|
| `make_tiny.py` | transformers `ErgoForCausalLM` at commit `b5345886ab5aeb7e58397a928ca225633a2f4b0c` (PR 51575; release v5.25.0 is `100a003cfc8854ef2d743c259304ae05d4b97b1e`) | `Fixtures/Ergo/tiny/{bf16,mxfp4,reference}`: a tiny checkpoint in Amazon's native layout (both repo layouts) and per-layer, logits and cached-decode dumps |
| `make_tokenizer_fixtures.py` | HuggingFace `tokenizers` 0.19.1 | `tokenizer_tiny.json`, `tokenizer_tiny.cases.json`, `tokenizer_real.cases.json` |

```powershell
py -3.12 -m venv --system-site-packages ergo-ref-venv     # reuses a host torch
ergo-ref-venv\Scripts\python.exe -m pip install https://github.com/huggingface/transformers/archive/b5345886ab5aeb7e58397a928ca225633a2f4b0c.zip
```

`make_tiny.py` needs torch, safetensors, numpy and the pinned transformers with `CUDA_VISIBLE_DEVICES=-1`. The two case generators use `tokenizers` and `jinja2` respectively.

The 8-layer model has global layers 3 and 7, top-3 routing and an all-zero expert 5 in layer 2. E2M1 values with E8M0 scales make expert weights identical across BF16 and MXFP4. Other matrices round to BF16 once. Compare F32 and BF16 runs separately. The latter retains F32 norms, router, gates and embedding.

For real weights, `check_packing.py` range-reads an expert to compare the formats. `layer_stream.py` streams selected experts for one F32 layer. `reference_stack.py` runs the stack. Check layer cosines, maximum error and argmax with `compare.py --reference REF --engine DIR --bound 0.999`.

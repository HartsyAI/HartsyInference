# Hy4 Flash tiny CPU fixture

[dump_tiny_reference.py](dump_tiny_reference.py) uses three layers and the pinned Transformers classes.
Run in an isolated environment from the repository root.

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch numpy safetensors "transformers[torch,vision] @ git+https://github.com/huggingface/transformers.git@eb1d5db464b0df81793f914849142e9b82e056c7"
python tests/python-reference/hy4_flash/dump_tiny_reference.py --out /tmp/hy4_flash_tiny
```

[Committed data](data/) came from a CPU image on 2026-11-24. Retain its manifest and shared `tiny_config.json`.
A dump made with `--allow-unpinned` cannot replace the reference.

- Text covers full forward, 37-token prefill and three cached steps. The image case inserts a tiny tower span mid-sequence.
- `--engram-fp8` uses the same weights. [Engram fixtures](data/engram_fp8/) isolate the in-layer FP8 round trip
  with config, inputs and layer 0 and 1 outputs.

"""PyTorch SDPA on the FastFrames S self-attention shape, beside the engine's `prefix-attention` runner.

q = 1560 tokens over a key prefix of 1560 to 31200 tokens, 12 heads, head dim 128, no mask. Each backend PyTorch has (flash,
memory-efficient, cuDNN) is timed with CUDA events, median of 20 after 3 warm-up calls, and reported in ms and in TFLOPs
(4 * heads * q * kv * dim per call). A backend this build or card does not have prints n/a.

Usage: python prefix_attention_torch.py [f16|bf16]
"""
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HEADS, DIM, QUERY = 12, 128, 1560
LENGTHS = (1560, 7800, 15600, 31200)
BACKENDS = (("flash", SDPBackend.FLASH_ATTENTION), ("efficient", SDPBackend.EFFICIENT_ATTENTION),
            ("cudnn", SDPBackend.CUDNN_ATTENTION))


def median_ms(q, k, v):
    for _ in range(3):
        F.scaled_dot_product_attention(q, k, v)
    torch.cuda.synchronize()
    times = []
    for _ in range(20):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        F.scaled_dot_product_attention(q, k, v)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def main():
    dtype = torch.bfloat16 if len(sys.argv) > 1 and sys.argv[1] == "bf16" else torch.float16
    print(torch.cuda.get_device_name(0), "torch", torch.__version__, "cudnn", torch.backends.cudnn.version(), dtype)
    for kv in LENGTHS:
        q = torch.randn(1, HEADS, QUERY, DIM, device="cuda", dtype=dtype)
        k = torch.randn(1, HEADS, kv, DIM, device="cuda", dtype=dtype)
        v = torch.randn(1, HEADS, kv, DIM, device="cuda", dtype=dtype)
        row = [f"kv {kv}"]
        for name, backend in BACKENDS:
            try:
                with sdpa_kernel(backend):
                    ms = median_ms(q, k, v)
                row.append(f"{name} {ms:.3f} ms {4 * HEADS * QUERY * kv * DIM / ms / 1e9:.1f} TF")
            except RuntimeError:
                row.append(f"{name} n/a")
        print("\t".join(row))


if __name__ == "__main__":
    main()

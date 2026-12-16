"""Golden digest for the NVFP4 GGUF codec: a line-by-line transcription of ggml's `dequantize_row_nvfp4` and `ggml_ue4m3_to_fp32`.

    python nvfp4_reference.py

Source: ggml-org/llama.cpp @ 66a3b01b0a243f119b144abfa7122b1677ea9114 (the commit Haru's `haru_llama` builds), ggml/src/ggml-quants.c,
ggml/src/ggml-impl.h and ggml/src/ggml-common.h (`block_nvfp4`, `kvalues_fp4`); the three functions are unchanged on master @ ef7927ca.
Prints the SHA-256 of the dequantized stream of 512 blocks: for every UE4M3 byte two blocks (the four sub-blocks of a block carry four different scale bytes, scale + 61 * s), the nibble codes of the two covering every code in every position class.
"""

import hashlib
import math
import struct

KVALUES = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]


def ue4m3_to_fp32(x: int) -> float:
    if x == 0 or x == 0x7F:
        return 0.0
    exp = (x >> 3) & 0xF
    man = x & 0x7
    raw = math.ldexp(float(man), -9) if exp == 0 else math.ldexp(1.0 + man / 8.0, exp - 7)
    return struct.unpack("<f", struct.pack("<f", raw * 0.5))[0]


def dequantize_block(d, qs):
    y = [0.0] * 64
    for s in range(4):
        scale = ue4m3_to_fp32(d[s])
        for j in range(8):
            q = qs[s * 8 + j]
            y[s * 16 + j] = struct.unpack("<f", struct.pack("<f", KVALUES[q & 0x0F] * scale))[0]
            y[s * 16 + j + 8] = struct.unpack("<f", struct.pack("<f", KVALUES[q >> 4] * scale))[0]
    return y


def blocks():
    for scale in range(256):
        for variant in (0, 8):
            d = [(scale + 61 * s) & 255 for s in range(4)]
            qs = [((j + s + variant) & 15) | (((j + 8 + 3 * s + variant) & 15) << 4) for s in range(4) for j in range(8)]
            yield d, qs


def main() -> None:
    raw = bytearray()
    out = bytearray()
    for d, qs in blocks():
        raw += bytes(d) + bytes(qs)
        out += struct.pack("<64f", *dequantize_block(d, qs))
    print("blocks", len(raw) // 36)
    print("input sha256", hashlib.sha256(raw).hexdigest())
    print("output sha256", hashlib.sha256(out).hexdigest())


if __name__ == "__main__":
    main()

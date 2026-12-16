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


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def fp32_to_ue4m3(x: float) -> int:
    """ggml_fp32_to_ue4m3 (ggml-impl.h): round-half-up on the fourth mantissa bit, clamped to 448, 0x7E for the top codes."""
    if not (x > 0.0):
        return 0
    x = f32(min(x, 448.0))
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    exp = ((bits >> 23) & 0xFF) - 127
    man = (bits >> 20) & 0x7
    ue_exp = exp + 7
    if ue_exp <= 0:
        sub = int(f32(x * 512.0) + 0.5)
        if sub > 7:
            sub = 7
        return sub if sub >= 1 else 0
    if ue_exp >= 15:
        return 0x7E
    ue_man = man + ((bits >> 19) & 1)
    if ue_man > 7:
        ue_man = 0
        ue_exp += 1
        if ue_exp >= 15:
            return 0x7E
    return (ue_exp << 3) | ue_man


def quantize_blocks(values):
    """quantize_row_nvfp4_ref: float32 values (a multiple of 64 long, one row) to block_nvfp4 bytes (36 per 64 values).

    best_index_mxfp4 keeps the first of equal errors (strict `<`), which numpy's argmin does too."""
    import numpy as np

    x = np.asarray(values, dtype=np.float32).reshape(-1)
    if x.size % 64 != 0:
        raise ValueError("a row must be a multiple of 64 values")
    kvalues = np.array(KVALUES, dtype=np.float32)
    out = bytearray()
    for block in x.reshape(-1, 64):
        scales = bytearray()
        qs = bytearray()
        for sub in block.reshape(4, 16):
            amax = np.float32(0.0)
            for v in sub:
                if amax < abs(v):
                    amax = abs(v)
            ue = fp32_to_ue4m3(float(np.float32(amax) / np.float32(6.0)))
            scales.append(ue)
            d = np.float32(ue4m3_to_fp32(ue))
            for j in range(8):
                x0 = int(np.argmin(np.abs(kvalues * d - sub[j])))
                x1 = int(np.argmin(np.abs(kvalues * d - sub[8 + j])))
                qs.append(x0 | (x1 << 4))
        out += scales + qs
    return bytes(out)


def dequantize_blocks(data):
    """dequantize_row_nvfp4 over a byte string of whole blocks, as float32 (the arithmetic of `dequantize_block`)."""
    import numpy as np

    out = np.empty(len(data) // 36 * 64, dtype=np.float32)
    for i in range(len(data) // 36):
        out[i * 64 : (i + 1) * 64] = dequantize_block(data[i * 36 : i * 36 + 4], data[i * 36 + 4 : (i + 1) * 36])
    return out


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

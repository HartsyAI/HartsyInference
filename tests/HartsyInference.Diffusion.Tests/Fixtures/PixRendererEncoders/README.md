# PixRenderer CPU reference fixtures

Two compressed JSON files hold shapes and outputs only. PyTorch 2.6.0, one CPU thread, F32, one full sequence per pass.
The reference implementation is [encoders.py at 573aeb68](https://github.com/Enderfga/PixRenderer/blob/573aeb6800fb990bac25380843b2f290cd4667fd/pixrenderer/models/encoders.py).

- Contiguous RGB `[1,3,T,32,48]`, T=1 for appearance or 13 for structure. Flat input `i` is `((187*i % 257) - 128) / 128`.
- Tiny widths `(4,8,16)`. Sort state keys ordinally. For zero-based key `j` set element `i` to
  `((73*i + 47*j) % 257 - 128) / 1024`. Add one to norm weights and set short-time kernels to 0.5.
- Released widths use pinned
[structure](https://huggingface.co/Enderfga/PixRenderer/blob/92099874e25272a07c62406d8531c301e4859f21/streaming/structure_encoder.safetensors)
  or [appearance](https://huggingface.co/Enderfga/PixRenderer/blob/92099874e25272a07c62406d8531c301e4859f21/encoders/appearance_encoder.safetensors)
  weights. Set `HARTSY_PIXRENDERER_STRUCTURE` and `HARTSY_PIXRENDERER_APPEARANCE` to the respective paths.
- Flatten `[1,48,ceil(T/4),2,3]` into `tiny` or `released`. Compare every value across temporal chunk boundaries.

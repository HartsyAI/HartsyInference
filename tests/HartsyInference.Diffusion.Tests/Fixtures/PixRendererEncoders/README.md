# PixRenderer encoder CPU references

The two compressed JSON files contain output values and the tiny tensor shapes. No weights are included.
The reference implementation is [encoders.py at 573aeb68](https://github.com/Enderfga/PixRenderer/blob/573aeb6800fb990bac25380843b2f290cd4667fd/pixrenderer/models/encoders.py).
I used PyTorch 2.6.0 CPU F32 with one thread and a single forward pass on each complete sequence.

* Input is contiguous RGB `[1,3,T,32,48]` with one appearance frame or 13 structure frames.
  Element `i` is `((187*i % 257) - 128) / 128`.
* For the tiny cases, instantiate the corresponding encoder with `dims=(4,8,16)`.
  Enumerate the state dictionary keys in ascending ordinal order. For zero-based key index `j`,
  set the tensor's flat element `i` to `((73*i + 47*j) % 257 - 128) / 1024`.
  Add one to norm weights. Set short-time kernels to 0.5.
* For the released cases, instantiate the original widths. Load the pinned
  [structure](https://huggingface.co/Enderfga/PixRenderer/blob/92099874e25272a07c62406d8531c301e4859f21/streaming/structure_encoder.safetensors)
  or [appearance](https://huggingface.co/Enderfga/PixRenderer/blob/92099874e25272a07c62406d8531c301e4859f21/encoders/appearance_encoder.safetensors)
  state into the F32 module. Set `HARTSY_PIXRENDERER_STRUCTURE` and `HARTSY_PIXRENDERER_APPEARANCE` to those file paths
  to run the opt-in integration tests.
* Flatten the output along `[1,48,ceil(T/4),2,3]` and store as `tiny` or `released`.
  The native tests compare all values after slicing the temporal axis at multiple chunk boundaries.

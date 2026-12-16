# Unlimited-SVG architecture and evidence

Unlimited-SVG (`baidu/Unlimited-SVG`) reads one picture and writes SVG text. It is a DeepSeek-OCR-family model: the picture goes
through a two-stage vision tower, a linear projector turns the tower's rows into decoder embeddings, and a 12-layer DeepSeek-V2
decoder writes the document greedily. Catalog id `unlimited-svg`, text service, CLI `hartsy text -m unlimited-svg --image pic.png`
(the reply is saved as `.svg` when it is one well-formed document), HTTP `POST /v1/chat/completions` with `"model": "unlimited-svg"`
and one `image_url` part (a data URI) in the user message: `choices[0].message.content` is the cleaned SVG and `hartsy_reply` carries
the text as the model wrote it (`raw_text`) and a line for everything the cleaning removed. Streamed and one-shot requests return the
same cleaned text. Build status is in [LLM status](../Checklists/MODEL_STATUS_LLM.md).

## Pins

| What | Pin |
|---|---|
| Weights | `baidu/Unlimited-SVG` @ `cc45db73d62f570bc36e40fbee094ef09b132a2f`, ungated, **MIT** (the repo's `LICENSE`, sha256 `574897fbc28338fab9e68c92e2ee17b5a011e0e7dca3dab94974a1db80863c56`) |
| `model-00001-of-000001.safetensors` | 6,672,547,088 B (BF16), sha256 `d37b9687838eebfd01cb672ef35257e4aa8cddb3b43418545e4f3499b82f8282` |
| `config.json` | sha256 `3e2add1fd92fdb163f02be3af1ae9b765f3e1bf3cd018ea0b6fbce9207ca3f7f` |
| `tokenizer.json` | sha256 `1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad` |

The other support files and their hashes are in `UnlimitedSvgCatalog`. The model is served as released; the catalog row is
`ValidationPending` until the open items below are closed.

## Shape

| Part | What it is |
|---|---|
| Tower | SAM ViT-B (windowed relative-position attention, neck, two strided convolutions) then CLIP-L on SAM's tokens; 16x downsampling; linear projector. The picture is padded square to **2048 px** (alpha flattened on white); 1,057 image rows (the model card's count; `config.json`'s `candidate_resolutions` lists only 1024) |
| Prompt | Fixed: `<image>` and the text `SVG:`; 1,060 tokens with the image rows. No system message, history, tools, stop strings, `min_p` or penalties: each is refused by name before the weights load |
| Decoder | DeepSeek-V2 text model, 12 layers, plain multi-head attention (no MLA); layer 0 dense, layers 1-11 MoE with 64 routed experts (top 6, softmax scores, no renormalisation) and 2 shared experts |
| Reply | Greedy, up to 30,000 tokens (the CLI and API fill that limit when the caller sets none). The text service returns the first well-formed `<svg>` of the reply, parsed as XML with DTDs refused and nothing fetched, then rebuilt from an element and attribute allow-list (no scripts, event handlers, `foreignObject`, external references). **The SVG is untrusted text: the engine never runs it** |

Upstream also sets `no_repeat_ngram_size=20`; the engine has no counterpart, so a reply that loops until the token limit is possible
and is not guarded.

## Reference and evidence (2026-12-16)

Reference: `hartsy-ref:cpu` (Python 3.12, torch 2.7.1 CPU, transformers 5.25.1, `--network none`, nothing installed on the host), the
tower being upstream's `deepencoder.py` unchanged in F32. Upstream's released decoder code needs transformers 4.46.3 and does not
import under 5.25.1, so the F32 reference decoder is a standalone transcription of the DeepSeek-V2 text model
(`tools/parity/dump_unlimited_svg_teacher_forced.py`); the released code ran in a second image (transformers 4.46.3, BF16,
`tools/parity/dump_unlimited_svg_released_decoder.py`). Say which reference a number is against.

| Check | Result |
|---|---|
| Free generation, RTX 3060 12 GB, CUDA, 2048 px | 263 tokens, reply ends `</svg>` + EOS; the same 263 tokens with exact GEMM, teacher-forced or free-running |
| Upstream (F32 transcription) teacher-forced over the prompt and our 263 tokens | argmax equals our token at **263 of 263** positions; top-1 logit difference (exact GEMM vs upstream) median 0.003, worst 0.30 |
| Tower against the F32 reference | normal CUDA median 5.2e-4, worst 1.7e-1 (row 482); exact GEMM median 1.5e-5, worst 2.5e-3 |
| Step logits (8 steps, relative L2) | normal CUDA 3.4e-4 to 3.9e-2; exact GEMM 5.0e-5 to 3.7e-2; argmax equal at all 8 |
| The 3.7e-2 step | a router near-tie, not a bug: layer 8, step 2, the 6th and 7th expert probabilities differ by 1.9e-5; the reference with the 7th expert taken moves by 3.68e-2, and our exact-GEMM logits are 5.7e-4 from that |
| Released decoder code, BF16 | median top-1 logit difference 0.25 against the transcription in BF16 (BF16 against F32 alone: 0.16); differing argmax only at positions 77, 137 and 139 (digit near-ties) |
| Tower parts on the device (`VitSharedPartsGpuTests`, bound 1e-4) | 11 of 11 on CUDA and Vulkan; worst CUDA CLIP 2.6e-6, SAM 1.3e-5; Vulkan 2.9e-6 and 1.6e-5 |

Not run: speed against upstream on the same card (upstream's 2048 px global attention does not fit the 3060), the 20-gram guard,
the released decoder in F32 (about 15 GB), Vulkan end to end, two requests in a row on 12 GB, a reply that reaches the token limit.

### Time and memory

Three pictures through the CLI (`hartsy text -m unlimited-svg --image pic.png -b cuda`) on the RTX 3060: about 30 s each, peak VRAM
**8.34 GiB** (the weights plus the tower's transient rows; the tower leaves the card before the long decode).

## What the pictures show

The pictures are drawn from scratch by `tools/parity/make_unlimited_svg_pictures.py` (Pillow's bundled font, no outside image; 1024 px,
white background). The prompt is fixed and decoding is greedy, so there is no seed: the same picture and weights give the same text on
the same device.

| Picture | What it holds | Result |
|---|---|---|
| `icon` | rounded blue badge, white check mark, orange dot | near exact |
| `logo` | green circle with a white triangle, the word "Nordic", the line "BAKERY & CAFE" | "Nordic" right; "&" came out as "S"; the circle became a blob |
| `curves` | yellow sun, a brown Bezier branch with four green leaves, a teal sine wave | shapes and positions right; the brown branch came out green |

**Limits stated in the product:** shapes and large text come out close to exact. Circles in logos can bend, "&" can become "S", and a
shape next to another can take over its colour. Do not rely on a logo, a small text or a colour being exact.

## Open items

- Speed against upstream on a card where upstream fits (2048 px global attention does not fit 12 GB).
- The repeated-20-gram guard; the released decoder in F32; Vulkan end to end; repeated requests on 12 GB; a reply at the limit.
- Status moves from `ValidationPending` once the first two are closed or ruled out.

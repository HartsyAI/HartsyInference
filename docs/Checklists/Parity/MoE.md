# DeepSeek-V4.1, Hy4, Maxwell and Sage

[Parity index and scope](../PARITY_VERIFICATION.md)

## DeepSeek-V4.1-Flash full-depth structural oracle

🔬 (2026-10-08, pinned `dba1be0a`, CPU)

**Structural parity at all 40 layers, teacher-forced, not verified.** The unmodified upstream `model.py` runs the real checkpoint through lazy shims (`lazy_checkpoint.py`, routed experts and Engram rows read by byte range) in a structural mode: float32, GEMM-input activation quantization removed, exact softmax, and the FP8/FP4 cache round trip removed too.

The host reference (CPU, F32, Stored residency, this branch's per-token expert execution) replays the oracle's greedy tokens. Prompt `[BOS] + "The capital of France is"` (6 tokens), prefill plus 3 decode steps.

Gates were fixed before the 4-layer runs and reused here: block relL2 <= 2e-3 (strict, before any routing near-tie), logits cosine >= 0.9999 and relL2 <= 2e-3, argmax equal, top-10 overlap >= 9.

The near-tie handling was added after the 1300-token run failed a cache gate, so its margin threshold (1e-5) was chosen from the observed margins, not fixed in advance.

Result (`RealLayers_MatchTheUpstreamModel`, 40 layers, 16 min 12 s on this branch's code; the batched build of PR #311 gives byte-identical dumps: 1144 files over the prefill and three decode steps, none different): prefill worst block relL2 2.2e-6 (sublayer 1.5e-5), final hidden relL2 2.7e-6, logits relL2 5.8e-6 cosine 1.000000, argmax 11111 equal, top-10 10/10; decode steps 1-3: argmax 16, 660, 270 equal to the oracle, worst block relL2 1.7e-5, logits relL2 <= 5.2e-6, top-10 10/10.

One expert-selection disagreement in the whole run, at layer 36 token 0: the 6th and 7th biased gate scores are equal in float32 (about 32.7636, where one float32 step is 3.8e-6, larger than the unbiased scores of the candidates, about 1e-5), so the boundary is a rounding tie between experts whose weights are about 1e-5; the block output moves by 6e-7 relL2.

The same 40-layer structure was also run for 16 decode steps (17 positions, the same 6-token prompt): argmax equal to the oracle at all 17 positions, top-10 10/10 at every position, logits relL2 at most 9.2e-6 (cosine 1.000000), worst block relL2 1.9e-5.

This is a teacher-forced replay on the oracle's own tokens, not a separate free-running run: equal argmax at every step implies that a free-running host would produce the same 16-token continuation ("Paris. In the course of history, ..."), but that free-running run was not performed.

Scope: no tilelang kernels, no bf16 numerics, no GPU. A 256-token prompt at all 40 layers (prefill plus 2 teacher-forced steps, 2026-10-08, 1 h 19 min on the host) also passes, and it is the first run that evicts the 128-token sliding window: prefill worst block relL2 5.5e-5 (the last four layers, after exact float ties in the expert selection), final hidden relL2 8.2e-6, logits relL2 5.1e-6 with cosine 1.000000, argmax 19 equal, top-10 10/10; steps argmax 2304 and 18 equal, worst block relL2 1.3e-5, top-10 10/10; window cache relL2 6.5e-6 at most, compressed caches 3-4e-6.

Expert selection: three exact float ties in the prefill (margin 0.0) and two downstream flips, none unexplained; no disagreements in the steps.

A 1300-token prompt at 4 layers passes the same structural check, with one near-tie disagreement at layer 0 token 1128 (margin 9.5e-7) that propagates to one later token and nothing unexplained. Not verified until the GPU kernels and prompts beyond 256 tokens at full depth are recorded.

## DeepSeek-V4.1-Flash real weights

🔬 (2026-10-07, pinned `dba1be0a`)

**Slice-verified, not model-verified.** CPU host reference, weights kept stored. (1) Ten row windows of real tensors (FP8 `layers.0.attn.wkv`, `layers.0.attn.wo_a`, `layers.2.attn.wq_b`, `layers.1.engram.wkv`; MXFP4 `layers.0.ffn.experts.0.w1/w2` and `experts.383.w3`; BF16 `embed` rows 0-8 and 129272-129280, `layers.2.attn.compressor.wgate`) decode with maxDiff 0 against a torch decode that reads the shards directly (`DeepSeekV41RealWeightsTests.RealTensorSlices_*`, `dump_real_slices.py`).

(2) Three layers (0 SWA-only attention, 1 Engram, 2 compressor+indexer) prefill 6 tokens and decode 1 with finite hidden states and logits, 3 GiB RSS; warm: prefill 5.2 s, decode 0.7 s, logits 0.3 s.

(3) Full 40-layer run (2026-10-08, `DSV41_FULL_RUN=1`, `FullDepth_PrefillGivesFiniteLogitsAndGreedyTokens`, 20 GB systemd cap): load 7.9 s, prefill of 6 tokens 693 s, then 8 greedy steps at 44-168 s/token, reported peak RSS 21 GiB; logits finite and the continuation of "The capital of France is" reads " Paris.

In the course of history,". Single prompt, plausibility only; the RSS figure probably counts reclaimable mapped pages and was not cross-checked against cgroup anonymous memory.

(4) Layer 0 against the UNMODIFIED upstream `model.py` on the same real weights (2026-10-08, CPU, pure-torch ports, `dump_real_layers.py` + `DeepSeekV41RealWeightsTests.RealLayers_MatchTheUpstreamModel`; layer 0 is SWA attention plus the 384-expert MXFP4 MoE).

Same ids `[0,671,6102,294,8760,344]` from the tokenizer on both sides. **exact** (float32, GEMM-input activation quantization removed, exact softmax, KV latent quantization kept as the host models it; gates fixed beforehand: hidden relL2 <= 2e-3, logits cosine >= 0.9999, same argmax; regression guards added after the first run: top-10 overlap >= 9, logits relL2 <= 2e-3, raw block-output relL2 <= 2e-3): hidden relL2 4.3e-6, logits relL2 2.8e-6, cosine 1.000000, argmax 62063 equal, top-10 overlap 10/10; every sublayer (attention in/out, FFN in/out, block output) is at 1e-6 to 1e-5.

**ports** (bf16 and the ports as the model calls them, FP8 activation quantization included; sanity gates cosine >= 0.95 and, added after review, relL2 <= 0.2 on block output, hidden and logits): hidden relL2 2.0e-2, cosine 0.9998, argmax equal, top-10 overlap 9/10, which is the envelope of the GEMM-input activation quantization the host does not model.

The first exact run missed the gate at 1.0e-2 because the oracle shim also dropped upstream's in-place KV latent quantization, which the host models; the oracle was fixed, the gate was not changed.

**Not done here** (layers 1 to 39 are now covered by the full-depth structural row above, which is a different mode and a 6-token prompt): free-running greedy-token agreement, the upstream kernels on Hopper/Blackwell (the ports are not checked against tilelang), GEMM-input FP8/FP4 activation quantization in the host, any speed work (CPU host reference only).

## DeepSeek-V4.1-Flash DSpark past the window, 160-token real prompt

🔬 (2026-10-09, pinned `dba1be0a`, CPU, structural)

**The draft head matches the unmodified upstream on the real checkpoint past the 128-token window; the target's decode tap at position 160 is the weakest number, and it is not explained.** `DeepSeekV41DSparkTests` (stages) and `DeepSeekV41DSparkChainTests` (chain), gated, oracle from `dump_real_dspark.py --max-prompt-tokens 160` (seeded random prompt ids after the six fixed ones, so the window wraps).

The three draft stages agree with upstream at relL2 at most 8e-6 for attention, feed-forward and output, and the draft ids equal upstream's exactly (223, 33870, 223, 33870, 201, 361); the logits agree at 1.8e-6 and the confidences within 2.6e-5.

The chain from the C# target's own taps reproduces the ids exactly, with logits at relL2 5.4e-4 and confidences within 6.8e-4. Its prefill tap is at relL2 1.3e-5 and its decode tap at 1.24e-3, which passes the 2e-3 gate but is about 260 times the 6-token run's 4.8e-6.

One candidate is a routing near-tie in the target at that position; it was not checked. Gates fixed before the run, unchanged. Not done: free-running generation, EOS, GPU. Not verified.

## DeepSeek-V4.1 confidence scheduler on a synthetic objective

🔬 (2026-10-08, CPU, synthetic)

**Algorithm 1 matches brute force on the paper's objective wherever that objective is unimodal; not verified on a real engine profile or real confidences.** `ConfidenceSchedulerTests`: over 400 seeded synthetic profiles and confidence sets, at least 100 unimodal cases agree with an independent brute-force maximum of Θ(l) = (1 + Σ a_j) · SPS(1 + l); a jagged profile stops at its first dip, where brute force goes on (the section 5.2 gap, not implemented); a mutation without the early stop and one with per-position survival each fail the gate.

Proposer tests: a scheduler that verifies nothing keeps plain greedy decoding exact, and a flat profile keeps the whole block. Not done: measuring SPS on the deployment, sequential temperature scaling and its fitter, the section 5.2 global search, admission across requests (PR 18), GPU. Not verified.

## DeepSeek-V4.1 DSpark proposer on a synthetic model

🔬 (2026-10-08, CPU, synthetic)

**Drafts match upstream at every decode position, and greedy speculation with the proposer equals plain greedy decoding; not verified on real weights.** `DeepSeekV41DSparkProposerTests`: the proposer's drafts equal upstream's ids at positions 11 to 16 (past the 8-token window), with the state built the way the engine builds it; greedy speculation with the proposer reproduces plain greedy decoding for prompts of 6, 9 and 11 tokens over 12 tokens, with drafted rounds asserted.

The identity holds whatever the drafts are, so the drafts test is the one that pins the proposer; a mutation that drafts from the previous row fails only that test. Not done: acceptance statistics and the confidence scheduler (PR D), EOS truncation, the real-weights round, GPU. Not verified.

## DeepSeek-V4.1 DSpark draft on a synthetic model

🔬 (2026-10-08, CPU, synthetic, seeded random draft weights)

**The DSpark head matches the unmodified upstream on a synthetic model at every decode step; not verified on real weights.** `DeepSeekV41DSparkFixtureTests` (ungated, `dump_dspark_fixture.py`): the target's taps for layers 3, 4 and 5 reproduce upstream's main hidden states at every position within 1e-3; a draft seeded afresh at each decode position from the committed rows reproduces the upstream draft ids exactly, with logits and confidences within 1e-3, at positions 11 to 16 (past the 8-token window); the same drafts come out from the target's own taps.

The weights are random, so acceptance means nothing here. Not done: the Engram tap placement (no tap layer has Engram in this model), the proposer loop, the confidence scheduler, EOS truncation, GPU. Not verified.

## DeepSeek-V4.1-Flash DSpark target taps and draft chain

🔬 (2026-10-08, pinned `dba1be0a`, CPU, structural)

**The C# target feeds the draft head; not verified.** `DeepSeekV41DSparkChainTests` runs the full 40-layer C# backbone on the oracle's 6-token prompt and one decode step.

The hc-mean entry streams of layers 37, 38 and 39 (after Engram, before attention; upstream's `main_hidden`) agree with the oracle at relL2 5.1e-7 for the prefill and 4.8e-6 for the decode.

The draft chained from those taps reproduces the oracle ids exactly (11111, 16, 455, 12734, 6102, 344), with logits at relL2 2.2e-6 and confidences within 2.3e-5. Gates fixed before the run: taps relL2 at most 2e-3, ids exact, logits relL2 at most 2e-3, confidence within 2e-3.

Not done: free-running generation (one decode step), the window past 128 positions, the proposer loop, GPU paths. Not verified.

## DeepSeek-V4.1-Flash DSpark draft forward

🔬 (2026-10-08, pinned `dba1be0a`, CPU, structural)

**Forward parity with the unmodified upstream `forward_spec`, one decode step, not verified.** The real `mtp.0-2` stages run on a 6-token prompt's hidden states (`DeepSeekV41DSparkTests`, oracle from `dump_real_dspark.py`).

Each stage's attention, feed-forward and output agree at relL2 at most 5e-6; the logits at 1.8e-6; the confidences within 2.7e-5; the greedy draft ids equal (11111, 16, 455, 12734, 6102, 344). Gates fixed before the run: ids exact, stage and logits relL2 at most 2e-3, confidence within 2e-3.

Not done: the window past 128 positions, the proposer loop with KV rollback, the confidence scheduler and fitter, drafting above temperature 0, GPU. Not verified.

## DeepSeek-V4.1 speculative scorer on the host model

🔬 (2026-10-08, CPU, synthetic)

**Greedy speculation equals plain greedy decoding on the synthetic V4.1 model, token for token; not verified on real weights.** `DeepSeekV41SpeculativeScorerTests`: the scored rows equal the per-token logits exactly for prompts of 1 to 11 tokens and drafts of 1 to 4; greedy speculation with the prompt-lookup proposer matches plain decoding token for token: 24 tokens (prompt 11, draft 4), and 16 tokens for prompts of 6, 9 and 11 with draft limits 1, 3 and 6, with drafted rounds asserted at prompt 11.

The first attempt diverged at a top1-top2 margin of 1.6 (not a near-tie): the rollback replayed the kept prefix as one chunk, and the reference's chunked prefill and per-token decode are not arithmetically equivalent (upstream itself differs from its 11+2 decode by 0.65 at the 13th row of this fixture, while the 12th row agrees to 1e-6).

The replay now follows the history's own call structure. Work, counted in block passes: a call whose context is already held runs only its draft, and a rejection replays the kept prefix once. Not done: real weights, the DSpark proposer, the in-place truncation that would make a rollback cheaper than a replay, GPU. Not verified.

## DeepSeek-V4.1 speculation contract

🔬 (2026-10-08, CPU, synthetic)

**Exact rejection sampling and the loop, synthetic evidence only.** Chi-square exactness at 1e6 trials for stochastic and deterministic proposals (`RejectionSamplerTests`); greedy speculation equals plain greedy decoding token for token (`SpeculativeLoopTests`); the first token of a drafted round equals the plain sampler's (two-sample chi-square, 1e5 trials, top-k 4, temperature 0.9); two deliberately broken samplers fail the statistical tests.

Not done: a real model in the loop (the toy scorer is stateless, so KV rollback is not exercised), DSpark (PR 17), GPU. Not verified.

## DeepSeek-V4.1-Flash vision tower + aligner

🔬 (2026-10-08, pinned `dba1be0a`)

**Tower and aligner agree with the unmodified upstream `vision.py`; the image pipeline is not built.** CPU F32 host reference (`DeepSeekV41VisionTower`, `DeepSeekV41Aligner`, loaded by `DeepSeekV41VisionLoader` from the official BF16 shards 1 and 2, where BF16 widens exactly) against upstream `ViT` and `Aligner` run in float32 on the same widened weights (`dump_real_vision.py` + `DeepSeekV41VisionRealWeightsTests`, `DSV41_VISION_ORACLE`).

Inputs are seeded random patches in [-1, 1]: a 28x28 grid (10x10 tokens) and a 17x23 grid (6x8 tokens, which pads); 8 CPU threads.

Gates fixed before the run: aligner-output cosine >= 0.9999 (the project bar says correlation; Pearson was added at the same bar after the first run), and for every stage relL2 <= 1e-3 and maxAbs <= 1e-3 of the stage maximum.

Measured (28x28 / 17x23): aligner output cosine and Pearson correlation 1.00000000, relL2 2.8e-6 / 1.8e-6, maxAbs 1.4e-6 / 6.6e-7 on values up to 0.71; patch embedding 2.4e-7; blocks 3e-7 to 4.1e-6 / 2.4e-6, last block 7.1e-6 / 3.3e-6; final norm 4.2e-6 / 2.6e-6; `image_start`, `image_end` and `image_newline` bit-exact.

The residual stream's largest value jumps from 2.7 after block 11 to 554 after block 12 and reaches 1404 after block 31, so block maxAbs is about 2e-3 (6e-2 at the last block) while relL2 stays near 4e-6.

Small seeded fixture (`vision_tower.json`: dim 32, 2 heads, 2 layers, patch 2, odd grids that pad; the dumper checks it moves the output by relL2 0.84 to 1.2 under a swapped row/column rotary, an interleaved rotation, no rotation or a kernel-major fold): every tower and aligner stage within 1e-6 relL2 against a 1e-4 gate; the 2D rotary table within 6e-8 of upstream; breaking the row/column order or the fold order in C# fails 14 and 9 tests.

**Not done:** image preprocessing (`image_processor.py`), splicing the embeddings into the language model, `bias_vl` routing, Engram dead tokens, patches from a real image, bf16 production numerics (upstream runs this tower in bf16; this is the float32 reference), `IBackend.GeluErf` is the 1.5e-7 Abramowitz-Stegun approximation (not isolated from the aligner stage), GPU and Vulkan paths, speed (28x28 encodes in 11 s on 8 contended threads).

## Hy4 Flash compressed indexer and key map

🔬 (2026-11-24 run; re-verified 2026-11-26 at `2e10983ee`, Hy4 tests passing; exact run commit not recorded; CPU F32, tiny random config)

**The C# group indexer recalls the keys the Hugging Face `HYV4FlashCompressedIndexer` kept; the real model has not run.** Reference: transformers PR 50903 at `eb1d5db464b0df81793f914849142e9b82e056c7` (unmerged), run by `tests/python-reference/hy4_flash/dump_tiny_reference.py` in the `hartsy-ref:cpu` image (torch CPU, F32), 3 layers, hidden 48, 40 tokens, `index_topk` 16, kpool 4, 8 indexer heads. `Hy4FlashHfDumpTests`: per-token keys within 1e-4 of the HF output (max difference 6e-7 in the Python recomputation), recalled-key sets equal on 79 of 80 queries (layers 0 and 1), the 80th differs only by an exact tie of all candidate scores, where torch top-k order is undefined; the dumped checkpoint maps key for key and shape for shape under `Hy4FlashWeightMap`.

Attention, MoE, hyper-connections, Engram, vision and logits are compared in the text-model and vision rows below. Limitations: random weights, one sequence, ties at one query.

## Hy4 Flash Engram layer

🔬 (2026-11-24 run; re-verified 2026-11-26 at `2e10983ee`, Hy4 tests passing; exact run commit not recorded; CPU F32, tiny random config)

**The C# Engram layer matches the Hugging Face `HYV4FlashEngramLayer` output at max absolute difference under 1e-4 on a 40-token text sequence and a 24-token sequence with an image span; the real model has not run.** Reference: transformers PR 50903 at `eb1d5db` (unmerged) in the `hartsy-ref:cpu` image, float32, hash multipliers redrawn from `max(lookup_table)+1` of a many-to-one token map, pad ids mid-sequence and ids past the map, image placeholders masked. `Hy4FlashEngramTests`.

The fp8 row round trip matches torch `float8_e4m3fn` on 5 vectors (scales 1e-5 to 40).

Also: the fp8 embedding round trip inside the layer matches a second HF reference run with `engram_fp8_embedding` on (max difference 1e-6; without the round trip the difference is 1.8e-2), and BF16-stored gains, biases, scales and projections give the same residual as their rounded F32 values.

Not covered: the BF16 norm epsilon (0.0078 under PyTorch for a BF16 run, 1.19e-7 here), the real `lookup_table`, a 31.7 GB table.

## Maxwell-V1.0-Flash text model, tiny config

🔬 (2026-11-24, CPU F32, release `modeling_maxwell_moe.py` at commit `5dd7c6f`, transformers 4.46.3, Docker CPU image)

Prefill logits and per-layer hidden states match the release to a relative max difference of about 5e-7; ten batched decode steps through the pipeline adapter match to 5.2e-7 relative. Disabling the remote blocks past position 24 moves the output by 0.22, so the remote selection is exercised.

Fixture `tests/HartsyInference.LLM.Tests/Fixtures/Maxwell`; tests `MaxwellTinyParityTests` and `MaxwellGenerationParityTests`. The reference image's own transformers 5.24 cannot import the release file, hence 4.46.3.

## Maxwell-V1.0-Flash tiny config on CUDA

✅ (2026-11-24, RTX 3060, GpuIntegration)

Prefill and decode logits match the release's reference to 4.7e-7 relative. Test `MaxwellCudaTinyTests`, same fixture as the CPU row.

## Maxwell-V1.0-Flash tokenizer, real `tokenizer.json`

✅ (2026-11-24, FP8 repo at `6f91969`)

The 11 probe strings and the chat prompt encode to the release's ids exactly. Test `MaxwellTokenizerParityTests` with `MAXWELL_TOKENIZER_JSON`. `\p{Han}` is translated to an exact BMP and astral class; other Han uses are refused by name.

## Maxwell-V1.0-Flash FP8 key map, real header

✅ (2026-11-24, `model.safetensors` header, 66,841 tensors)

Every tensor in the real header maps to an engine key. The MTP layer is mapped but not loaded. The check on the release's BF16 index (`MaxwellWeightMapTests.RealIndex_MapsKeyForKey`) needs `MAXWELL_INDEX_JSON` and is not part of this record.

## Maxwell-V1.0-Flash FP8 on real weights, direct model, RTX 3060 12 GB

🔬 (2026-11-24, CUDA, dense weights resident, 4 GB device expert cache, `MaxwellRealWeightsGpuTests`)

Chat prompt of 40 tokens, greedy: prefill 26.1 s, 40 tokens decoded at 1.33 tok/s (mean 750 ms per step). After the run 6,247 MB of weights were on the device and 4,955 MB were free of 12,287 MB.

The output begins "Warm air enters the room from outside, raising the indoor temperature." Smoke run (2 tokens, 2 GB cache): decode 0.62 tok/s, 4,197 MB of weights. Run before the MoE block-scale group fix (`7d8f608af`) and without the TextService path. Not a parity check: no reference output was produced for the real weights.

## Maxwell-V1.0-Flash FP8 through TextService on an RTX 4090 24 GB

✅ (2026-11-25, CUDA device 0, dense weights resident, device-only expert cache sized from free VRAM after 2 GiB of headroom, `MaxwellRealWeightsGpuTests.Cuda_TextService_ChatAnswer_RunsOnTheRealCheckpoint`, commit `9b5c9e2d4`, `net10.0`)

Passed (exit 0); `model.safetensors` sha256 matched `3b8b158c…`. Chat prompt of 40 tokens, greedy, 40 tokens generated (stopped at the length limit): prefill 8.4 s, decode 11.4 s at 3.41 tok/s after the first token, one total of 22.8 s including the load (no separate load time was recorded).

Expert cache budget 19,538,575,360 bytes (18.20 GiB): 40.6% of routed rows from the GPU cache, 100.0% on the GPU counting streamed rows (16,355 resident, 23,965 streamed, none on the CPU); 4,477 experts admitted; the cache held 13.1 GB of its 18.2 GB.

VRAM free before the load 23,261 MiB (822 MiB used); peak 16,790 MiB, peak utilization 91%. The answer begins "Warm air enters the room and mixes with the indoor air, raising the temperature…".

Compared with the RTX 3060 direct-model run (26.1 s prefill, 1.33 tok/s, 4 GB cache, before `7d8f608af`): this service run prefilled in 8.4 s and decoded at 3.41 tok/s.

Caveats: the `nvidia-smi after` line in `service_run.txt` reads GPU index 0, which is the 3060 (786 MiB used on the 4090 after the run); the engine logs "Maxwell has no memory guard yet", so host RAM and VRAM were not checked before the load.

Evidence: `/home/hartsy/evidence/maxwell-v1-flash-9b5c9e2d4/run/` on the GPU server, with `service_run.txt` and the console log. Relayed by the manager session, which ran it.

## Maxwell-V1.0-Flash FP8 through the CLI and the native API on an RTX 4090 24 GB

(pending; catalog flip in #1244, engine commit `f4aa196b6`, the catalog flip the runs used) ⏳

Reported 2026-11-26 by the 4090 session on engine `f4aa196b6` (the #1244 branch commit, merged as `988858dcb`), RTX 4090 24 GB. No evidence file in the repo yet, so the row stays pending. Prompt (40 prompt tokens): "Write two short sentences about a lighthouse keeper who waits every night for a ship that never comes.

Describe the sea at dawn in a little detail." CLI with `-q`, `--max-tokens 40`, `--set paths.allowDownloads=false`: rc 0, 188 s, peak 20,503 MiB, stdout only the settings line. CLI without `-q`, `--max-tokens 40`: rc 0, 35 s, peak 20,308 MiB, empty response, stopped on length.

API on 127.0.0.1, same build, body `{"Model":"maxwell-v1-flash","Request":{"Messages":[{"Role":"User","Content":"<prompt>"}],"Temperature":0,"MaxTokens":40}}`: HTTP 200, 91.4 s, peak 19,739 MiB, text empty, reasoning filled, stop Length, 40 completion tokens, prefill 68,235 ms, decode 9,763 ms.

CLI without `-q`, `--max-tokens 1024`: rc 0, 405 s, peak 22,679 MiB, decode 6.3 tok/s, response begins "Every night, he trimmed the wick and polished the lens, keeping a lonely vigil for a", stopped on length. No run produced a finished reply.

No reference tokens are compared: the BF16 reference is not on disk and the release file needs transformers 4.46.3. To run on the 4090 session only (no GPU jobs from the 3060 session).

CLI: `hartsy text "<40-token prompt>" -m maxwell-v1-flash -b cuda --device cuda:0 --max-tokens 40 --temperature 0 --set paths.modelsRoot="<models root>" --set paths.sideModelAutofetch=false -q`.

API: start `HartsyInference.API`, then `POST /v1/native/text` with body `{"model":"maxwell-v1-flash","request":{"messages":[{"role":"user","content":"<same prompt>"}],"maxTokens":40,"greedy":true,"device":"cuda:0"}}`. Record prefill, tok/s, peak VRAM, and whether the CLI and API answers match greedily.

No reference tokens are compared: the BF16 reference is not on disk and the release file needs transformers 4.46.3.

## Hy4 Flash text model, tiny config

🔬 (2026-11-24 run; re-verified 2026-11-26 at `2e10983ee`, Hy4 tests passing; exact run commit not recorded; CPU F32, random weights)

**The C# text forward matches the Hugging Face classes at every recorded stage, max relative difference 7e-7 or better (stage max over the whole tensor, relative to its largest value), on a 3-layer tiny config; the real model has never been run.** Reference: transformers PR 50903 at `eb1d5db464b0df81793f914849142e9b82e056c7` (unmerged), CPU float32, `hartsy-ref:cpu` image.

Config: hidden 48, 3 layers (two indexed, one sliding; layer 0 dense, layers 1-2 MoE with 4 experts top 2 in a 24-wide latent, one Engram layer), 2 residual streams, `index_topk` 16, kpool 4, sliding window 4. `Hy4FlashModelHfDumpTests`: embedding, hyper-connection gates and collapses, attention output, FFN output and the stream after each layer, the Engram residual, hc head, final norm and logits over 40 tokens (ids past the Engram map, the Engram pad id mid-sequence); a 37-token prefill and three cached decode steps against the HF cached run.

Not covered: image input, FP8 weights, the BF16 Engram norm epsilon, the real `lookup_table`, a real checkpoint, long context (the indexer selects only over 16 keys here), GPU.

## Hy4 Flash FP8 checkpoint read path, tiny config

🔬 (2026-11-24 run; re-verified 2026-11-26 at `2e10983ee`, Hy4 tests passing; exact run commit not recorded; CPU F32, random weights)

**Block-scaled e4m3 dequantization equals torch's float8 decoder exactly, and an FP8 checkpoint of the tiny model produces logits identical to its F32 twin (the values it decodes to); the released FP8 checkpoint has not been read.** Fixtures from `tests/python-reference/hy4_flash/make_fp8_fixtures.py` in `hartsy-ref:cpu`: 16 tensors quantized to e4m3 with 128x128 BF16 scales (routed experts, three attention projections per layer, the vision output projection), the F32 twin is the dequantized values. `Hy4FlashCheckpointTests`: block case with 3 partial edge blocks (19,500 values, 0 difference); BF16 reads checked per tensor (a layer norm and an Engram table, not a whole BF16 checkpoint), exact to the rounded dump, F16 refused by name; 16 quantized tensors equal to the twin (0 difference); logits of the FP8 model equal the twin model (0 difference over 40 positions).

Against the unquantized HF dump the FP8 model differs by 4.3e-2 relative, which is quantization error and is not asserted.

Not covered: the released layout (BF16 Engram tables and embeddings, FP8 expert scales in 3D grids for 1536-wide experts), partial blocks beyond one block per dimension in a model, the device-resident FP8 path.

## Hy4.1 Flash host streaming

🔬 (2026-12-28, CPU F32)

The tiny dense and packed checkpoints in `Hy4FlashTextModelTests.StreamedLayers_PreserveSequenceStateAndLogits` matched resident F32 logits exactly across 75 input tokens split 64 + 11, with cached steps after a 31-token rewind within 1e-5 relative. `Hy4FlashTextPathTests` covers the engine route and refusal before eviction. `Hy4FlashCheckpointTests` matched three published-tokenizer cases (English, Chinese, whitespace and emoji) against tokenizers 0.19.1 with merge pairs expressed as strings, and ten NumPy logits across the 4,096-row boundary for two inputs and 4,099 [trained head rows](../../Research/HY4_FLASH_ARCHITECTURE.md#opt-in-cpu-text-streaming) within 1e-5 absolute.

The [INT4 CPU smoke test](https://github.com/HartsyAI/HartsyInference/pull/2072) on the complete pinned snapshot at `18d49f78e` returned two greedy tokens with finite scores for three input tokens. Peak test-host working set was 1.50 GiB on that short request. No released-model comparison against upstream or GPU test.

## Hy4.1 Flash BF16 and INT4 weight slices and tiny mixed checkpoint

🔬 (2026-12-28, CPU F32)

Both 132-shard inventories map with the drafter skipped (`Hy4FlashWeightMapTests`). At `db216c18f`, ranged reads of layer 1 expert 37 gate/up and down plus the full query B projection from each [pinned variant](../../Research/HY4_FLASH_ARCHITECTURE.md#hy41-flash-checkpoints) produced the same F32 byte hashes as independent NumPy decoding in all six cases.

Cosines for INT4/FP8 against BF16 were 0.99154, 0.99391 and 0.99933 respectively. The tiny mixed checkpoint in `Hy4FlashTextModelTests.StreamedMixedExperts_MatchTheDenseTwinThroughPrefillAndGreedyDecode` produced identical logits to the dense twin over eight input tokens and four greedy decode steps, with next ids 163, 112, 235, 227, 234.

The twin checks weight decoding with F32 activation math on synthetic data. No full checkpoint load, dynamic activation quantization, device execution or quality claim.

## Hy4 Flash Text path, tiny synthetic checkpoint

🔬 (2026-11-24 run; re-verified 2026-11-26 at `2e10983ee`, Hy4 tests passing; exact run commit not recorded; CPU F32, random weights)

**The loaded text model prefills the HF dump's 40 tokens to logits matching the HF classes at 1e-5 relative, through the generation adapter; its chat render decodes to the jinja2 render of the checkpoint template in five cases, including `reasoning_effort` `no_think`; the released checkpoints are refused by size.** Synthetic directory: the dump's config and weights, a byte-level tokenizer whose special tokens are the template's own control tokens (bos 1, eos 2), the Hy4 `chat_template.jinja`. `Hy4FlashTextModelTests` and `Hy4FlashTextPathTests` (loader dispatch and refusal).

The Jinja engine gained `str.format` for this template. Reasoning split: the Hy4 close marker (`</think:opensource>`) is read from the template's parser state, and `TextService.OpenReasoningCloseId` is asserted for the Hy4 template (`Hy4FlashTextPathTests`, #1354; the parser state is `Hy4FlashTextModelTests.ReasoningState_OpensOnThinkingAndCloses_OnTheHy4Markers`, #1348).

Not covered: image chat through the service (embeddings prefill is refused), the TextService route run end to end on a device, the released tokenizer (its normaliser is not read), real checkpoints.

## Hy4 Flash vision tower and image sequence, tiny config

🔬 (2026-11-24 run; re-verified 2026-11-26 at `2e10983ee`, Hy4 tests passing; exact run commit not recorded; CPU F32, random weights)

**The C# vision tower and projector match the HF tower at 1.4e-7 (max relative difference) on a 4x4-patch image, and the whole model with that image spliced into a 24-token sequence matches every recorded stage at 5e-7 or better.** Reference: transformers PR 50903 at `eb1d5db` (unmerged), CPU float32, `hartsy-ref:cpu` image.

Tiny tower: hidden 32, 3 blocks, 2 heads, patch 4, 2x2 merge, 16x16 position grid interpolated with the reference `(size + 0.1) / edge` scale factor, newline token per merged row.

The sequence has 8 text tokens, 6 image tokens (2 merged rows of 2 plus a newline), 10 text tokens: frame positions (time constant, height by row, width by column) through the interleaved M-RoPE of both attention kinds, image positions masked out of the Engram. `Hy4FlashModelHfDumpTests`.

Not covered: image preprocessing on the Text path (the preprocessing row below), video, a real checkpoint and the real 128x128 position grid, GPU, and dense attention over every patch (heads times n squared scores; the real 128x128 grid gives n = 16384, about 1 GB per head in F32), so the real-checkpoint PR needs chunked or windowed attention.

## Hy4 Flash image preprocessing, released processor

🔬 (2026-11-26, CPU, no model; the PR that adds `Hy4FlashImagePreprocessor`)

**The C# smart resize equals the released `HYV4VLImageProcessor`'s `smart_resize` on all 938 table cases, and the patch rows of two grid-aligned images (96x128 and 256x160) equal the processor's `pixel_values` to 1e-6.** Reference: transformers PR 50903 at `eb1d5db` (unmerged; `hy_v4_vl/image_processing_hy_v4_vl.py` at that commit), `released_processor_config.json` (the released `processor_config.json`, `image_processor` block: patch 16, merge 2, min 4096, max 4194304, mean and std 0.5), `dump_image_preprocess.py` in `hartsy-ref:cpu`. `Hy4FlashImagePreprocessorTests`.

Unaligned images (37x53, 300x200, 17x1000) match the processor's grid and resized size exactly, and their pixel values to within 0.0157 (two 8-bit grey levels after normalisation; measured 0.015686, 0.007843 and 0.007843 against the dumped `pixel_values`), because the resampler is the Core bicubic and not the processor's. `Hy4FlashImagePreprocessorTests`.

Not covered either: video, and the released tokenizer's image ids (the synthetic tokenizer takes the tiny config's).

The image token expansion (one pad per image expanded to rows x (cols + 1) feature tokens between the start and end ids) and the Jinja image items are tested on the synthetic checkpoint in `Hy4FlashTextModelTests.EncodeWithImages_ExpandsEachPadToItsFeatureRows_BetweenTheStartAndEnd`; the loader refuses a tokenizer whose image ids disagree with `config.json`.

## Hy4 Flash image prefill, tiny config

🔬 (2026-11-26, CPU F32, random weights; the PR that adds `Hy4FlashVisionGenerator`)

**The expanded image prompt, prefilled through the vision tower and the model with the dumped patch values, gives the HF dump's image logits at max relative difference 3.3e-7.** Reference: transformers PR 50903 at `eb1d5db` (unmerged), `image__pixel_values` and `image__logits` from `dump_tiny_reference.py` (the 4x4-patch image, 24 prompt tokens with 6 image positions). `Hy4FlashVisionGeneratorTests.PrefillOfTheExpandedImagePrompt_MatchesTheHfDumpLogits`; the greedy reply is deterministic and within its token limit (`Generate_SamplesAReplyWithinTheTokenLimit_AndIsDeterministicGreedy`).

Not covered: the TextService image route, image preprocessing on the text path (the preprocessing row above), a real checkpoint, GPU.

## Sage-SciPerception projectors

🔬 (2026-11-24, upstream `modeling_projector.py` at SciPerception `7c228fc0`, CPU F32, tiny random)

**Four tiny random projectors carrying the option sets of the released ones (plain, discrete embedding, side MLP, frozen readout bridge) match upstream `AtomProjector` within 8.4e-7 max abs over 264 values each (outputs about 0.5-1.0 in magnitude); no released projector file has been run.** `SciProjectorTests`, reference `tools/parity/sciperception_reference.py` (torch 2.7.1 CPU).

The scientific encoders that produce the feature rows are not shipped by Sage and are not ported.

## Sage S2.1 Flash (`glm5_next`) decoder

🔬 (2026-11-24, transformers `52bac5d0`, torch 2.7.1 CPU F32, tiny random model with the real key layout)

**The C# decoder matches transformers' `Glm5NextForConditionalGeneration` on a 4-layer random model (KDA + dense, DSA + MoE, KDA + MoE, DSA + MoE; 4 mHC streams; 8 experts top 2; clamped SwiGLU; 41 tokens with the indexer keeping 4 of 10 key pools plus a tail); no real weights have run.** Max abs difference: embeddings 0, layer streams 1.2e-5 / 2.6e-5 / 1.5e-4 / 1.6e-4 (magnitude about 13), final hidden 3.2e-5, logits 6.8e-5 prefill and 5.7e-5 token by token.

A top-k that keeps every pool moves the logits by 6.4, so the selection is exercised. `Glm5NextReferenceParityTests`, reference `tools/parity/glm5_next_reference.py` in the hartsy-ref:cpu container; the saved seed has a 0.0216 gap between the last kept and first dropped pool score, because the reference's own prefill and decode disagree on seeds with a near tie.

Limits: tiny dims, F32 only, the MTP layer is not run (the reference ignores it), selection ties resolve to the lower pool index where the reference leaves them undefined.

## Sage S2.1 Flash vision tower

🔬 (2026-11-24, transformers `52bac5d0`, torch 2.7.1 CPU F32, tiny random tower)

**Merger rows match `Glm5NextVisionModel` within 1.4e-6 max abs over 336 values (magnitude 0.81) on one image grid and one two-frame clip.** `Glm5NextVisionTowerTests`, `tools/parity/glm5_next_vision_reference.py`.

Limits: tiny dims; the rope base is the transformers default 10000 because the published vision config sets none; no image preprocessing and no real image; not spliced into the Text path.

## Sage S2.1 Flash chat template

(2026-11-24, transformers `52bac5d0` Jinja environment, the real `chat_template.jinja` at BF16 pin `eacc61b3`) ✅ CPU

**Seven conversations (user only, system, multi-turn with reasoning, no generation prompt, tools offered, tool round trip, control-token spellings in content) render byte-for-byte equal to transformers' render.** `Glm5NextChatTemplateTests`, `tools/parity/glm5_next_template_reference.py`.

Needed `list.0`, `capitalize` and transformers' `trim_blocks` and `lstrip_blocks` (opt-in `hfWhitespace`) in the engine Jinja engine. Limits: `reasoning_effort` is not passed, so only the default `max` is covered; the tokenizer is not part of this check.

## Sage S2.1 Flash decoder on CUDA and Vulkan

✅ (tiny config, `Glm5NextDeviceParityTests`, PR #1305)

4 of 4 facts pass at `b671bebea`, 0 skipped. CUDA on an RTX 3060: prefill 5.341e-5, decode 4.488e-5. Vulkan on an RTX 4090: prefill 4.745e-5, decode 3.105e-5. Max abs difference against the reference logits, 5248 values each.

Run 2026-11-26: CUDA facts on the server's RTX 3060 (SM 8.6), Vulkan facts on the RTX 4090. Rerun at `d590c0db7` (PR #1319, merged as `7633ccf16`): 72 of 72 Glm5Next tests pass, none skipped, and the four device facts match the figures above.

History: at `eaad47afa` CUDA prefill with TF32 GEMM was 6.25e-3 against a 5e-4 bound (the SDPA setting changed nothing); the exact GEMM fix in `b671bebea` (`ForwardHidden` and `Project` under `ExactGemmScope`) brings it to the figure above. Its speed cost is not measured.

A pass shows that the backend ops match the reference logits for the tiny decoder, not that the whole decoder ran on the GPU: Embed and the Kpool indexer still run on the host. The device probe checks two kernels (`hadamard`, `fp8_block_linear`): a missing one of those skips the fact, and any other missing kernel fails it.

## Sage S2.1 Flash FP8 forward

(tiny block-scaled checkpoint, `Glm5NextFp8ParityTests`, PR #1347, transformers `52bac5d0` on the dequantized weights) ✅ CPU

Run 2026-11-26 on CPU at engine commit `8c5446f5e` (origin/main, dated 2026-11-26; PR #1347 adds no engine code).

Prefill logits match transformers on the same weights dequantized to F32 within 4.158e-5 max abs over 5248 values (bound 5e-4). FFN and DSA projections are E4M3 with 16x16 F32 `weight_scale_inv` grids, read through `BlockFp8CheckpointWeights` with block 16. `tools/parity/glm5_next_fp8_reference.py`, run in `hartsy-ref:cpu`.

Limits: tiny dims; prefill only; the real 128x128 grid is not exercised here.

## Sage S2.1 Flash FP8 forward on CUDA and Vulkan

✅ (tiny block-scaled checkpoint, `Glm5NextFp8DeviceParityTests`)

**Run 2026-11-26 on the RTX 3060 (SM 8.6) at engine commit `1ce13303a` (origin/main; this PR adds only the test). Prefill logits against transformers on the dequantized weights: CUDA 4.041e-5, Vulkan 3.154e-5 max abs over 5248 values (bound 5e-4); 2 of 2 pass, 0 skipped.** The Vulkan lane ran on the same card.

Limits: tiny dims; prefill only.

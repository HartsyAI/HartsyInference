# LongCat base full run: where the time goes

Status: code reading and CPU tests only. No GPU run was made in this session, so nothing below is measured here.
Measured figures come from the run logs quoted in the brief (11,303 MB per forward; 7,800 s cap at about 36 of 50 steps; 12 min 15 s load; 18.6 s denoise and decode at 416x256, 33 frames, 3 steps). Everything else is inferred and labelled.

## Measured (from the brief's logs, not re-measured here)

- 832x480, 93 frames, 50 steps: the run hit the 7,800 s cap at about step 36, so about 217 s per step.
- Streaming: 21 of 48 blocks streamed, 11,303 MB transferred per forward.
- A GPU-memory dip about every 187 s, roughly one per step.
- Model load: 12 min 15 s.
- The 416x256, 33-frame, 3-step speed test took 18.6 s for denoise and decode. At that size the DiT is probably resident, so this test says nothing about the streamed path.

## Proven from code

1. **The base checkpoint's linears are borrowed mmap views.** `LongCatCheckpoint.Open` takes `ShardedSafeTensorSet.GetTensor`, which borrows its shard's mapping for BF16 safetensors. `LongCatBlock.LoadWeights` keeps `qkv`, `proj`, the cross-attention `q`, `kv` and `proj`, and `w1` to `w3` as those views. Only biases and norms are widened to owned F32, and they are small.
2. **Every streamed upload of such a view takes the synchronous path.** `CudaStreamingWeightCache.UploadOne` sends a mapped view to `GpuTransferHelper.StageMappedUpload`. That path reads each 64 MiB chunk from the file on the inference thread, queues a copy from pageable memory, and then calls `cuEventSynchronize` on every chunk. The pinned ring (`vram.streamPin`) is bypassed. The prefetch in `BlockStreamingController.BeforeBlockForward` runs on the host thread and blocks there, so it does not overlap compute.
3. **Each step runs two forwards, so the file is re-read twice per step.** `LongCatVideoPipeline` treats `Guidance > 1` as guided and calls `Predict` for the positive and the negative prompt. Each call streams the whole suffix. At 11,303 MB per forward that is about 22.6 GB per step and about 1.1 TB over a 50-step run.
4. **The largest provable cost is (2) multiplied by (3):** every streamed forward re-reads the checkpoint through the file on the thread that also enqueues compute, and nothing overlaps. The code proves the structure, not the size.

## Inferred (not measured)

- **Split of the 217 s per step.** The prior 4090 note `longcat-next-int8-4090-job.md` records about 31 s per step for resident LongCat at a comparable token count, under a different configuration. If compute is about 31 s per forward, the overhead is about 77 s per forward. That is about 150 MB/s for 11.3 GB, far below PCIe speed. The figure fits file reads hitting storage (a page-cache miss, or a network volume) rather than RAM. This is an inference from two numbers, not a measurement.
- **The 12 min load** is not explained by the streaming path. `LoadWeights` maps and widens only small tensors. Candidates are the umT5 and VAE side-model downloads or loads (`EnsureSideModelAsync`), and first-touch page faults on the 27 GB mapping. None of these is timed.
- **Compute is not measured at 37k tokens.** 832x480 with 93 frames gives 24 latent frames, so 37,440 tokens per forward. Attention and linears may account for a large share of each forward, so the transfer share could be smaller than the 77 s above. Only an instrumented run can split this.
- **The streaming budget is an estimate for this geometry.** `ActivationHeadroomBytes` puts the per-token term at 14 × hidden × 4 bytes, about 8.6 GB at 37,440 tokens. The measured peaks in `MeasuredLaterRuns` cover only distilled 20+4 runs. I did not change the budget.

## Fix in this PR

Knob `vram.streamHostCopyMb` (MB, default 0, which keeps today's behaviour).

- `StreamedWeightHostCopies` (Core, new): reads each streamed mapped weight once into native memory, keyed by tensor identity, up to the cap. Reads go through the file handle in 64 MiB pieces.
- `CudaStreamingWeightCache`: a mapped weight with a copy uploads from RAM through the existing pinned staging ring, which is asynchronous. A weight without a copy takes the path it takes today.
- `BlockStreamingController`: sets the cap from the knob, and releases the copies in `EvictAll` after `DrainAndReleasePool`, so no upload is still reading them.
- `IStreamingWeightCache`: two default members (`HostCopyCapBytes`, `ReleaseHostCopies`), so other implementations are unchanged.

Cost: host RAM equal to the streamed bytes, about 11.3 GB at 832x480 for 21 blocks. The first forward still reads each block once.

Not in this PR: changing the default; read-ahead of the first forward; changing the resident prefix; alternating the block order between the positive and negative forwards (this saves about two blocks per pair).

## Tests run here

- `HartsyInference.Core.Tests`: the 9 new `StreamedWeightHostCopiesTests` and the existing `MappedUploadStagingTests`, 23 passing. The streaming and residency filter, 67 passing.
- `HartsyInference.Diffusion.Tests`: the block-streaming release, LongCat streaming, LongCat recipe wiring, LongCat weight-fit and Flux2 streaming tests, 22 passing.
- `HartsyInference.Cuda` builds. The CUDA upload path is not executed here: it needs a GPU.

## What only an instrumented card run can confirm

Each arm needs a GPU slot from the GPU session. Nothing here starts a run.

1. Per-forward timing with `vram.streamHostCopyMb=0` against a cap large enough for all streamed blocks, at 832x480, 93 frames, two steps. If the copy arm's forward time falls toward the resident compute time, the file path was the cost.
2. Timers around `StageMappedUpload` (read, copy and event wait) for each forward, summed per step. This gives the true split of the 77 s.
3. Timers for each load phase: checkpoint open, umT5, VAE, any side-model download, and the first forward. This explains the 12 min.
4. Whether the checkpoint file is in the page cache: the read rate on the first forward against later ones.
5. Host RAM peak with the copy arm, against the box's limit (the reference comparison used a 48 GB cap).
6. Numerics: the copy arm must match the file-read arm bit for bit over two steps. The copies hold the same bytes, so any difference is a bug.
7. Lifetime: copy bytes return to 0 after each generation, and a second generation refills them once.

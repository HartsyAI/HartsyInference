# Prior architecture evidence, 2026-12-28 UTC

Use this list to pick the next architecture to measure. Keep earlier executions separate from the
[current campaign](VERIFICATION.md). A related graph can still differ in layout, available weights and peak memory.

Of the [catalog](COVERAGE.csv) rows classified as `catalog path`, `candidate by explicit path only` or
`manual execution path`, remove completed `WorktreeCLI` and [follow-up](FOLLOWUP.csv) matches by modality, model and variant.
That left 56 keys and 52 selectors. Recheck local sidecars before running.

## Local candidates with previous real outputs

Use the pinned list for each selector's run, revision, hardware and limitations.

- [DeFormer, Ming, AuraFlow, FLUX, Ideogram, Krea2, LongCat Image, Ovis, Qwen Image and Magenta](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/ARCHITECTURES.md#L15-L24)
- [Idol, Hunyuan3D, TRELLIS.2 and UniRig](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/ARCHITECTURES.md#L25-L29)
- [ACE, Stable Audio, AuK, Kyutai, Maxwell, MOSS-VL, SenseNova and Qwen4](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/ARCHITECTURES.md#L30-L34)
- [Bernini, FastFrames, LongCat, MovieRoll, PixVid, Wan, BiRefNet and RMBG](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/ARCHITECTURES.md#L35-L41)

## Unresolved outputs or execution choices

| Selectors | What remains |
|---|---|
| `longcat-video-distilled` | The [distilled recipe](../../src/HartsyInference.Engine/Recipes/Video/LongCatVideoDistilledRecipe.cs) attaches `cfg_step_lora` and changes the schedule on the same LongCat DiT and video pipeline. Count the base graph once. The adapter and 16-step result remain unverified. |
| `pixvid-t2v-14b-480p`, `pixvid-t2v-14b-960p` | [Sharded loader checks](https://github.com/HartsyAI/HartsyInference/pull/1898) did not produce a full clip. The 960p case exhausted VRAM. Credit the 1.3B run for the common graph only. Keep the larger storage and resolution paths unverified. |

[Ling-3.3-flash](https://github.com/HartsyAI/HartsyInference/pull/2071) has a trained first-token comparison through all 72 layers. It used selected ranges from 53 shards and 544 of the 34,816 routed experts. The maximum absolute difference from the reference across 157,184 logits was 0.0000124. The December 28 local reference directory has metadata and none of the 53 complete weight files needed by the streaming service. Full generation and warm reuse remain unverified.

[GLM-5.4 at `c7d072623`](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/ARCHITECTURES.md#L52) matched 103 routed expert sets and one greedy token on selected tensors
(max absolute logit difference 0.000008583 over 154,880 logits). Only one of 282 local shards was available.
The first-shard tests established neither full loading nor generation.

## Prior executions outside the candidate list

[Other runs and gaps](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/tools/MemoryCampaign/ARCHITECTURES.md#L54-L67) include SANA-WM. Across earlier releases and the campaign, all
16 modalities have produced output. This aggregate says nothing about every architecture or current branch coverage.

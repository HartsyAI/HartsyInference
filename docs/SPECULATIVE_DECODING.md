# Speculative decoding

[`TextGenerationPipeline.GenerateSpeculative`](../src/HartsyInference.LLM/Generation/TextGenerationPipeline.cs)
verifies greedy drafts in one batched forward. Accept the longest prefix matching the target's greedy
choices, apply history penalties in order and truncate rejected KV rows. Compare against ordinary greedy
output under identical numerical settings.

For sampled decoding use [rejection sampling](../src/HartsyInference.LLM/Generation/Speculative/)
with a proposal distribution. Token guesses alone cannot supply that contract.

## Draft providers

The default `PromptLookupDraftProvider` matches a three-token suffix, oldest first within 4096 tokens.
Set `DraftSelector` to use the [selector](../src/HartsyInference.LLM/Generation/Speculation/)
instead. `NGramSuffixDraftProvider` tries lengths four through one and prefers the latest match.
New providers implement `ISpeculativeDraftProvider` with a unique name and pure, bounded `Propose`.

## Selector

The pipeline calls `Select()`, times the round, then records proposed, accepted, emitted and elapsed ms.
Try each enabled provider once in registration order. Then maximize the moving average of emitted tokens/ms
(default smoothing 0.25). Earlier registration wins ties. Zero elapsed time contributes no throughput sample.

Eight consecutive nonempty drafts below 30% acceptance disable a provider for this selector by default.
Meeting threshold resets the streak. Empty drafts affect timed throughput only. When all providers are
disabled, selection returns null and the pipeline continues without drafts.

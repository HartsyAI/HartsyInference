using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>One full-attention layer's sparse-indexer parameters as backend tensors, for the selection that runs on the layer's backend:
/// the query heads' and the key head's rows of <c>index_qk_proj</c> (<c>[heads · head dim, hidden]</c> and <c>[head dim, hidden]</c>), and
/// the query and key layernorm gains with the Qwen4 <c>1 + w</c> folded in.</summary>
internal sealed record Qwen4SelectionWeights(Tensor QueryProjection, Tensor KeyProjection, Tensor QueryNorm, Tensor KeyNorm);

using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>A Qwen4 checkpoint as the trunk reads it.
/// <list type="bullet">
/// <item><see cref="Weights"/>: host F32 values the host code reads (norms, gated-residual parameters, the indexer, the PLE projections, the
/// small GDN parameters).</item>
/// <item><see cref="Matrices"/>: every projection the backend multiplies, under its trunk key. An F32 matrix, or a quantized one kept packed
/// (a row view of the mapped GGUF, so it is not copied); the trunk never widens these.</item>
/// <item><see cref="ValueHeadOrder"/>: for a GGUF checkpoint, the converter's tiled value-head order. Entry <c>g</c> is the tiled index of
/// grouped value head <c>g</c>; the trunk permutes the value rows of <see cref="Matrices"/> and their outputs. Null when the value heads are
/// already grouped (HF checkpoints).</item>
/// </list></summary>
internal sealed record Qwen4Weights(
    Qwen4Config Config,
    Dictionary<string, float[]> Weights,
    Dictionary<string, Tensor> Matrices,
    Dictionary<int, Qwen4PleLayer> Ple,
    List<IDisposable> Owned,
    int[]? ValueHeadOrder = null);

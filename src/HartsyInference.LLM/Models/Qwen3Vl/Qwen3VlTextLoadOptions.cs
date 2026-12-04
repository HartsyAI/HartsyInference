using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Qwen3Vl;

/// <summary>How <see cref="Qwen3VlTextDecoder"/> stores a large checkpoint: GGUF block types for the projections, a disk cache for the converted
/// weights and a layer split over several backends. The defaults load the checkpoint as stored on one backend.</summary>
/// <remarks>A requested block type converts each plain projection once, one tensor at a time, into a GGUF cache file
/// (<see cref="ModelAssets.Checkpoints.HfQuantWeightCache"/>) that later loads map, so the full float checkpoint is never held in memory. On a device
/// the packed weights stay packed; on the CPU, which has no packed GEMM, they are widened back to F32 after the round trip, so a CPU run computes
/// with the same rounded values a device holds.</remarks>
public sealed record Qwen3VlTextLoadOptions
{
    /// <summary>A GGUF block type (<c>Q8_0</c>, <c>Q6_K</c>, <c>Q5_K</c>, <c>Q4_K</c>, <c>Q4_0</c>) for the decoder-layer projections (attention
    /// q, k, v, o and MLP gate, up, down); null keeps them as stored. A projection whose rows are not whole blocks keeps its stored dtype.</summary>
    public DType? ProjectionPrecision { get; init; }

    /// <summary>A GGUF block type for the untied <c>lm_head</c>; null keeps it as stored. It is separate from the projections because the head alone
    /// produces the logits a decision is read from. The embedding is never re-quantized: it is gathered on the host.</summary>
    public DType? HeadPrecision { get; init; }

    /// <summary>The converted-weight cache file (tens of GiB for a large model). Null uses <c>_gguf-cache</c> inside the checkpoint folder, the
    /// repository convention; a folder that cannot be written (a read-only release, a Hugging Face snapshot) is refused rather than filling the
    /// home directory, so pass a path for one.</summary>
    public string? QuantCachePath { get; init; }

    /// <summary>A layer split: each stage's layers run on its backend, the final norm and head on the last. Null runs every layer on the decoder's
    /// backend. The stages must be all CPU or all device backends.</summary>
    public LlmPlacement? Placement { get; init; }

    /// <summary>True when a block type is requested for any weight.</summary>
    public bool Converts => ProjectionPrecision is not null || HeadPrecision is not null;
}

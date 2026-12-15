using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The F32 weights of one PLE layer's many-row path (<see cref="Qwen4PleLayer.ForwardRows"/>), borrowed from the trunk: the key and
/// value projections, the three folded <c>(1 + w)</c> group norms, the unit gain of the per-group RMSNorm and the conv taps, one <c>[D]</c>
/// tensor per tap, oldest first.</summary>
/// <param name="Key">The <c>[D, E]</c> key projection.</param>
/// <param name="Value">The <c>[d, E]</c> value projection.</param>
/// <param name="Ones">The <c>[d]</c> ones each group's RMSNorm scales by before the folded gain, held with the weights so a device stage
/// does not upload them per call.</param>
internal sealed record Qwen4PleTensors(Tensor Key, Tensor Value, Tensor NormKey, Tensor NormQuery, Tensor NormConv, Tensor Ones, Tensor[] Taps)
{
    /// <summary>Every tensor, for the trunk that owns and frees them.</summary>
    public IEnumerable<Tensor> All() => new[] { Key, Value, NormKey, NormQuery, NormConv, Ones }.Concat(Taps);
}

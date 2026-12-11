using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

// The gate and dilated conv of a per-layer n-gram embedding (Qwen4's PLE layer) for one decode token, on the device.
public partial interface IBackend
{
    /// <summary>True when <see cref="NgramGateConvStep"/> runs on this backend.</summary>
    bool SupportsNgramGateConvStep => false;

    /// <summary>One token of the n-gram layer after its key and value projections, at the position the device position buffer holds
    /// (<see cref="AllocDevicePos"/>, its second entry): per stream group <c>g</c> of <c>d</c> channels, the RMS norms (gain <c>1 + w</c>)
    /// of the stream and of the key, the gate <c>sigmoid(sign(s) · sqrt(max(|s|, 1e-6)))</c> with <c>s = key · query / sqrt(d)</c>, the
    /// gated values <c>gv = gate · value</c> and their RMS norm, which is written into <paramref name="ring"/> at row
    /// <c>position % rows</c>; then the dilated causal depthwise conv over the ring (tap <c>j</c> reads position
    /// <c>position − (kernel − 1 − j) · dilation</c>, none before 0), SiLU, plus <c>gv</c>, added to <paramref name="stream"/> in place.
    /// Sums of squares are taken in double as the host layer does; the other sums run in a block order, so the result matches the host
    /// layer to float rounding.</summary>
    /// <param name="stream">F32 <c>[groups · d]</c>, updated in place.</param>
    /// <param name="key">F32 <c>[groups · d]</c>.</param>
    /// <param name="value">F32 <c>[d]</c>.</param>
    /// <param name="taps">F32 <c>[kernel, groups · d]</c>.</param>
    /// <param name="ring">F32 <c>[rows, groups · d]</c>, resident; at least <c>(kernel − 1) · dilation + 1</c> rows.</param>
    void NgramGateConvStep(Tensor stream, Tensor key, Tensor value, Tensor normKey, Tensor normQuery, Tensor normConv, Tensor taps,
        Tensor ring, ulong devicePos, int groups, int kernel, int dilation, float eps) =>
        throw NotSupportedPrimitive(nameof(NgramGateConvStep));
}

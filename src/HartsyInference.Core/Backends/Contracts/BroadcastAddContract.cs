using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends.Contracts;

/// <summary>Checks flat channel rows without requiring a specific rank. Vision folds query rows into channels.</summary>
internal static class BroadcastAddContract
{
    internal static long Validate(Tensor hidden, Tensor bias, int channels, int spatial,
        bool allowSharedRow = false, bool castBias = false)
    {
        ArgumentNullException.ThrowIfNull(hidden);
        ArgumentNullException.ThrowIfNull(bias);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(spatial);
        if (hidden.DType != DType.F32 && hidden.DType != DType.F16 && hidden.DType != DType.BF16)
            throw new NotSupportedException($"BroadcastAdd does not support {hidden.DType} activations.");
        if (!castBias && bias.DType != hidden.DType)
            throw new ArgumentException($"BroadcastAdd bias must match the activation dtype {hidden.DType}.", nameof(bias));

        ContiguousTensorContract.Validate(hidden, nameof(hidden), nameof(IBackend.BroadcastAdd));
        ContiguousTensorContract.Validate(bias, nameof(bias), nameof(IBackend.BroadcastAdd));
        long perBatch = (long)channels * spatial;
        if (hidden.ElementCount % perBatch != 0)
            throw new ArgumentException($"BroadcastAdd requires complete batches of {perBatch} elements.", nameof(hidden));
        long rows = hidden.ElementCount / spatial;
        if (bias.ElementCount != rows && !(allowSharedRow && bias.ElementCount == channels))
            throw new ArgumentException($"BroadcastAdd requires one bias per channel row ({rows} elements).", nameof(bias));
        if (hidden.HasOverlappingHostStorageWithoutSync(bias))
            throw new ArgumentException("BroadcastAdd bias must not overlap the destination.", nameof(bias));
        return hidden.ElementCount / perBatch;
    }
}

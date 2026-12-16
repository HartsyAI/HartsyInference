using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

/// <summary>Runs one stage of a model with its weights on the device, for models whose stages take turns.</summary>
public static class WeightPlacement
{
    /// <summary>Runs <paramref name="body"/> with <paramref name="weights"/> placed on the device, and releases them afterwards, also when the body
    /// throws. A weight used twice without a preload is promoted to a resident weight and then stays on the device until someone frees it, so a
    /// stage that skips this leaves the card short for the next one. The preload and the free are delegates, so a caller can release more than
    /// weights and the order is testable without a device. A failed preload is the caller's to clean up.</summary>
    /// <param name="trim">Runs after the free, such as <see cref="IBackend.TrimMemoryPool"/>: a body leaves its transients in the allocator pool,
    /// where they count as used memory.</param>
    public static T Run<T>(IEnumerable<Tensor> weights, Action<IEnumerable<Tensor>> preload, Action<IEnumerable<Tensor>> free, Func<T> body,
        Action? trim = null)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(preload);
        ArgumentNullException.ThrowIfNull(free);
        ArgumentNullException.ThrowIfNull(body);
        Tensor[] placed = [.. weights];
        preload(placed);
        try
        {
            return body();
        }
        finally
        {
            free(placed);
            trim?.Invoke();
        }
    }
}

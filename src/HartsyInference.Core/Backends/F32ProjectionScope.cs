using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

/// <summary>Requires full mantissas for dense F32 linear, pointwise Conv1d and Conv2D projections in a synchronous component.</summary>
/// <remarks>Use with <c>using</c> in stack order. The policy follows the issuing thread and backend. Attention,
/// packed weights and mixed-precision operands retain their usual routes. No shared backend or tensor flags change.</remarks>
public readonly ref struct F32ProjectionScope
{
    [ThreadStatic] private static IBackend? t_backend;

    private readonly IBackend? _previous;
    private readonly IBackend? _backend;

    /// <summary>Opens a projection scope, inheriting the outer policy when disabled.</summary>
    public F32ProjectionScope(IBackend backend, bool enabled = true)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (!enabled) return;
        _previous = t_backend;
        _backend = backend;
        t_backend = backend;
    }

    /// <summary>Checks the original operands before any internal casts or unpacking.</summary>
    internal static bool RequiresF32(IBackend backend, DType input, DType weight) =>
        ReferenceEquals(t_backend, backend) && input == DType.F32 && weight == DType.F32;

    /// <summary>Restores the previous projection policy on the issuing thread.</summary>
    public void Dispose()
    {
        if (_backend is not null) t_backend = _previous;
    }
}

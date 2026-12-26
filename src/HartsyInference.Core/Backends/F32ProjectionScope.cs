using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Backends;

/// <summary>Controls F32 projection precision in a synchronous component on the issuing thread and backend.</summary>
/// <remarks>Use with <c>using</c> in stack order. No shared backend or tensor flags change.</remarks>
public readonly ref struct F32ProjectionScope
{
    [ThreadStatic] private static IBackend? t_backend;
    [ThreadStatic] private static IBackend? t_floatingInputBackend;
    [ThreadStatic] private static IBackend? t_denseF32Backend;

    private readonly IBackend? _previous;
    private readonly Policy _policy;

    /// <summary>Requires full mantissas for dense F32 linear, pointwise Conv1d and Conv2D projections when enabled.</summary>
    public F32ProjectionScope(IBackend backend, bool enabled = true)
        : this(backend, enabled ? Policy.FullPrecision : Policy.Disabled)
    {
    }

    private F32ProjectionScope(IBackend backend, Policy policy)
    {
        ArgumentNullException.ThrowIfNull(backend);
        _policy = policy;
        if (policy == Policy.FullPrecision)
        {
            _previous = t_backend;
            t_backend = backend;
        }
        else if (policy == Policy.FloatingInputs)
        {
            _previous = t_floatingInputBackend;
            t_floatingInputBackend = backend;
        }
        else if (policy == Policy.DenseF32)
        {
            _previous = t_denseF32Backend;
            t_denseF32Backend = backend;
        }
    }

    /// <summary>Skips dynamic INT8 on linear projections with F32 inputs and outputs, retaining the current floating GEMM policy.</summary>
    public static F32ProjectionScope PreserveFloatingInputs(IBackend backend) => new(backend, Policy.FloatingInputs);

    /// <summary>Keep all-F32 projections on floating GEMM across prefill and decode batch sizes. Lower-precision weights
    /// retain their normal routes and the backend can still use TF32.</summary>
    public static F32ProjectionScope PreserveDenseF32(IBackend backend) => new(backend, Policy.DenseF32);

    internal static bool PreservesDenseF32(IBackend backend, DType input, DType weight, DType output) =>
        ReferenceEquals(t_denseF32Backend, backend) && input == DType.F32 && weight == DType.F32 && output == DType.F32;

    /// <summary>Checks the original operands before any internal casts or unpacking.</summary>
    internal static bool RequiresF32(IBackend backend, DType input, DType weight) =>
        ReferenceEquals(t_backend, backend) && input == DType.F32 && weight == DType.F32;

    /// <summary>Checks the activation types at dynamic quantization admission, independently of full-mantissa requests.</summary>
    internal static bool PreservesFloatingInputs(IBackend backend, DType input, DType output) =>
        ReferenceEquals(t_floatingInputBackend, backend) && input == DType.F32 && output == DType.F32;

    /// <summary>Restores the previous projection policy on the issuing thread.</summary>
    public void Dispose()
    {
        if (_policy == Policy.FullPrecision) t_backend = _previous;
        else if (_policy == Policy.FloatingInputs) t_floatingInputBackend = _previous;
        else if (_policy == Policy.DenseF32) t_denseF32Backend = _previous;
    }

    private enum Policy : byte { Disabled, FullPrecision, FloatingInputs, DenseF32 }
}

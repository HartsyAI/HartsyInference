using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Tests.Shared;

namespace HartsyInference.LLM.Tests;

/// <summary>Answers a backend's CaptureGraph: while <see cref="FaultsLeft"/> is above zero a call throws a device <see cref="OutOfVramException"/>
/// and counts one down, as a capture that ran out of memory does; otherwise the call goes to the real backend. Every other member goes to the
/// real backend (see <see cref="Over"/>).</summary>
public class OutOfMemoryCaptureStandIn : DispatchProxy
{
    private IBackend? _target;

    public int FaultsLeft { get; set; }

    public int Faults { get; private set; }

    /// <summary>A backend that forwards everything to <paramref name="target"/> except CaptureGraph, which this stand-in answers.</summary>
    public static (IBackend Backend, OutOfMemoryCaptureStandIn Capture) Over(IBackend target)
    {
        IBackend interceptor = DispatchProxy.Create<IBackend, OutOfMemoryCaptureStandIn>();
        OutOfMemoryCaptureStandIn standIn = (OutOfMemoryCaptureStandIn)(object)interceptor;
        standIn._target = target;
        IBackend backend = ForwardingBackend.Create(target, intercept: interceptor,
            intercepted: new HashSet<string>(StringComparer.Ordinal) { nameof(IBackend.CaptureGraph) });
        return (backend, standIn);
    }

    protected override object? Invoke(MethodInfo? method, object?[]? args)
    {
        if (method?.Name != nameof(IBackend.CaptureGraph))
            throw new NotSupportedException($"The capture stand-in answers only CaptureGraph, not {method?.Name}.");
        if (FaultsLeft > 0)
        {
            FaultsLeft--;
            Faults++;
            throw new OutOfVramException(32L << 20, 0);
        }
        return _target!.CaptureGraph((Action)args![0]!);
    }
}

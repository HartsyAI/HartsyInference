using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Tests.Shared;

namespace HartsyInference.LLM.Tests;

/// <summary>Answers a backend's CaptureGraph. A call faults while <see cref="FaultsLeft"/> is above zero (counting one down) or while
/// <see cref="FailWhen"/> says so: it raises a device <see cref="OutOfVramException"/>, as a capture that ran out of memory does. With
/// <see cref="AfterWork"/> the fault is raised by the real capture once the step's work has been recorded, so the owner's host bookkeeping
/// for that work has run and must be undone; otherwise before any work. Every other call, and every other member, goes to the real backend
/// (see <see cref="Over"/>).</summary>
public class OutOfMemoryCaptureStandIn : DispatchProxy
{
    private IBackend? _target;

    public int FaultsLeft { get; set; }

    public Func<bool>? FailWhen { get; set; }

    public bool AfterWork { get; set; }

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
        Action work = (Action)args![0]!;
        bool fault = FaultsLeft > 0 || (FailWhen?.Invoke() ?? false);
        if (!fault) return _target!.CaptureGraph(work);
        if (FaultsLeft > 0) FaultsLeft--;
        Faults++;
        if (!AfterWork) throw new OutOfVramException(32L << 20, 0);
        return _target!.CaptureGraph(() =>
        {
            work();
            throw new OutOfVramException(32L << 20, 0);
        });
    }
}

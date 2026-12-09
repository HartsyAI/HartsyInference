using System.Diagnostics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The fault <see cref="TensorFaultProbe"/> raises in place of an allocation.</summary>
internal sealed class InjectedTensorFault(string message) : Exception(message);

/// <summary>Installs itself as <see cref="Tensor.LifetimeProbe"/> for its lifetime and watches the owned tensors this thread
/// creates. Every creation and every host-buffer allocation is one event; the probe throws <see cref="InjectedTensorFault"/>
/// at <see cref="FailAtEvent"/> or wherever <see cref="FailWhen"/> says, and counts each tensor's <see cref="Tensor.Dispose"/>
/// calls so a test can check that every tensor created before the fault was disposed exactly once.</summary>
/// <remarks>Other threads' tensors are ignored: the static seam sees every test in the process. Use it from a test in a
/// non-parallel collection anyway, so another test cannot install a probe of its own meanwhile. With
/// <c>followAsyncFlow</c> it watches the installing execution context instead of the thread, so a call the code under test
/// moves to the thread pool (<c>Task.Run</c>) is watched too; that call must not run alongside other watched work.</remarks>
internal sealed class TensorFaultProbe : TensorLifetimeProbe, IDisposable
{
    private static readonly AsyncLocal<TensorFaultProbe?> Flow = new();
    private readonly int _thread = Environment.CurrentManagedThreadId;
    private readonly bool _followAsyncFlow;
    private readonly Dictionary<Tensor, Record> _records = new(ReferenceEqualityComparer.Instance);
    private readonly List<Record> _order = [];

    public TensorFaultProbe(bool followAsyncFlow = false)
    {
        if (Tensor.LifetimeProbe is not null)
        {
            throw new InvalidOperationException("Another tensor lifetime probe is installed.");
        }
        _followAsyncFlow = followAsyncFlow;
        if (followAsyncFlow)
        {
            Flow.Value = this;
        }
        Tensor.LifetimeProbe = this;
    }

    /// <summary>The 1-based event to fail; 0 fails none.</summary>
    public int FailAtEvent { get; init; }

    /// <summary>Fails the event for which this returns true: (true for a creation and false for a host-buffer allocation, the tensor).</summary>
    public Func<bool, Tensor, bool>? FailWhen { get; init; }

    /// <summary>Makes the exception the fault raises from its message; null raises <see cref="InjectedTensorFault"/>. A test
    /// that needs the engine's own failure (an <c>OutOfVramException</c>) supplies it here.</summary>
    public Func<string, Exception>? MakeFault { get; init; }

    /// <summary>Events seen so far.</summary>
    public int Events { get; private set; }

    /// <summary>Where the fault was raised, or null when none was.</summary>
    public string? FaultSite { get; private set; }

    /// <summary>The tensor whose creation or host-buffer allocation was failed, or null when none was.</summary>
    public Tensor? FaultTensor { get; private set; }

    /// <summary>The tracked tensors in creation order.</summary>
    public IReadOnlyList<Record> Created => _order;

    public override void OnCreated(Tensor tensor)
    {
        if (!Watches())
        {
            return;
        }
        Tick(creation: true, tensor);
        Record record = new(_order.Count, tensor, new StackTrace(2, false));
        _records.Add(tensor, record);
        _order.Add(record);
    }

    public override void OnMaterializing(Tensor tensor)
    {
        if (Watches())
        {
            Tick(creation: false, tensor);
        }
    }

    public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
    {
        if (Watches() && _records.TryGetValue(tensor, out Record? record))
        {
            record.Disposals++;
        }
    }

    /// <summary>One line per tracked tensor not disposed exactly once, skipping <paramref name="returned"/>, which must not have been disposed at all.</summary>
    public List<string> Leaks(params Tensor[] returned)
    {
        List<string> problems = [];
        foreach (Record record in _order)
        {
            bool isReturned = Array.Exists(returned, t => ReferenceEquals(t, record.Tensor));
            int expected = isReturned ? 0 : 1;
            if (record.Disposals != expected)
            {
                string what = record.Disposals == 0 ? "never disposed" : $"disposed {record.Disposals} times";
                problems.Add($"tensor #{record.Ordinal} {record.Tensor.Shape} {record.Tensor.DType} {what}; created at {record.CreatedBy()}");
            }
        }
        return problems;
    }

    public void Dispose()
    {
        if (ReferenceEquals(Tensor.LifetimeProbe, this))
        {
            Tensor.LifetimeProbe = null;
        }
        if (ReferenceEquals(Flow.Value, this))
        {
            Flow.Value = null;
        }
    }

    private bool Watches() => _followAsyncFlow ? ReferenceEquals(Flow.Value, this) : Environment.CurrentManagedThreadId == _thread;

    private void Tick(bool creation, Tensor tensor)
    {
        Events++;
        if (FaultSite is null && (Events == FailAtEvent || FailWhen?.Invoke(creation, tensor) == true))
        {
            StackFrame? caller = new StackTrace(3, false).GetFrame(0);
            FaultSite = $"{(creation ? "creation" : "host buffer")} of {tensor.Shape} in {caller?.GetMethod()?.Name}";
            FaultTensor = tensor;
            string message = $"Injected tensor fault at event {Events}: {FaultSite}.";
            throw MakeFault?.Invoke(message) ?? new InjectedTensorFault(message);
        }
    }

    /// <summary>One tracked tensor.</summary>
    internal sealed class Record(int ordinal, Tensor tensor, StackTrace stack)
    {
        public int Ordinal { get; } = ordinal;
        public Tensor Tensor { get; } = tensor;
        public int Disposals { get; set; }

        /// <summary>The first frames of the creating stack inside the model code, innermost first.</summary>
        public string CreatedBy()
        {
            IEnumerable<string> frames = stack.GetFrames()
                .Select(frame => frame.GetMethod())
                .Where(method => method?.DeclaringType?.Namespace?.StartsWith("HartsyInference.Diffusion.Models", StringComparison.Ordinal) == true
                    || method?.DeclaringType?.Namespace?.StartsWith("HartsyInference.Core", StringComparison.Ordinal) == true)
                .Take(3)
                .Select(method => $"{method!.DeclaringType!.Name}.{method.Name}");
            return string.Join(" < ", frames);
        }
    }
}

using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Tests.Shared;

/// <summary>A CPU backend that writes down every weight upload, every weight free, every free-memory reading and every KV buffer a cache hands it, and
/// reports the free and total memory a test sets. The rest forwards to the CPU backend. Built on <see cref="ForwardingBackend"/>.</summary>
public sealed class ResidencyRecorder : IDisposable
{
    /// <summary>A weight call: <c>preload</c> or <c>free</c>, with the tensors it named.</summary>
    public sealed record Call(string Kind, Tensor[] Tensors);

    private readonly CpuBackend _cpu = new();

    /// <summary>The backend to hand to the code under test.</summary>
    public IBackend Backend { get; }

    /// <summary>Weight calls in the order they were made.</summary>
    public List<Call> Calls { get; } = [];

    /// <summary>Every preload, free and memory-pool trim in the order they were made: <c>preload</c>, <c>free</c> or <c>trim</c>.</summary>
    public List<string> Events { get; } = [];

    /// <summary>How many times the memory pool was trimmed.</summary>
    public int Trims => Events.Count(kind => kind == "trim");

    /// <summary>The tensors held after each call: preloaded and not yet freed.</summary>
    public List<HashSet<Tensor>> HeldAfterEachCall { get; } = [];

    /// <summary>The K and V buffers caches asked this backend to allocate, in order.</summary>
    public List<Tensor> KvBuffers { get; } = [];

    /// <summary>How many times the free and total memory were read.</summary>
    public int VramReads { get; private set; }

    /// <summary>What the free and total memory read as. The CPU backend reports zero for both, which a pipeline treats as "unknown".</summary>
    public (long FreeBytes, long TotalBytes) Vram { get; set; }

    /// <summary>When set, the free and total memory read as this after the first trim, as a driver's figure rises when the pool gives memory back.</summary>
    public (long FreeBytes, long TotalBytes)? VramAfterTrim { get; set; }

    /// <summary>Offered each Linear's weight before it runs; may throw to fail the run at that point.</summary>
    public Action<Tensor>? OnLinear { get; set; }

    /// <summary>Called as each weight call is made, before it is recorded; may throw.</summary>
    public Action<Call>? OnCall { get; set; }

    /// <summary>Called with the destination, the new rows and the offset of every KV append, before it runs on the CPU backend.</summary>
    public Action<Tensor, Tensor, int>? OnKvAppend { get; set; }

    private ResidencyRecorder()
    {
        IBackend proxy = DispatchProxy.Create<IBackend, Hooks>();
        Hooks hooks = (Hooks)(object)proxy;
        hooks.Owner = this;
        HashSet<string> names = new(StringComparer.Ordinal) { "PreloadWeights", "FreeWeights", "GetVramInfo", "TrimMemoryPool", "ResidentAllocateKv", "KvCacheAppend" };
        Backend = ForwardingBackend.Create(_cpu, hook: (_, _, weight, _) =>
        {
            OnLinear?.Invoke(weight);
            return false;
        }, intercept: proxy, intercepted: names);
    }

    /// <summary>A recorder over a fresh CPU backend.</summary>
    public static ResidencyRecorder Create() => new();

    /// <summary>Pins the low-VRAM mode for this recorder's backend and returns the scope to dispose when done.</summary>
    public IDisposable Mode(LowVramMode mode)
    {
        LowVramPolicy.SetOverride(Backend, mode);
        return new Scope(Backend);
    }

    /// <summary>The held set at the end.</summary>
    public HashSet<Tensor> Held => HeldAfterEachCall.Count == 0 ? [] : HeldAfterEachCall[^1];

    /// <summary>Forgets what was recorded, keeping the memory reading and the hooks.</summary>
    public void Clear()
    {
        Calls.Clear();
        Events.Clear();
        HeldAfterEachCall.Clear();
        KvBuffers.Clear();
        VramReads = 0;
    }

    /// <inheritdoc/>
    public void Dispose() => _cpu.Dispose();

    private void Record(string kind, IEnumerable<Tensor> tensors)
    {
        Call call = new(kind, [.. tensors]);
        OnCall?.Invoke(call);
        HashSet<Tensor> held = [.. Held];
        foreach (Tensor tensor in call.Tensors)
        {
            if (kind == "preload") held.Add(tensor);
            else held.Remove(tensor);
        }
        Calls.Add(call);
        Events.Add(kind);
        HeldAfterEachCall.Add(held);
    }

    private sealed class Scope(IBackend backend) : IDisposable
    {
        public void Dispose() => LowVramPolicy.ClearOverride(backend);
    }

    /// <summary>The members <see cref="ForwardingBackend"/> sends here; a proxy class because it must be one for <see cref="DispatchProxy"/>.</summary>
    public class Hooks : DispatchProxy
    {
        internal ResidencyRecorder Owner = null!;

        /// <inheritdoc/>
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod!.Name)
            {
                case "PreloadWeights":
                    Owner.Record("preload", (IEnumerable<Tensor>)args![0]!);
                    return null;
                case "FreeWeights":
                    Owner.Record("free", (IEnumerable<Tensor>)args![0]!);
                    return null;
                case "TrimMemoryPool":
                    Owner.Events.Add("trim");
                    if (Owner.VramAfterTrim is { } afterTrim) Owner.Vram = afterTrim;
                    return null;
                case "GetVramInfo":
                    Owner.VramReads++;
                    return Owner.Vram;
                case "ResidentAllocateKv":
                    Owner.KvBuffers.Add((Tensor)args![0]!);
                    return null;
                case "KvCacheAppend":
                    Owner.OnKvAppend?.Invoke((Tensor)args![0]!, (Tensor)args[1]!, (int)args[2]!);
                    try
                    {
                        return targetMethod.Invoke(Owner._cpu, args);
                    }
                    catch (TargetInvocationException ex) when (ex.InnerException is not null)
                    {
                        System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
                        throw;
                    }
                default:
                    throw new NotSupportedException(targetMethod.Name);
            }
        }
    }
}

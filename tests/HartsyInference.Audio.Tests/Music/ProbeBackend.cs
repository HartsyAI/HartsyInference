using System.Reflection;
using System.Runtime.ExceptionServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>A CPU backend that sees every convolution, snake and add before it runs: it writes down each output tensor, can refuse one as a driver refuses an
/// allocation, and counts the memory-pool trims and activation frees a decode asks for. Built on <see cref="ForwardingBackend"/>.</summary>
public sealed class ProbeBackend : IDisposable
{
    private readonly CpuBackend? _cpu;
    private readonly IBackend _inner;

    /// <summary>The backend to hand to the code under test.</summary>
    public IBackend Backend { get; }

    /// <summary>Called with the op name, its output and its position among all ops, before it runs; true refuses it with an out-of-VRAM failure.</summary>
    public Func<string, Tensor, int, bool>? Refuse { get; set; }

    /// <summary>Called instead of refusing, when it returns an exception, with that exception thrown.</summary>
    public Func<string, Tensor, int, Exception?>? Fail { get; set; }

    /// <summary>The output of every op seen, refused ones included, in order.</summary>
    public List<Tensor> Outputs { get; } = [];

    /// <summary>The channel count of a decode's input, which a decode's first op reads; counts <see cref="Decodes"/>.</summary>
    public int LatentChannels { get; set; } = -1;

    /// <summary>How many decodes started: the stem convolutions that read <see cref="LatentChannels"/> channels.</summary>
    public int Decodes { get; private set; }

    /// <summary>How many transpose convolutions ran.</summary>
    public int Upsamples { get; private set; }

    /// <summary>How many times the memory pool was trimmed.</summary>
    public int Trims { get; private set; }

    /// <summary>How many times the activations were freed.</summary>
    public int ActivationFrees { get; private set; }

    /// <summary>True to pass <c>TrimMemoryPool</c> and <c>FreeActivations</c> on to the inner backend after counting them, as a real device needs.</summary>
    public bool ForwardMemoryCalls { get; set; }

    private ProbeBackend(IBackend? inner)
    {
        _cpu = inner is null ? new CpuBackend() : null;
        _inner = inner ?? _cpu!;
        IBackend proxy = DispatchProxy.Create<IBackend, Hooks>();
        ((Hooks)(object)proxy).Owner = this;
        HashSet<string> names = new(StringComparer.Ordinal) { "Conv1d", "ConvTranspose1d", "Snake", "Add", "TrimMemoryPool", "FreeActivations" };
        Backend = ForwardingBackend.Create(_inner, intercept: proxy, intercepted: names);
    }

    /// <summary>A probe over a fresh CPU backend.</summary>
    public static ProbeBackend Create() => new(null);

    /// <summary>A probe over <paramref name="inner"/>, which the caller owns; the memory-pool trims and activation frees reach it when
    /// <see cref="ForwardMemoryCalls"/> is set.</summary>
    public static ProbeBackend Over(IBackend inner) => new(inner);

    /// <inheritdoc/>
    public void Dispose() => _cpu?.Dispose();

    /// <summary>The proxy class <see cref="ForwardingBackend"/> sends the intercepted members to; public because <see cref="DispatchProxy"/> needs one.</summary>
    public class Hooks : DispatchProxy
    {
        internal ProbeBackend Owner = null!;

        /// <inheritdoc/>
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            string name = targetMethod!.Name;
            if (name == "TrimMemoryPool")
            {
                Owner.Trims++;
                if (Owner.ForwardMemoryCalls) Owner._inner.TrimMemoryPool();
                return null;
            }
            if (name == "FreeActivations")
            {
                Owner.ActivationFrees++;
                if (Owner.ForwardMemoryCalls) Owner._inner.FreeActivations();
                return null;
            }
            if (args![0] is Tensor output)
            {
                int index = Owner.Outputs.Count;
                Owner.Outputs.Add(output);
                if (name == "Conv1d" && args[1] is Tensor input && input.Shape[1] == Owner.LatentChannels) Owner.Decodes++;
                if (name == "ConvTranspose1d") Owner.Upsamples++;
                if (Owner.Fail?.Invoke(name, output, index) is { } failure) throw failure;
                if (Owner.Refuse?.Invoke(name, output, index) == true)
                    throw new OutOfVramException(Tensor.ComputeByteSize(output.Shape, output.DType), 0);
            }
            try
            {
                return targetMethod.Invoke(Owner._inner, args);
            }
            catch (TargetInvocationException ex) when (ex.InnerException is not null)
            {
                ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
                throw;
            }
        }
    }
}

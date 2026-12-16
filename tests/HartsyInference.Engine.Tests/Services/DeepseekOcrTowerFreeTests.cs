using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Services;
using HartsyInference.Tests.Shared;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The vision tower's device copies go before the decoder's arrive on every exit of the encode, a cancelled or failed one included, so a card another
/// program shares never has to hold both.</summary>
public sealed class DeepseekOcrTowerFreeTests
{
    [Fact]
    public void ASuccessfulEncodeFreesTheTowerWeightsAndTheActivationsAndReturnsTheFeatures()
    {
        using CpuBackend cpu = new();
        (IBackend backend, Recorder recorder) = Record(cpu);
        using Tensor features = new(new TensorShape(2, 3), DType.F32);

        Tensor returned = DeepseekOcrRuntime.EncodeThenFree(backend, () => features, () => [features]);

        Assert.Same(features, returned);
        Assert.Equal(["FreeWeights", "FreeActivations"], recorder.Calls);
    }

    [Fact]
    public void ACancelledEncodeStillFreesTheTowerBeforeTheCancellationLeaves()
    {
        using CpuBackend cpu = new();
        (IBackend backend, Recorder recorder) = Record(cpu);

        Assert.Throws<OperationCanceledException>(() =>
            DeepseekOcrRuntime.EncodeThenFree(backend, () => throw new OperationCanceledException(), () => []));

        Assert.Equal(["FreeWeights", "FreeActivations"], recorder.Calls);
    }

    [Fact]
    public void AFailedEncodeStillFreesTheTower()
    {
        using CpuBackend cpu = new();
        (IBackend backend, Recorder recorder) = Record(cpu);

        Assert.Throws<InvalidOperationException>(() =>
            DeepseekOcrRuntime.EncodeThenFree(backend, () => throw new InvalidOperationException("out of memory"), () => []));

        Assert.Equal(["FreeWeights", "FreeActivations"], recorder.Calls);
    }

    private static (IBackend Backend, Recorder Recorder) Record(CpuBackend cpu)
    {
        IBackend proxy = DispatchProxy.Create<IBackend, Recorder>();
        Recorder recorder = (Recorder)(object)proxy;
        IBackend backend = ForwardingBackend.Create(cpu, intercept: proxy, intercepted: new HashSet<string>(["FreeWeights", "FreeActivations"], StringComparer.Ordinal));
        return (backend, recorder);
    }

    /// <summary>Notes the name of each call it receives.</summary>
    public class Recorder : DispatchProxy
    {
        public List<string> Calls { get; } = [];

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            Calls.Add(targetMethod!.Name);
            return null;
        }
    }
}

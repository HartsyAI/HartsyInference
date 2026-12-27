using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

[CollectionDefinition(nameof(AttentionLifetime), DisableParallelization = true)]
public sealed class AttentionLifetime;

[Collection(nameof(AttentionLifetime))]
public sealed class AttentionLayerLifetimeTests
{
    // Sweep both constructor and first-write faults. On CPU the latter run inside the actual
    // projections, permutations, attention and output linear op.
    [Theory]
    [InlineData(AttentionProjection.PerWeight, AttentionGate.None, false)]
    [InlineData(AttentionProjection.PerWeight, AttentionGate.None, true)]
    [InlineData(AttentionProjection.PerWeight, AttentionGate.Sigmoid, false)]
    [InlineData(AttentionProjection.GroupedByInput, AttentionGate.PerHeadDoubledSigmoid, true)]
    [InlineData(AttentionProjection.FusedSlice, AttentionGate.None, false)]
    public void FailedForwardReleasesEveryOwnedActivationExactlyOnce(AttentionProjection projection, AttentionGate gate, bool capture)
    {
        using CpuBackend cpu = new();
        using Tensor input = Filled(1, 3, 8);
        using Tensor weight = Filled(8, 8);
        using Tensor fused = Filled(24, 8);
        using Tensor headGate = Filled(2, 8);
        using Tensor norm = Filled(4);
        using Tensor scale = Filled(1, 3, 2, 4);
        AttentionLayer layer = new(new AttentionLayerConfig
        {
            Heads = 2, KvHeads = 2, HeadDim = 4, Projection = projection, Gate = gate,
            QkNorm = capture ? AttentionQkNorm.PerHeadLayerNorm : AttentionQkNorm.None,
        }, new AttentionLayerWeights
        {
            Query = weight, Key = weight, Value = weight, Output = weight, Qkv = fused,
            Gate = gate == AttentionGate.PerHeadDoubledSigmoid ? headGate : weight,
            QueryNorm = norm, KeyNorm = norm, QueryNormEps = 1e-5f, KeyNormEps = 1e-5f,
            QueryNormBias = capture ? norm : null, KeyNormBias = capture ? norm : null,
        });
        AttentionCallContext context = new()
        {
            KvCapture = capture ? new CapturedKv() : null,
            ValueRowScale = gate == AttentionGate.Sigmoid ? scale : null,
        };
        int events;
        using (Allocations successful = new(0))
        {
            using (Tensor result = layer.Forward(cpu, input, input, context))
            {
                Assert.Equal(input.Shape, result.Shape);
                if (context.KvCapture is CapturedKv kv)
                {
                    Assert.Contains(kv.Key!, successful.Live);
                    Assert.Contains(kv.Value!, successful.Live);
                    kv.Key!.Dispose();
                    kv.Value!.Dispose();
                }
            }
            Assert.Empty(successful.Live);
            Assert.False(successful.Duplicate);
            events = successful.Events;
            Assert.True(events >= 18); // Three projections, four permutations, attention, output.
            if (!capture && gate == AttentionGate.None && projection == AttentionProjection.PerWeight)
                Assert.Equal(4, successful.Peak); // Each source is dropped before the next permutation.
        }
        for (int fault = 1; fault <= events; fault++)
        {
            using Allocations failed = new(fault);
            Assert.Throws<InjectedFailure>(() => layer.Forward(cpu, input, input, context));
            Assert.Empty(failed.Live);
            Assert.False(failed.Duplicate);
        }
        foreach (Tensor borrowed in new[] { input, weight, fused, headGate, norm, scale })
            Assert.Equal(0.25f, borrowed.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void ProjectOutputOnlyConsumesInputAfterLayerValidation()
    {
        using CpuBackend cpu = new();
        using Tensor weight = Filled(8, 8);
        Tensor flat = Filled(1, 3, 8);
        Assert.Throws<InvalidOperationException>(() => AttentionLayer.Shared(2, 4).ProjectOutput(cpu, flat));
        Assert.Equal(0.25f, flat.AsReadOnlySpan<float>()[0]);
        AttentionLayer layer = new(new AttentionLayerConfig { Heads = 2, KvHeads = 2, HeadDim = 4 },
            new AttentionLayerWeights { Query = weight, Key = weight, Value = weight, Output = weight });
        using Allocations failed = new(2);
        Assert.Throws<InjectedFailure>(() => layer.ProjectOutput(cpu, flat));
        Assert.Empty(failed.Live);
        Assert.Throws<ObjectDisposedException>(() => flat.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void HeadPermutationRetainsAliasedOperandUntilLastRead()
    {
        using CpuBackend cpu = new();
        using Allocations probe = new(0);
        Tensor shared = Filled(1, 3, 2, 4);
        using (Tensor result = AttentionLayer.Shared(2, 4).Attend(cpu, shared, shared, shared, new TensorShape(1, 3, 8), default))
            Assert.Equal(0.25f, result.AsReadOnlySpan<float>()[0], 5);
        Assert.Empty(probe.Live);
        Assert.False(probe.Duplicate);
    }

    private static Tensor Filled(params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        tensor.AsSpan<float>().Fill(0.25f);
        return tensor;
    }

    private sealed class InjectedFailure : Exception;

    private sealed class Allocations : TensorLifetimeProbe, IDisposable
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private readonly int _failAt;
        private readonly TensorLifetimeProbe? _previous = Tensor.LifetimeProbe;
        public HashSet<Tensor> Live { get; } = new(ReferenceEqualityComparer.Instance);
        public int Events { get; private set; }
        public int Peak { get; private set; }
        public bool Duplicate { get; private set; }

        public Allocations(int failAt)
        {
            _failAt = failAt;
            Tensor.LifetimeProbe = this;
        }

        public override void OnCreated(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId != _thread) return;
            if (++Events == _failAt) throw new InjectedFailure();
            Live.Add(tensor);
            Peak = Math.Max(Peak, Live.Count);
        }

        public override void OnMaterializing(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId == _thread && ++Events == _failAt) throw new InjectedFailure();
        }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (Environment.CurrentManagedThreadId != _thread) return;
            Duplicate |= alreadyDisposed;
            Live.Remove(tensor);
        }

        public void Dispose() => Tensor.LifetimeProbe = _previous;
    }
}

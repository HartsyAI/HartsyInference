using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Tensors.Quant;
using HartsyInference.LLM.Tests.Kimi;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Quant;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.LLM.Tests.Moe;

public sealed class MoeRoutedProjectionTests
{
    private const int Width = 32;
    private const string Layer = "layer";
    private const string Mlp = Layer + ".mlp.";

    [Theory]
    [InlineData(1, false)]
    [InlineData(40, false)]
    [InlineData(40, true)]
    public void OnlyDenseF32RoutedProjectionsUseTheF32InputContract(int rows, bool packed)
    {
        using Tensor router = Matrix(1);
        using Tensor sharedGate = Matrix(Width);
        using Tensor sharedUp = Matrix(Width);
        using Tensor sharedDown = Matrix(Width);
        using Tensor routedGate = Matrix(Width);
        using Tensor routedUp = Matrix(Width);
        using Tensor routedDown = Matrix(Width);
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal)
        {
            [Mlp + "gate.weight"] = router,
            [Mlp + "shared_expert.gate_proj.weight"] = sharedGate,
            [Mlp + "shared_expert.up_proj.weight"] = sharedUp,
            [Mlp + "shared_expert.down_proj.weight"] = sharedDown,
        };
        if (!packed)
        {
            weights[Mlp + "experts.0.gate_proj.weight"] = routedGate;
            weights[Mlp + "experts.0.up_proj.weight"] = routedUp;
            weights[Mlp + "experts.0.down_proj.weight"] = routedDown;
        }

        MoeConfig config = new()
        {
            NumExperts = 1,
            NumExpertsPerTok = 1,
            MoeIntermediateSize = Width,
            SharedExpertIntermediateSize = Width,
            GatedRoutedExperts = true,
            GatedSharedExpert = true,
        };
        MoeFeedForward moe = new(config, Width, lowVram: false);
        moe.LoadWeights(weights, Layer);
        PackedMxfp4Projection[] packedWeights = [];
        if (packed)
        {
            Random random = new(7);
            packedWeights = [.. Enumerable.Range(0, 3).Select(index => PackedMoeTests.Pack(random, Width, Width, out _))];
            moe.LoadPackedExperts([new PackedMxfp4Expert(packedWeights[0], packedWeights[1], packedWeights[2])]);
        }

        using IBackend cpu = new CpuBackend();
        using Tensor input = new(new TensorShape(1, rows, Width), DType.F32);
        input.AsSpan<float>().Fill(0.25f);
        IBackend interceptor = DispatchProxy.Create<IBackend, ProjectionRecorder>();
        ProjectionRecorder recorder = (ProjectionRecorder)interceptor;
        recorder.Backend = cpu;
        List<Tensor> ordinary = [];
        IBackend backend = ForwardingBackend.Create(cpu, (_, _, weight, _) =>
        {
            ordinary.Add(weight);
            return false;
        }, interceptor, new HashSet<string> { nameof(IBackend.LinearF32Input), nameof(IBackend.Mxfp4LinearF32) });

        try
        {
            using Tensor result = moe.Forward(backend, input, rows);
            Assert.All(result.AsReadOnlySpan<float>().ToArray(), value => Assert.True(float.IsFinite(value)));
            Assert.Equal(4, ordinary.Count);
            foreach (Tensor expected in new[] { router, sharedGate, sharedUp, sharedDown })
                Assert.Contains(ordinary, actual => ReferenceEquals(actual, expected));

            if (packed)
            {
                Assert.Empty(recorder.F32Input);
                Assert.Collection(recorder.Packed, actual => Assert.Same(packedWeights[0].Packed, actual),
                    actual => Assert.Same(packedWeights[1].Packed, actual), actual => Assert.Same(packedWeights[2].Packed, actual));
            }
            else
            {
                Assert.Empty(recorder.Packed);
                Assert.Collection(recorder.F32Input, actual => Assert.Same(routedGate, actual),
                    actual => Assert.Same(routedUp, actual), actual => Assert.Same(routedDown, actual));
            }
        }
        finally
        {
            foreach (PackedMxfp4Projection projection in packedWeights)
            {
                projection.Packed.Dispose();
                projection.Recipe.Scale?.Dispose();
            }
        }
    }

    private static Tensor Matrix(int rows)
    {
        Tensor weight = new(new TensorShape(rows, Width), DType.F32);
        weight.AsSpan<float>().Fill(0.125f);
        return weight;
    }

    public class ProjectionRecorder : DispatchProxy
    {
        internal IBackend Backend { get; set; } = null!;
        internal List<Tensor> F32Input { get; } = [];
        internal List<Tensor> Packed { get; } = [];

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (args is null || targetMethod is null) throw new InvalidOperationException("Missing intercepted projection.");
            Tensor output = (Tensor)args[0]!;
            Tensor input = (Tensor)args[1]!;
            Tensor weight = (Tensor)args[2]!;
            switch (targetMethod.Name)
            {
                case nameof(IBackend.LinearF32Input):
                    F32Input.Add(weight);
                    Backend.LinearF32Input(output, input, weight);
                    return null;
                case nameof(IBackend.Mxfp4LinearF32):
                    Packed.Add(weight);
                    Backend.Mxfp4LinearF32(output, input, weight, (QuantRecipe)args[3]!);
                    return null;
                default:
                    throw new InvalidOperationException($"Unexpected projection {targetMethod.Name}.");
            }
        }
    }
}

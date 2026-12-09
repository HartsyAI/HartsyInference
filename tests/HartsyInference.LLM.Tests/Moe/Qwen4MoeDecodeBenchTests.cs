using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Experts;
using HartsyInference.Core.Backends.Routing;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.LLM.Transformer;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>Microseconds per single-token MoE call at the Qwen4-35B-A3B shape (hidden 2048, 256 experts, top 8, expert width 512, shared
/// width 512; Q4_K gate/up with Q4_K or Q5_K down, or Q5_K gate/up with Q6_K down (the GGUF mixes); Q8_0 shared expert, F32 router), one layer resident on CUDA, warm, averaged over thousands of calls: the
/// whole block on each route it can take, and each backend op of the device-routed route on its own. A measurement, not a gate. Run under
/// the GPU lock with nothing else on the card.</summary>
[Trait("Category", "GpuBenchmark")]
[Collection(MoeKnobCollection.Name)]
public sealed class Qwen4MoeDecodeBenchTests(ITestOutputHelper output)
{
    private const int Hidden = 2048, Experts = 256, TopK = 8, Inter = 512, SharedInter = 512;
    private const int Warmup = 200, Calls = 3000, Inputs = 64;

    [Theory]
    [InlineData("Q4_K", "Q4_K")]
    [InlineData("Q4_K", "Q5_K")]
    [InlineData("Q5_K", "Q6_K")]
    public void SingleTokenMoe_MicrosecondsPerCall(string gateUp, string down)
    {
        if (!DeviceProbe.CudaReady) { output.WriteLine($"SKIPPED: no usable CUDA device ({DeviceProbe.CudaFailure}); benchmark did not run."); return; }
        using CudaBackend cuda = new(0, CudaPtxDirectory.Resolve());
        using Qwen4MoeLayerFixture layer = new(Hidden, Experts, TopK, Inter, SharedInter, Type(gateUp), Type(down), DType.Q8_0, patterns: 16, seed: 7);
        output.WriteLine($"gate/up {gateUp}, down {down}, shared Q8_0");
        MoeFeedForward block = layer.Load(cuda);
        using Tensor x = Qwen4MoeLayerFixture.Input(1, Hidden, 11);
        Assert.True(block.CanRunIndexed(cuda), "The synthetic layer must take the device-routed path.");
        // Distinct inputs route to different experts from call to call, so the timed weights do not all sit in L2.
        Tensor[][] inputs = [.. new[] { 1, 8 }.Select(t => Enumerable.Range(0, Inputs).Select(i => Qwen4MoeLayerFixture.Input(t, Hidden, 100 + i)).ToArray())];

        try
        {
            foreach (Route route in Enum.GetValues<Route>())
            {
                KnobStore.Set(EngineKnobs.MoeIndexed, route != Route.HostRouted);
                KnobStore.Set(EngineKnobs.MoeFused, route == Route.Fused);
                if (route == Route.Fused) Assert.True(block.CanRunFused(cuda, 1), "The synthetic layer must take the fused path.");
                foreach (Tensor[] batch in inputs)
                {
                    int tokens = (int)batch[0].Shape[1], at = 0;
                    Time($"block.Forward, {route}, T={tokens}", cuda, () => block.Forward(cuda, batch[at++ % Inputs], tokens).Dispose());
                }
            }
        }
        finally
        {
            foreach (Tensor t in inputs.SelectMany(static b => b)) t.Dispose();
            KnobStore.Clear(EngineKnobs.MoeIndexed);
            KnobStore.Clear(EngineKnobs.MoeFused);
        }
        Components(cuda, layer, x);
    }

    /// <summary>Each op of the device-routed route on its own, with the same tensors and allocations the block makes.</summary>
    private void Components(CudaBackend cuda, Qwen4MoeLayerFixture layer, Tensor x)
    {
        Dictionary<string, Tensor> w = layer.Weights;
        string b = Qwen4MoeLayerFixture.Prefix + ".mlp.";
        Tensor[] gate = [.. Enumerable.Range(0, Experts).Select(e => w[$"{b}experts.{e}.gate_proj.weight"])];
        Tensor[] up = [.. Enumerable.Range(0, Experts).Select(e => w[$"{b}experts.{e}.up_proj.weight"])];
        Tensor[] down = [.. Enumerable.Range(0, Experts).Select(e => w[$"{b}experts.{e}.down_proj.weight"])];
        MoeRouteArgs args = new(Experts, TopK, MoeRouteScoring.Softmax, Renormalize: true, RenormEpsilon: 0f, Scale: 1f);
        using Tensor logits = new(new TensorShape(1, 1, Experts), DType.F32);
        using Tensor idx = new(new TensorShape(1, TopK), DType.I32);
        using Tensor wts = new(new TensorShape(1, TopK), DType.F32);
        using Tensor act = new(new TensorShape(1, TopK, Inter), DType.F32);
        using Tensor slots = new(new TensorShape(1, TopK, Hidden), DType.F32);
        using Tensor shared = new(new TensorShape(1, 1, Hidden), DType.F32);
        using Tensor sharedGate = new(new TensorShape(1, 1, 1), DType.F32);
        GenericTransformer.Project(cuda, logits, x, w[b + "gate.weight"], null, lowVram: false);
        cuda.MoeRoute(idx, wts, logits, args);
        cuda.MoeExpertGateUp(act, x, gate, up, idx, TopK, gelu: false);
        cuda.MoeExpertDown(slots, act, down, idx, TopK);

        Time("router GEMV (F32 [256, 2048])", cuda, () => Fresh(new TensorShape(1, 1, Experts), t => GenericTransformer.Project(cuda, t, x, w[b + "gate.weight"], null, false)));
        Time("MoeRoute (softmax top-8)", cuda, () =>
        {
            using Tensor i = new(new TensorShape(1, TopK), DType.I32);
            using Tensor v = new(new TensorShape(1, TopK), DType.F32);
            cuda.MoeRoute(i, v, logits, args);
        });
        Time("MoeExpertGateUp (8 experts, SiLU)", cuda, () => Fresh(act.Shape, t => cuda.MoeExpertGateUp(t, x, gate, up, idx, TopK, gelu: false)));
        Time("MoeExpertDown (8 experts)", cuda, () => Fresh(slots.Shape, t => cuda.MoeExpertDown(t, act, down, idx, TopK)));
        Time("shared expert (gate, up, SiLU, mul, down)", cuda, () => Fresh(shared.Shape, t =>
        {
            using Tensor g = new(new TensorShape(1, 1, SharedInter), DType.F32);
            using Tensor u = new(new TensorShape(1, 1, SharedInter), DType.F32);
            using Tensor a = new(new TensorShape(1, 1, SharedInter), DType.F32);
            using Tensor m = new(new TensorShape(1, 1, SharedInter), DType.F32);
            GenericTransformer.Project(cuda, g, x, w[b + "shared_expert.gate_proj.weight"], null, false);
            GatedFfn.Activate(cuda, ActivationKind.Silu, a, g);
            GenericTransformer.Project(cuda, u, x, w[b + "shared_expert.up_proj.weight"], null, false);
            cuda.Mul(m, a, u);
            GenericTransformer.Project(cuda, t, m, w[b + "shared_expert.down_proj.weight"], null, false);
        }));
        Time("shared gate GEMV (F32 [1, 2048])", cuda, () => Fresh(sharedGate.Shape, t => GenericTransformer.Project(cuda, t, x, w[b + "shared_expert_gate.weight"], null, false)));
        Time("MoeCombineSlots", cuda, () => Fresh(shared.Shape, t => cuda.MoeCombineSlots(t, slots, wts, shared, sharedGate, TopK)));
        MoeFusedExperts fused = new(gate, up, down, w[b + "shared_expert.gate_proj.weight"], w[b + "shared_expert.up_proj.weight"],
            w[b + "shared_expert.down_proj.weight"], w[b + "shared_expert_gate.weight"], Gelu: false);
        Time("MoeExpertsFused (routed + shared + weighted sum)", cuda, () => Fresh(shared.Shape, t => cuda.MoeExpertsFused(t, x, idx, wts, fused, TopK)));
    }

    private static DType Type(string name) => name switch
    {
        "Q4_K" => DType.Q4_K,
        "Q5_K" => DType.Q5_K,
        "Q6_K" => DType.Q6_K,
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "No such case type."),
    };

    private static void Fresh(TensorShape shape, Action<Tensor> op)
    {
        using Tensor t = new(shape, DType.F32);
        op(t);
    }

    private void Time(string name, CudaBackend cuda, Action call)
    {
        for (int i = 0; i < Warmup; i++) call();
        cuda.Sync();
        Stopwatch clock = Stopwatch.StartNew();
        for (int i = 0; i < Calls; i++) call();
        cuda.Sync();
        output.WriteLine($"{name}: {clock.Elapsed.TotalMicroseconds / Calls:F1} us per call");
    }

    private enum Route
    {
        HostRouted,
        Indexed,
        Fused,
    }
}

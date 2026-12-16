using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>A tiny random ACE Music V1 Flash language model run through upstream's own <c>lm_transformers.py</c> (<c>tests/python-reference/dump_ace_flash_lm_tiny.py</c>)
/// must match the looped Qwen3.5 trunk built from the same weights: the learned boundary, the shared layers and the state each visit keeps.</summary>
public sealed class AceFlashLoopParityTests
{
    private const double Tolerance = 5e-6;

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void Logits_MatchUpstream_InOnePassAndThroughTheCache(int depth)
    {
        using AceFlashTinyModel fixture = new();
        using CpuBackend backend = new();
        using Qwen35Model model = fixture.Build(depth);
        Assert.Equal(16 + 8 * depth, model.NumLayers);
        (double pass, double cached) = fixture.Compare(backend, model, depth);
        Assert.True(pass < Tolerance, $"depth {depth}, one pass: relRMS {pass:E2}");
        Assert.True(cached < Tolerance, $"depth {depth}, prefill and steps: worst relRMS {cached:E2}");
    }

    [Fact]
    public void Context_EndsWithTheInitialStateTable()
    {
        using AceFlashTinyModel fixture = new();
        using CpuBackend backend = new();
        using Qwen35Model model = fixture.Build(2);
        int positions = model.Injection!.Positions;
        Assert.Equal(positions, model.ContextLimit);
        Assert.False(model.GraphDecodeReady);
        model.ForwardLastLogits(backend, new int[positions]);
        Assert.Throws<InvalidOperationException>(() => model.ForwardLastLogits(backend, [1]));
        Assert.Throws<ArgumentOutOfRangeException>(() => fixture.Build(2, positions + 1));
    }

    [Fact]
    public void Injection_RefusesShapesThatDisagree()
    {
        using AceFlashTinyModel fixture = new();
        LoopLayerPlan plan = new(8, 16, 2, 24);
        Tensor projection = fixture.Weight("loop.projection.weight"), scale = fixture.Weight("loop.scale"), decay = fixture.Weight("loop.decay"),
            start = fixture.Weight("loop.initial_state");
        Assert.Throws<InvalidDataException>(() => new LoopInjection(plan, start, scale, decay, start, 1e-6f));
        Assert.Throws<InvalidDataException>(() => new LoopInjection(plan, projection, scale, projection, start, 1e-6f));
        Assert.Throws<InvalidDataException>(() => new LoopInjection(plan, projection, scale, decay, start, 0f));
        Assert.Throws<InvalidDataException>(() => new LoopLayerPlan(16, 8, 2, 24));
    }
}

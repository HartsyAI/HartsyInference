using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Lora;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>The quant policy keeps a LoRA adjunct on the weight it widens, and counts it in a stage's weight bytes. The policy's own rules, whichever model asks.</summary>
public sealed class QuantizedWeightPolicyAdjunctTests : IDisposable
{
    private const string Key = "model.layers.0.self_attn.q_proj.weight";

    private readonly string _folder = Directory.CreateTempSubdirectory("policy-adjunct").FullName;
    private readonly CpuBackend _cpu = new();

    public void Dispose()
    {
        _cpu.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    /// <summary>An int8 weight with an adjunct attached by the LoRA stack under the runtime-adjunct policy.</summary>
    private Dictionary<string, Tensor> Patched(out LoraStack stack)
    {
        Dictionary<string, Tensor> weights = new() { [Key] = Yue2TinyLora.Int8Weight() };
        stack = new LoraStack { Int8Policy = LoraInt8Policy.RuntimeAdjunct };
        stack.AddFromPath(Yue2TinyLora.Write(_folder, "a", language: true, acoustic: false), 1f);
        Assert.True(stack.ApplyTo(weights, LoraTarget.TextEncoder2, _cpu) > 0);
        Assert.NotNull(weights[Key].LowRankAdjunct);
        return weights;
    }

    [Fact]
    public void AWidenedCopyCarriesTheAdjunctOfThePackedWeight()
    {
        Dictionary<string, Tensor> weights = Patched(out LoraStack stack);
        using LoraStack _ = stack;
        LowRankAdjunct adjunct = weights[Key].LowRankAdjunct!;

        using QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareFor(weights, _ => false, "test consumer");

        Assert.Equal(1, prepared.WidenedCount);
        Assert.NotEqual(DType.I8, weights[Key].DType);
        Assert.Same(adjunct, weights[Key].LowRankAdjunct);
    }

    [Fact]
    public void AWeightTheConsumerHoldsPackedIsLeftAlone()
    {
        Dictionary<string, Tensor> weights = Patched(out LoraStack stack);
        using LoraStack _ = stack;
        Tensor before = weights[Key];

        using QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareFor(weights, _ => true, "test consumer");

        Assert.Equal(0, prepared.WidenedCount);
        Assert.Same(before, weights[Key]);
        Assert.NotNull(weights[Key].LowRankAdjunct);
    }

    [Fact]
    public void AStagesWeightBytesCountTheAdjunctsFactors()
    {
        Dictionary<string, Tensor> weights = Patched(out LoraStack stack);
        using LoraStack _ = stack;

        long patched = StageResidency.WeightBytes(weights.Values);
        long unpatched = StageResidency.WeightBytes([Yue2TinyLora.Int8Weight()]);

        Assert.Equal(unpatched + 2L * 16 * Yue2TinyLora.Rank * 4, patched);
    }
}

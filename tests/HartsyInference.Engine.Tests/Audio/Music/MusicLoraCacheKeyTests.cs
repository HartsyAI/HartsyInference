using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Audio.Music;

/// <summary>The music runner cache key carries the request's LoRAs the way the image keys do, so two strengths never share a runner and a request that
/// changes nothing shares the plain one; and the request's LoRAs reach the load.</summary>
public sealed class MusicLoraCacheKeyTests
{
    private static LoraStack Stack(params LoraEntry[] entries) => new() { Entries = entries };

    private static string Suffix(LoraStack? loras, AudioLmQuant quant = AudioLmQuant.Q4K)
    {
        using CpuBackend cpu = new();
        return new MusicLoadContext { Backend = cpu, Loras = loras, LmQuant = quant }.CacheSuffix();
    }

    [Fact]
    public void APlainRequestKeepsItsOldKeyCharacterForCharacter()
    {
        Assert.Equal("", Suffix(null));
        Assert.Equal("", Suffix(Stack()));
        Assert.Equal("|lmq=Q8|shard=", Suffix(null, AudioLmQuant.Q8));
        Assert.Equal("|lmq=Off|shard=", Suffix(Stack(), AudioLmQuant.Off));
    }

    [Theory]
    [InlineData(1.0, null)]
    [InlineData(0.5, null)]
    [InlineData(1.0, 0.25)]
    public void ALoraSplitsTheKeyByBothItsStrengths(double weight, double? encoderWeight)
    {
        LoraEntry entry = new() { Model = "folk.safetensors", Weight = weight, TextEncoderWeight = encoderWeight };

        string suffix = Suffix(Stack(entry));

        // The very description an image request gets, after the placement part.
        string described = RecipeCacheKey.Describe(new ImageRequest { Prompt = "x", Loras = Stack(entry) });
        Assert.Equal("|lmq=Q4K|shard=|" + described, suffix);
        Assert.Contains("lora:folk.safetensors@", suffix);
    }

    [Fact]
    public void TwoStrengthsOfOneLoraNeverShareARunner()
    {
        string one = Suffix(Stack(new LoraEntry { Model = "a", Weight = 1 }));
        string half = Suffix(Stack(new LoraEntry { Model = "a", Weight = 0.5 }));
        string encoder = Suffix(Stack(new LoraEntry { Model = "a", Weight = 1, TextEncoderWeight = 0.5 }));

        Assert.Equal(3, new[] { one, half, encoder }.Distinct().Count());
    }

    [Fact]
    public void AStrengthOfZeroSharesTheBaseRunnerAndLeavesNoOpEntriesOutOfTheKey()
    {
        LoraEntry noOp = new() { Model = "a", Weight = 0 };
        LoraEntry live = new() { Model = "b", Weight = 1 };

        Assert.Equal(Suffix(null), Suffix(Stack(noOp)));
        Assert.Equal(Suffix(Stack(live)), Suffix(Stack(noOp, live)));
        // Zero on the model side with a text-encoder strength is not a no-op: the text-encoder side still changes.
        Assert.NotEqual(Suffix(null), Suffix(Stack(noOp with { TextEncoderWeight = 1 })));
    }

    [Fact]
    public void TheRequestsLorasReachTheLoadContext()
    {
        using InferenceEngine engine = new("cpu");
        LoraStack loras = Stack(new LoraEntry { Model = "folk", Weight = 0.7, TextEncoderWeight = 0.3 });

        MusicLoadContext context = ((MusicService)engine.Music).BuildLoadContext(engine.Backend, new MusicRequest { Prompt = "la", Loras = loras });

        Assert.Same(loras, context.Loras);
    }
}

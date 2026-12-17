using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Transformer;

/// <summary>The refusal that names the longest read a device can take, from its free memory, before the read starts.</summary>
public sealed class PrefillMemoryTests
{
    // Nemotron 3.5 Decision 8B's trunk shape.
    private static TransformerConfig Trunk() => new()
    {
        HiddenSize = 4096, NumLayers = 34, NumHeads = 32, NumKvHeads = 8, HeadDim = 128,
        IntermediateSize = 14336, VocabSize = 131072, MaxPositionEmbeddings = 262144, AttentionBias = false, QkNorm = false,
    };

    private const long MiB = 1024 * 1024;

    private static DeviceMemoryUsage Card(long freeMiB, long poolReservedMiB = -1, long poolUsedMiB = -1) =>
        new(freeMiB * MiB, 12288 * MiB, poolReservedMiB < 0 ? -1 : poolReservedMiB * MiB, poolUsedMiB < 0 ? -1 : poolUsedMiB * MiB, -1, -1);

    [Fact]
    public void BytesPerToken_CountsTheF32Activations_AndTheCacheOnlyWhenItKeepsKeysAndValues()
    {
        TransformerConfig trunk = Trunk();
        Assert.Equal(4L * (6 * 4096 + 2 * (4096 + 2 * 1024) + 2 * 14336), PrefillMemory.BytesPerToken(trunk, retainsKv: false));
        Assert.Equal(4L * 34 * 2 * 1024, PrefillMemory.BytesPerToken(trunk, retainsKv: true) - PrefillMemory.BytesPerToken(trunk, retainsKv: false));
    }

    [Fact]
    public void MaxTokens_GrowsWithFreeMemory_AndIsZeroWhenNothingIsFree()
    {
        TransformerConfig trunk = Trunk();
        int small = PrefillMemory.MaxTokens(trunk, false, 2048 * MiB);
        int large = PrefillMemory.MaxTokens(trunk, false, 4096 * MiB);
        Assert.InRange(large, small * 2 - 1, small * 2 + 1);
        Assert.True(PrefillMemory.MaxTokens(trunk, true, 4096 * MiB) < large, "keeping K/V takes room away from the read");
        Assert.Equal(0, PrefillMemory.MaxTokens(trunk, false, 0));
    }

    [Fact]
    public void Require_RefusesALongerReadThanTheFreeMemoryHolds_NamingTheLimit()
    {
        TransformerConfig trunk = Trunk();
        DeviceMemoryUsage usage = Card(3000);
        int fits = PrefillMemory.MaxTokens(trunk, false, 3000 * MiB);

        PrefillMemory.Require(usage, trunk, fits, false, "test");
        OutOfVramException refusal = Assert.Throws<OutOfVramException>(() => PrefillMemory.Require(usage, trunk, fits + 1, false, "test"));
        Assert.Contains($"about {fits} tokens fit", refusal.Message);
        Assert.Contains("3000 MiB are free", refusal.Message);
    }

    [Fact]
    public void Require_RefusesEveryReadOnADeviceThatReportsNoFreeMemory_ButNotOneThatReportsNothing()
    {
        TransformerConfig trunk = Trunk();
        Assert.Throws<OutOfVramException>(() => PrefillMemory.Require(Card(0), trunk, 1, false, "test"));
        // Unknown: a backend with no device memory reports a total of 0.
        PrefillMemory.Require(new DeviceMemoryUsage(0, 0, -1, -1, -1, -1), trunk, 1_000_000, true, "test");
    }

    [Fact]
    public void Require_OnAColdModel_RefusesAReadThatFitsTheCardButNotTheWeightsPlusTheRead()
    {
        TransformerConfig trunk = Trunk();
        // 11 GB are free on a card that holds nothing yet; the read alone fits, the 9.5 GB of weights that the first forward uploads leave room for far fewer tokens.
        DeviceMemoryUsage cold = Card(11264);
        PrefillMemory.Require(cold, trunk, 8035, false, "test");
        long weights = 9500 * MiB;
        OutOfVramException refusal = Assert.Throws<OutOfVramException>(() => PrefillMemory.Require(cold, trunk, 8035, false, "test", weights));
        Assert.Contains("still goes to weights", refusal.Message);
        // A read that fits beside the weights passes, and the same read is refused no more once the weights are resident (nothing pending, 2.7 GB free).
        PrefillMemory.Require(cold, trunk, PrefillMemory.MaxTokens(trunk, false, (11264 - 9500) * MiB), false, "test", weights);
        PrefillMemory.Require(Card(2700), trunk, 8035, false, "test");
    }

    [Fact]
    public void Require_CountsTheIdlePoolAsFree_SoAWarmServiceIsNotRefusedForBuffersItWillReuse()
    {
        TransformerConfig trunk = Trunk();
        PrefillMemory.Require(Card(500, poolReservedMiB: 3000, poolUsedMiB: 0), trunk, 8192, false, "test");
        Assert.Throws<OutOfVramException>(() => PrefillMemory.Require(Card(500, poolReservedMiB: 3000, poolUsedMiB: 3000), trunk, 8192, false, "test"));
    }

    [Fact]
    public void RequireEverFits_RefusesAReadNoEmptyCardCouldHold_AsTheRequestsFault_AndPassesOneANewerCardCould()
    {
        TransformerConfig trunk = Trunk();
        DeviceMemoryUsage smallCard = new(300 * MiB, 8192 * MiB, -1, -1, -1, -1);
        long weights = 4400 * MiB;
        int ceiling = PrefillMemory.MaxTokens(trunk, false, 8192 * MiB - weights);

        PrefillMemory.RequireEverFits(smallCard, trunk, ceiling, false, "test", weights);
        ArgumentException fault = Assert.Throws<ArgumentException>(() => PrefillMemory.RequireEverFits(smallCard, trunk, ceiling + 1, false, "test", weights));
        Assert.Contains($"holds about {ceiling} tokens", fault.Message);
        Assert.Contains("even with nothing else on it", fault.Message);
        // The same read on a 12 GB card is no request fault, whatever is on the card right now: only the free-memory check (a 503) speaks for it.
        PrefillMemory.RequireEverFits(new DeviceMemoryUsage(300 * MiB, 12288 * MiB, -1, -1, -1, -1), trunk, ceiling + 1, false, "test", weights);
        // A device that does not report its size is never refused.
        PrefillMemory.RequireEverFits(new DeviceMemoryUsage(0, 0, -1, -1, -1, -1), trunk, 1_000_000, true, "test", weights);
    }

    [Fact]
    public void ARequestFault_IsNotAnOutOfVramException_SoNothingIsSweptForIt()
    {
        TransformerConfig trunk = Trunk();
        DeviceMemoryUsage card = new(300 * MiB, 8192 * MiB, -1, -1, -1, -1);
        Exception fault = Record.Exception(() => PrefillMemory.RequireEverFits(card, trunk, 100_000, false, "test", 4400 * MiB))!;
        Assert.IsNotType<OutOfVramException>(fault);
        Assert.IsType<ArgumentException>(fault);
    }

    [Fact]
    public void ABackendThatDoesNotReportItsMemory_IsNeverRefused_AndHasNoWeightsToUpload()
    {
        using CpuBackend backend = new();
        PrefillMemory.Require(backend, Trunk(), 1_000_000, retainsKv: true, "test");
        Assert.Equal(0, PrefillMemory.NotResidentBytes(backend, []));
    }
}

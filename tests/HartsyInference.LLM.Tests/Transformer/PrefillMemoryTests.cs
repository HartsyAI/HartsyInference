using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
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

    [Fact]
    public void BytesPerToken_CountsTheF32Activations_AndTheCacheOnlyWhenItKeepsKeysAndValues()
    {
        TransformerConfig trunk = Trunk();
        Assert.Equal(4L * (6 * 4096 + 2 * (4096 + 2 * 1024) + 2 * 14336), PrefillMemory.BytesPerToken(trunk, retainsKv: false));
        Assert.Equal(4L * 34 * 2 * 1024, PrefillMemory.BytesPerToken(trunk, retainsKv: true) - PrefillMemory.BytesPerToken(trunk, retainsKv: false));
    }

    [Fact]
    public void MaxTokens_GrowsWithFreeMemory_AndIsUnboundedWhenTheDeviceIsUnknown()
    {
        TransformerConfig trunk = Trunk();
        int small = PrefillMemory.MaxTokens(trunk, false, 2048 * MiB);
        int large = PrefillMemory.MaxTokens(trunk, false, 4096 * MiB);
        Assert.InRange(large, small * 2 - 1, small * 2 + 1);
        Assert.True(PrefillMemory.MaxTokens(trunk, true, 4096 * MiB) < large, "keeping K/V takes room away from the read");
        Assert.Equal(int.MaxValue, PrefillMemory.MaxTokens(trunk, false, 0));
    }

    [Fact]
    public void Require_RefusesALongerReadThanTheFreeMemoryHolds_NamingTheLimit()
    {
        TransformerConfig trunk = Trunk();
        DeviceMemoryUsage usage = new(FreeBytes: 3000 * MiB, TotalBytes: 12288 * MiB, -1, -1, -1, -1);
        int fits = PrefillMemory.MaxTokens(trunk, false, 3000 * MiB);

        PrefillMemory.Require(usage, trunk, fits, false, "test");
        NotSupportedException refusal = Assert.Throws<NotSupportedException>(() => PrefillMemory.Require(usage, trunk, fits + 1, false, "test"));
        Assert.Contains($"about {fits} tokens fit", refusal.Message);
        Assert.Contains("3000 MiB are free", refusal.Message);
    }

    [Fact]
    public void Require_CountsTheIdlePoolAsFree_SoAWarmServiceIsNotRefusedForBuffersItWillReuse()
    {
        TransformerConfig trunk = Trunk();
        DeviceMemoryUsage cold = new(FreeBytes: 500 * MiB, TotalBytes: 12288 * MiB, PoolReservedBytes: 3000 * MiB, PoolUsedBytes: 0, -1, -1);
        PrefillMemory.Require(cold, trunk, 8192, false, "test");
        DeviceMemoryUsage busy = new(FreeBytes: 500 * MiB, TotalBytes: 12288 * MiB, PoolReservedBytes: 3000 * MiB, PoolUsedBytes: 3000 * MiB, -1, -1);
        Assert.Throws<NotSupportedException>(() => PrefillMemory.Require(busy, trunk, 8192, false, "test"));
    }

    [Fact]
    public void Require_NeverRefusesABackendThatDoesNotReportItsMemory()
    {
        using CpuBackend backend = new();
        PrefillMemory.Require(backend, Trunk(), 1_000_000, retainsKv: true, "test");
    }
}

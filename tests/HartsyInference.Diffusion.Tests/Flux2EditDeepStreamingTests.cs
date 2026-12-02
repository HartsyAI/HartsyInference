using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Tests.Shared;
using Xunit;
using Run = HartsyInference.Diffusion.Tests.Flux2EditStreamingFixture.Run;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The FLUX.2 reference-edit pipeline streaming a DiT deeper than the streaming window: two double and four single blocks with
/// random weights, so a forward prefetches, holds and evicts different blocks at once (the parity fixture's three blocks all fit in the
/// window).</summary>
/// <remarks>Synthetic: the weights are random and the outputs are compared only with the same model's resident run. As in
/// <see cref="Flux2EditStreamingTests"/>, the forward runs on the CPU backend and the placement on a wrapper with a stand-in upload cache.</remarks>
[Trait("Category", "SyntheticSmoke")]
[Collection(GlobalKnobStore.Name)]
public sealed class Flux2EditDeepStreamingTests
{
    private const int Forwards = Flux2EditStreamingFixture.Forwards;
    private const int PrefetchAhead = BlockStreamingOptions.DefaultPrefetchAhead;

    [Fact]
    public void AStreamDeeperThanTheWindowLoadsAllButTheLastBlockEachForwardAndReleasesEveryLoad()
    {
        using Flux2EditStreamingFixture fixture = new(deep: true);
        int blocks = fixture.Transformer.BlockCount;
        Assert.True(blocks > PrefetchAhead + 2, "the model must be deeper than the streaming window");

        Run resident = fixture.Edit(LowVramMode.ForceOff);
        Run streamed = fixture.Edit(LowVramMode.ForceOn);

        Assert.Equal(blocks, fixture.Pipeline.LastStreamedBlocks);
        // The first forward loads every block; the last block of a forward is still held when the next one starts, so each later forward
        // loads all but that one.
        Assert.Equal(blocks + (Forwards - 1) * (blocks - 1), fixture.Cache.Loads);
        Assert.Equal(fixture.Cache.Loads, fixture.Cache.Releases);
        Assert.Empty(fixture.Cache.Held);
        Assert.Null(fixture.Transformer.BeforeBlockForward);
        Assert.Equal(resident.Rgb, streamed.Rgb);
    }

    /// <summary>A block's upload fails inside the block hook, in the middle of a forward, while the blocks prefetched ahead of it are still
    /// in flight: every upload that began is evicted, the hook is cleared and every weight is freed.</summary>
    [Fact]
    public void AThrowInsideTheBlockHookWithUploadsInFlightReleasesEveryLoad()
    {
        using Flux2EditStreamingFixture fixture = new(deep: true);
        // The placement primes three blocks; the fifth upload is the prefetch issued from the hook of the first forward's block 2.
        fixture.Cache.FailOnLoad = 5;

        Assert.Throws<InvalidOperationException>(() => fixture.Edit(LowVramMode.ForceOn));

        Assert.Equal(4, fixture.Cache.Loads);
        Assert.True(fixture.Cache.InFlightAtFailure > 0, "an upload was in flight when the hook threw");
        Assert.Equal(fixture.Cache.Loads, fixture.Cache.Releases);
        Assert.Empty(fixture.Cache.Held);
        Assert.Null(fixture.Transformer.BeforeBlockForward);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, fixture.Backend.Freed));
    }
}

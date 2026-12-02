using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Tests.Shared;
using Xunit;
using Run = HartsyInference.Diffusion.Tests.Flux2EditStreamingFixture.Run;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The FLUX.2 reference-edit pipeline with its DiT placed by <see cref="BlockStreamingScope"/>: the loop Open Vision Banana runs
/// (target plus reference tokens, two-pass CFG), streamed and resident, on the tiny checkpoint the diffusers parity fixture was written from.</summary>
/// <remarks>The CPU backend has no device to copy to, so the placement is planned on a wrapper with a stand-in upload cache that counts what it
/// is asked to hold, while the forward runs on the CPU backend itself. What is checked is the pipeline's side: the placement it asks for, what
/// it uploads and frees, and that nothing it uploaded outlives the run. The real transfer and the real free-memory read are CUDA-only and are
/// measured on the real-weight runs. The scope resolves its policy from process-wide knobs, so the class runs in the knob-store collection.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class Flux2EditStreamingTests
{
    private const int GridHeight = Flux2EditStreamingFixture.GridHeight, GridWidth = Flux2EditStreamingFixture.GridWidth;
    private const int Steps = Flux2EditStreamingFixture.Steps, Forwards = Flux2EditStreamingFixture.Forwards;

    /// <summary>A streamed edit and a resident one give the same latents and image. On the CPU backend this cannot fail through the upload
    /// path: the forward reads host tensors whatever the cache does. It proves only that the pipeline's two placements run the same loop
    /// (same steps, same conditioning, the block hook does not disturb the forward). The evidence that streamed device weights reproduce
    /// resident ones is the bit-identical real-weight run on the RTX 3060, recorded in the pull request.</summary>
    [Fact]
    public void AStreamedEditRunsTheSameLoopAsTheResidentEdit()
    {
        using Flux2EditStreamingFixture fixture = new();

        Run resident = fixture.Edit(LowVramMode.ForceOff);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);
        Assert.Equal(0, fixture.Cache.Loads);

        Run streamed = fixture.Edit(LowVramMode.ForceOn);
        Assert.Equal(fixture.Transformer.BlockCount, fixture.Pipeline.LastStreamedBlocks);

        Assert.Equal(Steps, resident.Latents.Count);
        Assert.Equal(Steps, streamed.Latents.Count);
        for (int step = 0; step < Steps; step++)
            Assert.Equal(resident.Latents[step], streamed.Latents[step]);
        Assert.Equal(resident.Rgb, streamed.Rgb);
    }

    [Fact]
    public void EveryBlockLoadIsReleasedWhenAStreamedRunEnds()
    {
        using Flux2EditStreamingFixture fixture = new();
        int blocks = fixture.Transformer.BlockCount;

        fixture.Edit(LowVramMode.ForceOn);

        // Three blocks are too few for a wrapped window, so the stream runs unwrapped: the first forward loads every block, and each later
        // one loads all but the last, which no later block's forward evicts.
        Assert.Equal(blocks + (Forwards - 1) * (blocks - 1), fixture.Cache.Loads);
        Assert.Equal(fixture.Cache.Loads, fixture.Cache.Releases);
        Assert.Empty(fixture.Cache.Held);
        // The hook is the scope's for the loop only, and the weights it placed are freed with it.
        Assert.Null(fixture.Transformer.BeforeBlockForward);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, fixture.Backend.Freed));
    }

    [Fact]
    public void TheAutomaticPolicyKeepsADitThatFitsBesideItsActivationsAndStreamsOneThatDoesNot()
    {
        // Not kept between runs, so the second run is placed from an empty device like the first.
        using Flux2EditStreamingFixture fixture = new(keepModels: false);
        long blocks = 0, widest = 0;
        for (int b = 0; b < fixture.Transformer.BlockCount; b++)
        {
            long bytes = fixture.Transformer.GetBlock(b).EstimatedWeightBytes;
            blocks += bytes;
            widest = Math.Max(widest, bytes);
        }
        long activations = Flux2EditPipeline.ActivationReserveBytes(fixture.TextTokens, 2 * GridHeight * GridWidth, fixture.Config,
            fixture.Transformer.F16BlockLoop);
        long window = StreamingWindow.Bytes(fixture.Transformer, BlockStreamingOptions.DefaultPrefetchAhead);
        Assert.Equal((BlockStreamingOptions.DefaultPrefetchAhead + 2) * widest, window);

        // Exactly the blocks and the activations: resident, with no window charged.
        fixture.Backend.FreeBytes = blocks + activations;
        Run resident = fixture.Edit(LowVramMode.Auto);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);

        // One byte short: blocks stream, and the window is now kept free too. The tiny DiT's window (four blocks at the widest size) is
        // larger than its three blocks, so no block fits beside it and all of them stream.
        Assert.True(window > blocks);
        fixture.Backend.FreeBytes = blocks + activations - 1;
        Run streamed = fixture.Edit(LowVramMode.Auto);
        Assert.Equal(fixture.Transformer.BlockCount, fixture.Pipeline.LastStreamedBlocks);
        Assert.Equal(resident.Rgb, streamed.Rgb);
    }

    [Fact]
    public void AResidentDitIsKeptForTheNextRunAndFreedBeforeANewPromptIsEncoded()
    {
        using Flux2EditStreamingFixture fixture = new(keepModels: true);
        Tensor blockWeight = fixture.Transformer.GetBlock(0).EnumerateWeights().First();

        fixture.Edit(LowVramMode.Auto);
        Assert.DoesNotContain(blockWeight, fixture.Backend.Freed);
        // The second run reuses the placement: its free-memory read would now count the DiT as used, and must not turn it into a stream.
        fixture.Backend.FreeBytes = 0;
        fixture.Edit(LowVramMode.Auto);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);
        Assert.Equal(0, fixture.Backend.FreeCalls);

        // A prompt the cache does not hold needs the text encoder, which cannot sit beside the DiT. The fixture's encoder has no weights, so
        // the encode throws; the DiT must already be off the device by then.
        Assert.ThrowsAny<Exception>(() => fixture.Pipeline.Edit(new IrisZPrompt([1, 2, 3], 0), null, [], fixture.Request(cfg: 1f)));
        Assert.Contains(blockWeight, fixture.Backend.Freed);
    }

    [Fact]
    public void ADitKeptByARunThatForbadeStreamingStaysWhereItIsWhenThePolicyTurnsAutomatic()
    {
        using Flux2EditStreamingFixture fixture = new(keepModels: true);

        // vram.lowVram=off (or a backend with no streaming cache) preloads the DiT without sizing a prefix.
        fixture.Edit(LowVramMode.ForceOff);
        Assert.Equal(0, fixture.Backend.FreeCalls);

        // Under Auto the activations fit beside it: nothing is freed and nothing is uploaded again.
        fixture.Edit(LowVramMode.Auto);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);
        Assert.Equal(0, fixture.Backend.FreeCalls);
        Assert.Equal(0, fixture.Cache.Loads);

        // They no longer fit: the blocks are released and the placement is sized again.
        fixture.Backend.FreeBytes = 0;
        fixture.Edit(LowVramMode.Auto);
        Assert.Equal(fixture.Transformer.BlockCount, fixture.Pipeline.LastStreamedBlocks);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, fixture.Backend.Freed));
    }

    [Fact]
    public void AFailedStreamedRunReleasesItsBlocksAndTheHook()
    {
        using Flux2EditStreamingFixture fixture = new();

        // A cancelled run: the progress callback throws after the first step, with the stream open.
        Assert.Throws<OperationCanceledException>(() => fixture.Edit(LowVramMode.ForceOn, _ => throw new OperationCanceledException()));

        Assert.True(fixture.Cache.Loads > 0, "the first step streamed its blocks before the run was cancelled");
        Assert.Equal(fixture.Cache.Loads, fixture.Cache.Releases);
        Assert.Empty(fixture.Cache.Held);
        Assert.Null(fixture.Transformer.BeforeBlockForward);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, fixture.Backend.Freed));
    }

    /// <summary>The upload of a resident DiT runs out of device memory partway (a backend with no streaming cache holding a DiT larger than
    /// the card, or <c>vram.lowVram=off</c>): no scope exists to release, so the pipeline frees every weight itself.</summary>
    [Fact]
    public void AThrowWhilePreloadingAResidentDitFreesEveryWeight()
    {
        using Flux2EditStreamingFixture fixture = new();
        fixture.Backend.FailOnPreload = 1;

        Assert.Throws<InvalidOperationException>(() => fixture.Edit(LowVramMode.ForceOff));

        Assert.Null(fixture.Transformer.BeforeBlockForward);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, fixture.Backend.Freed));
        // The pipeline is usable afterwards: the next run places the DiT afresh.
        fixture.Backend.FailOnPreload = null;
        fixture.Edit(LowVramMode.ForceOff);
        Assert.Equal(0, fixture.Pipeline.LastStreamedBlocks);
    }

    /// <summary>The first streamed uploads fail while the placement is being opened: the hook the scope had set is cleared, the uploads that
    /// did begin are evicted, and every weight is freed.</summary>
    [Fact]
    public void AThrowWhilePlacingAStreamedDitLeavesNoWeightsAndNoHook()
    {
        using Flux2EditStreamingFixture fixture = new();
        // The placement primes blocks 0, 1 and 2; the second upload fails.
        fixture.Cache.FailOnLoad = 2;

        Assert.Throws<InvalidOperationException>(() => fixture.Edit(LowVramMode.ForceOn));

        Assert.Equal(1, fixture.Cache.Loads);
        Assert.Equal(fixture.Cache.Loads, fixture.Cache.Releases);
        Assert.Empty(fixture.Cache.Held);
        Assert.Null(fixture.Transformer.BeforeBlockForward);
        Assert.All(fixture.Transformer.EnumerateWeights(), weight => Assert.Contains(weight, fixture.Backend.Freed));
    }
}

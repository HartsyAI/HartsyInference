using System.Diagnostics;
using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The per-segment stage timing of the MiniMax-H3 recipe, and the text encoder's preload set. The timing must change neither
/// the output bits nor the tensors a chain makes, and must name each part of a later segment's preparation (the carried tail's encode
/// chunk by chunk); the preload must leave out the host-read embedding table and produce the same output.</summary>
/// <remarks>Non-parallel: the tensor probe is a process-wide seam.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3EncodeStageTests(ITestOutputHelper output)
{
    /// <summary>Tiny-recipe geometry: the shortest chain the planner accepts, two 73-frame segments over a 39-frame carry.</summary>
    private const int Size = 64, SegmentFrames = 73, ChainFrames = 107, Context = 39;

    [Fact]
    public void APhaseLineListsEachStageOnceWithItsCountAndTheTotal()
    {
        using CpuBackend backend = new();
        MiniMaxH3StageClock clock = new("segment 2/3", [backend, null, backend]);
        long ms = Stopwatch.Frequency / 1000;
        string line = clock.Format("prep", [("video encode chunk", 30 * ms, 3), ("prompt cache", 2 * ms, 1)], 40 * ms, 5,
            ["prompt cache: positive hit"]);
        Assert.Equal("[MiniMaxH3] stages segment 2/3 prep: video encode chunk 30 ms (x3) | prompt cache 2 ms | total 40 ms "
            + "| d2h syncs 5 | prompt cache: positive hit", line);
    }

    [Fact]
    public void LapsAccumulateByNameAndAFlushStartsTheNextPhaseEmpty()
    {
        using CpuBackend backend = new();
        List<string> lines = [];
        MiniMaxH3StageClock clock = new("generation", [backend], lines.Add);
        clock.Lap("a");
        clock.Lap("b");
        clock.Lap("a");
        clock.Note("note one");
        clock.Flush("prep");
        clock.Lap("c");
        clock.Flush("finish");

        Assert.Equal(2, lines.Count);
        Assert.StartsWith("[MiniMaxH3] stages generation prep: a ", lines[0]);
        Assert.Contains("ms (x2) | b ", lines[0]);
        Assert.EndsWith("| note one", lines[0]);
        Assert.StartsWith("[MiniMaxH3] stages generation finish: c ", lines[1]);
        Assert.DoesNotContain("note one", lines[1]);
        Assert.DoesNotContain(" a ", lines[1]);
    }

    /// <summary>A two-segment chain through the recipe, with the carried tail VAE-encoded: the stage timing leaves the frames and the
    /// tensor count exactly as they are without it, and the second segment's "prep" line splits the tail encode into its chunks.</summary>
    [Fact]
    public void StageTimingChangesNoChainOutputOrTensorAndNamesTheTailEncodeChunks()
    {
        (byte[] untimed, int untimedEvents, _) = RunChain(stageTiming: false);
        (byte[] timed, int timedEvents, List<string> lines) = RunChain(stageTiming: true);
        foreach (string line in lines)
        {
            output.WriteLine(line);
        }

        Assert.Equal(untimed, timed);
        Assert.Equal(untimedEvents, timedEvents);
        Assert.Equal(4, lines.Count);
        Assert.StartsWith("[MiniMaxH3] stages segment 1/2 prep:", lines[0]);
        Assert.StartsWith("[MiniMaxH3] stages segment 1/2 finish:", lines[1]);
        Assert.StartsWith("[MiniMaxH3] stages segment 2/2 prep:", lines[2]);
        Assert.StartsWith("[MiniMaxH3] stages segment 2/2 finish:", lines[3]);
        Assert.Contains("prompt cache: positive miss", lines[0]);
        Assert.DoesNotContain("video encode", lines[0]);
        // 39 carried frames on 17-frame chunks: three chunks, the last padded by repeating the final frame.
        Assert.Contains("video encoder upload", lines[2]);
        Assert.Contains("video encode chunk", lines[2]);
        Assert.Contains("(x3)", lines[2]);
        Assert.Contains($"video encode {Context} frame(s) {Size}x{Size} as 3 chunk(s) of 17", lines[2]);
        Assert.Contains("prompt cache: positive hit", lines[2]);
        Assert.Contains("step 1 ", lines[2]);
        Assert.Contains("video decode ", lines[1]);
    }

    /// <summary>A cache miss preloads the language blocks only: the embedding table (read on the host) and the vision tower (no vision
    /// input) are not uploaded, where the old set uploaded both, and the generation is bit-identical either way.</summary>
    [Fact]
    public void ATextOnlyMissPreloadsNeitherTheEmbeddingTableNorTheVisionTowerAndChangesNoOutput()
    {
        (byte[] legacy, PreloadRecorder legacyUploads) = RunSingle(new CpuBackend(), legacyTextEncoderPreload: true);
        (byte[] narrowed, PreloadRecorder narrowedUploads) = RunSingle(new CpuBackend(), legacyTextEncoderPreload: false);
        output.WriteLine($"legacy text preload {legacyUploads.TextBytes} bytes, narrowed {narrowedUploads.TextBytes} bytes");

        Assert.Equal(legacy, narrowed);
        Assert.True(legacyUploads.EmbeddingPreloads > 0, "the old preload set should carry the embedding table");
        Assert.Equal(0, narrowedUploads.EmbeddingPreloads);
        Assert.Equal(EmbeddingBytes, legacyUploads.TextBytes - narrowedUploads.TextBytes);
    }

    /// <summary>The tiny text tower's embedding table: the full Qwen vocabulary at the test DiT's text width, F32.</summary>
    internal static long EmbeddingBytes => 151_936L * Duo.MiniMaxH3DuoForwardTests.TextDim * sizeof(float);

    internal static (byte[] Frames, PreloadRecorder Uploads) RunSingle(IBackend inner, bool legacyTextEncoderPreload)
    {
        PreloadRecorder recorder = PreloadRecorder.Create(inner, out IBackend backend);
        try
        {
            using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, videoEncoder: null,
                legacyTextEncoderPreload: legacyTextEncoderPreload);
            recorder.TextBlocks = new HashSet<object>(recipe.TextEncoderPreloadSet(vision: false), ReferenceEqualityComparer.Instance);
            VideoRequest request = new()
            {
                Prompt = "a lighthouse at dusk", Width = Size, Height = Size, Frames = 5, Steps = 2, CfgScale = 1f, Seed = 3,
            };
            VideoGenerationResult result = recipe.Generate(request, Settings(5), progress: null, CancellationToken.None);
            return ([.. result.Frames.SelectMany(static frame => frame.Rgb)], recorder);
        }
        finally
        {
            inner.Dispose();
        }
    }

    private static (byte[] Frames, int Events, List<string> Lines) RunChain(bool stageTiming)
    {
        using CpuBackend backend = new();
        using MiniMaxH3TinyVideoEncoder encoder = new();
        List<string> lines = [];
        using MiniMaxH3RecipePipeline recipe = MiniMaxH3TinyRecipe.BuildPipeline(backend, encoder.Encoder, stageTiming,
            lines.Add);
        VideoRequest request = new()
        {
            Prompt = "a lighthouse at dusk", Width = Size, Height = Size, Frames = SegmentFrames, Steps = 1, CfgScale = 1f,
            Seed = 3, ChainTotalFrames = ChainFrames, ChainContextFrames = Context,
        };
        using TensorFaultProbe counter = new();
        VideoGenerationResult result = recipe.Generate(request, Settings(SegmentFrames), progress: null,
            CancellationToken.None);
        return ([.. result.Frames.SelectMany(static frame => frame.Rgb)], counter.Events, lines);
    }

    private static VideoEffectiveSettings Settings(int frames) => new()
    {
        Width = Size,
        Height = Size,
        Frames = frames,
        Fps = 24,
        Steps = frames == 5 ? 2 : 1,
        CfgScale = 1f,
        Seed = 3,
        ReferenceSizing = VideoReferenceSizing.Native,
        LockedFields = VideoLockedFields.None,
    };

    /// <summary>Sees every <see cref="IBackend.PreloadWeights"/> call before forwarding it to the real backend, and records how many
    /// text-encoder bytes it carried and whether the embedding table was among them (and resident afterwards).</summary>
    public class PreloadRecorder : DispatchProxy
    {
        private IBackend _inner = null!;

        /// <summary>The text encoder's language-block weights; a preload carrying any of them is the text encoder's.</summary>
        internal HashSet<object> TextBlocks { get; set; } = new(ReferenceEqualityComparer.Instance);

        /// <summary>Calls that carried the embedding table.</summary>
        public int EmbeddingPreloads { get; private set; }

        /// <summary>Whether the embedding table was device-resident right after a preload that the recipe sent.</summary>
        public bool EmbeddingResidentAfterPreload { get; private set; }

        /// <summary>Bytes of the preloads that carried text-encoder weights (the tiny tower's width-5 tensors).</summary>
        public long TextBytes { get; private set; }

        public static PreloadRecorder Create(IBackend inner, out IBackend forwarding)
        {
            IBackend proxy = Create<IBackend, PreloadRecorder>();
            PreloadRecorder recorder = (PreloadRecorder)(object)proxy;
            recorder._inner = inner;
            forwarding = ForwardingBackend.Create(inner, intercept: proxy,
                intercepted: new HashSet<string>(StringComparer.Ordinal) { nameof(IBackend.PreloadWeights) });
            return recorder;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name != nameof(IBackend.PreloadWeights))
            {
                throw new NotSupportedException(targetMethod?.Name);
            }
            List<Tensor> weights = [.. (IEnumerable<Tensor>)args![0]!];
            _inner.PreloadWeights(weights);
            Tensor? embedding = weights.Find(static w => w.Shape.Rank == 2 && w.Shape[0] == 151_936);
            if (embedding is not null)
            {
                EmbeddingPreloads++;
                EmbeddingResidentAfterPreload |= _inner.IsWeightResident(embedding);
            }
            if (weights.Exists(TextBlocks.Contains))
            {
                TextBytes += weights.Sum(static w => w.DType.ComputeByteCount(w.ElementCount));
            }
            return null;
        }
    }
}

/// <summary>The text encoder's narrowed preload on a CUDA device: the embedding table stays on the host (it was resident after the old
/// preload), and the generation is bit-identical to the old preload's.</summary>
[Trait("Category", "GpuIntegration")]
[Collection(MiniMaxH3GpuAllocatorCollection.Name)]
public sealed class MiniMaxH3EncodeStageGpuTests
{
    [CudaDeviceFact]
    public void ATextOnlyMissLeavesTheEmbeddingTableOffTheDeviceAndChangesNoOutput()
    {
        (byte[] legacy, MiniMaxH3EncodeStageTests.PreloadRecorder legacyUploads) =
            MiniMaxH3EncodeStageTests.RunSingle(GpuDevices.OpenCuda(), legacyTextEncoderPreload: true);
        (byte[] narrowed, MiniMaxH3EncodeStageTests.PreloadRecorder narrowedUploads) =
            MiniMaxH3EncodeStageTests.RunSingle(GpuDevices.OpenCuda(), legacyTextEncoderPreload: false);

        Assert.Equal(legacy, narrowed);
        Assert.True(legacyUploads.EmbeddingResidentAfterPreload, "the old preload should have made the embedding table resident");
        Assert.Equal(0, narrowedUploads.EmbeddingPreloads);
        Assert.False(narrowedUploads.EmbeddingResidentAfterPreload);
        Assert.Equal(MiniMaxH3EncodeStageTests.EmbeddingBytes, legacyUploads.TextBytes - narrowedUploads.TextBytes);
    }
}

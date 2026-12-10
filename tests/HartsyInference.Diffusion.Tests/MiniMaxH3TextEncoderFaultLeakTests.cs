using System.Security.Cryptography;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The MiniMax-H3 text encoder releases every tensor it made when an allocation inside an encode faults: each language layer's
/// temporaries, and the returned <c>states</c> copy until it is handed back. A clean encode is unchanged, which the pinned event counts
/// and the printed hidden-state digests (compared against main's by hand; a pinned CPU hash would break on another machine's SIMD path)
/// show.</summary>
/// <remarks>Non-parallel: the tensor probe is a process-wide seam.</remarks>
[Collection(GlobalKnobStore.Name)]
public sealed class MiniMaxH3TextEncoderFaultLeakTests(ITestOutputHelper output)
{
    private const int Size = 64;

    /// <summary>Tensor events of one clean encode, recorded at the pin 1fcb4b6ff (main) before this change. They do not depend on
    /// the SIMD path, so any allocation added to or removed from the success path fails here.</summary>
    private const int MainTextEvents = 132, MainWeightedEvents = 136, MainVisionEvents = 1040;

    /// <summary>A fault at every tensor event of a text-only encode with a weighted prompt (so the CondScale copy runs) leaves no
    /// tensor behind.</summary>
    [Fact]
    public void AFaultAtEveryEventOfATextEncodeLeavesNoTensor()
    {
        using MiniMaxH3TinyRecipe.TextTower tower = MiniMaxH3TinyRecipe.BuildTextEncoder(withVision: false);
        using Qwen2Tokenizer tokenizer = new();
        Sweep(tower, MiniMaxH3TextEncoding.Build(tokenizer.EncodeRawByteLevel, "a (lighthouse:1.5) at dusk"), image: null);
    }

    /// <summary>The same sweep on an encode with a vision input: the vision tower runs, its tokens are spliced and the deepstack
    /// features are injected into the first layers.</summary>
    [Fact]
    public void AFaultAtEveryEventOfAVisionEncodeLeavesNoTensor()
    {
        using MiniMaxH3TinyRecipe.TextTower tower = MiniMaxH3TinyRecipe.BuildTextEncoder(withVision: true);
        using Qwen2Tokenizer tokenizer = new();
        using Tensor image = Image();
        Sweep(tower, VisionPresentation(tower, tokenizer), image);
    }

    /// <summary>A clean encode makes exactly the tensors main made and leaves none. The digests of the hidden states are printed for
    /// the by-hand comparison against main's (see the PR).</summary>
    [Fact]
    public void ACleanEncodeIsMainsBitForBit()
    {
        using Qwen2Tokenizer tokenizer = new();
        List<int> counts = [];
        using (MiniMaxH3TinyRecipe.TextTower text = MiniMaxH3TinyRecipe.BuildTextEncoder(withVision: false))
        {
            Check("text", text, MiniMaxH3TextEncoding.Build(tokenizer.EncodeRawByteLevel, "a lighthouse at dusk"), null);
            Check("weighted", text, MiniMaxH3TextEncoding.Build(tokenizer.EncodeRawByteLevel, "a (lighthouse:1.5) at dusk"), null);
        }
        using MiniMaxH3TinyRecipe.TextTower vision = MiniMaxH3TinyRecipe.BuildTextEncoder(withVision: true);
        using Tensor image = Image();
        Check("vision", vision, VisionPresentation(vision, tokenizer), image);
        Assert.Equal([MainTextEvents, MainWeightedEvents, MainVisionEvents], counts);

        void Check(string name, MiniMaxH3TinyRecipe.TextTower tower, MiniMaxH3TextEncoding.Encoded presentation, Tensor? image)
        {
            using CpuBackend backend = new();
            byte[] warm = Digest(tower, backend, presentation, image);
            int events;
            byte[] measured;
            using (TensorFaultProbe probe = new())
            {
                measured = Digest(tower, backend, presentation, image);
                events = probe.Events;
                List<string> leaks = probe.Leaks();
                Assert.True(leaks.Count == 0, string.Join(Environment.NewLine, leaks));
            }
            output.WriteLine($"{name}: sha256 {Convert.ToHexString(warm)}, {events} tensor events");
            Assert.Equal(warm, measured);
            counts.Add(events);
        }
    }

    private static byte[] Digest(MiniMaxH3TinyRecipe.TextTower tower, CpuBackend backend, MiniMaxH3TextEncoding.Encoded presentation,
        Tensor? image)
    {
        MiniMaxH3TextEncoder.Result result = tower.Encoder.Encode(backend, presentation, image is null ? null : [image]);
        using Tensor states = result.HiddenStates;
        return SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(states.AsSpan<float>()));
    }

    /// <summary>Faults each event of one encode in turn, every one with no stride, and asserts each run raised the injected fault on
    /// the event the counting run recorded and left no tensor. An unfaulted encode must leave none either.</summary>
    /// <remarks>Three events per encode may leave exactly one rope table, because their leak sits outside this file:
    /// <list type="bullet">
    /// <item>the host sin table's creation: <c>MRopeTable.BuildTensors</c> (Core) creates <c>sin</c> outside its try, so the
    /// cos table is left (fixed by open PR #1760);</item>
    /// <item>the resident cos and resident sin tables' creations: <c>TextEncoderTensorHelpers.MakeResidentCopy</c> creates its
    /// output before the try whose finally releases the host table it was handed, so that host table is left.</item>
    /// </list>
    /// Any other leak at those events, or any leak elsewhere, fails.</remarks>
    private void Sweep(MiniMaxH3TinyRecipe.TextTower tower, MiniMaxH3TextEncoding.Encoded presentation, Tensor? image)
    {
        using CpuBackend backend = new();
        void Encode() => tower.Encoder.Encode(backend, presentation, image is null ? null : [image]).HiddenStates.Dispose();
        Encode();
        List<TensorShape> shapes = [];
        HashSet<int> outsideThisFile = [];
        TensorShape ropeShape = new(1, presentation.TokenIds.Length, MiniMaxH3TinyRecipe.TextHeadDim);
        int ropeCreations = 0;
        using (TensorFaultProbe counter = new()
        {
            FailWhen = (creation, tensor) =>
            {
                shapes.Add(tensor.Shape);
                // The rope tables: host cos (1), host sin (2), resident cos (3), resident sin (4). The layers' own [1, tokens, 4]
                // temporaries come after them.
                if (creation && tensor.Shape.Equals(ropeShape) && ++ropeCreations is >= 2 and <= 4)
                {
                    outsideThisFile.Add(shapes.Count);
                }
                return false;
            },
        })
        {
            Encode();
            Assert.True(counter.Leaks().Count == 0, string.Join(Environment.NewLine, counter.Leaks()));
        }
        Assert.Equal(3, outsideThisFile.Count);

        List<string> failures = [];
        for (int n = 1; n <= shapes.Count; n++)
        {
            using TensorFaultProbe probe = new() { FailAtEvent = n };
            Exception? error = Record.Exception(Encode);
            string at = $"event {n} ({shapes[n - 1]})";
            if (probe.FaultSite is null || probe.FaultTensor is null)
            {
                failures.Add($"{at}: no fault was raised.");
                continue;
            }
            if (!probe.FaultTensor.Shape.Equals(shapes[n - 1]))
            {
                failures.Add($"{at}: the fault landed on {probe.FaultTensor.Shape}, not the recorded event.");
            }
            if (error is not InjectedTensorFault)
            {
                failures.Add($"{at}: {(error is null ? "no exception" : error.GetType().Name + ": " + error.Message)}");
            }
            List<string> leaks = probe.Leaks();
            if (outsideThisFile.Contains(n) && leaks.Count == 1 && leaks[0].Contains($"{ropeShape} F32 never disposed", StringComparison.Ordinal))
            {
                // Owned outside this file (see the remarks).
                continue;
            }
            failures.AddRange(leaks.Select(leak => $"{at}: {leak}"));
        }

        output.WriteLine($"{shapes.Count} events, each faulted; {failures.Count} problems; events {string.Join(", ", outsideThisFile)} "
            + "may leave one rope table (owned outside this file).");
        Assert.True(failures.Count == 0, $"{failures.Count} problems:{Environment.NewLine}"
            + string.Join(Environment.NewLine, failures.Take(60)));
    }

    private static MiniMaxH3TextEncoding.Encoded VisionPresentation(MiniMaxH3TinyRecipe.TextTower tower, Qwen2Tokenizer tokenizer) =>
        MiniMaxH3TextEncoding.Build(tokenizer.EncodeRawByteLevel, "a (lighthouse:1.5) at dusk",
            [MiniMaxH3TextEncoding.Image(tower.Encoder.VisionTokenCount(Size, Size))]);

    private static Tensor Image()
    {
        Tensor image = new(new TensorShape(3, Size, Size), DType.F32);
        Random random = new(5);
        Span<float> values = image.AsSpan<float>();
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (float)random.NextDouble();
        }
        return image;
    }
}

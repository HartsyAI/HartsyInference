using System.Globalization;
using HartsyInference.Audio.Models.LongCat;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Lora;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The activation peak of one LongCat-Video-Avatar 1.6 forward on CUDA against the estimate's headroom
/// (<see cref="LongCatRecipeSupport.ActivationHeadroomBytes"/>). The released INT8 DiT is cut to its first two blocks, resident, with the LoRA pair
/// attached (DMD gate on), weight-only INT8, and a later run's five conditioning latents at the 832x480 latent grid, for several clip lengths, with the
/// self-attention F16 knob on and off. Each forward's peak is the pool's reserved high-water above its reservation before the forward, plus the device
/// memory held outside the pool after it. A forward runs every block the same way, so two blocks give the whole DiT's activation peak. Each point is
/// printed with the attention rows that ran and their query and key lengths, and appended to the file HARTSY_LONGCAT_PEAK_OUT names. Runs only when
/// HARTSY_LONGCAT_INT8_INDEX names the 1.6 release's index, loraA and loraB sit beside its folder, and a CUDA device opens.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class LongCatActivationPeakGpuTests(ITestOutputHelper output)
{
    private const string EnvName = "HARTSY_LONGCAT_INT8_INDEX";
    private const int LatentHeight = 60, LatentWidth = 104, TextRows = 512, ValidTokens = 16, CondLatents = 5;
    private static readonly int[] Frames = [6, 16, 20, 25];

    [PeakFact]
    public void ForwardPeakIsCoveredByTheHeadroom()
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(Environment.GetEnvironmentVariable(EnvName)!))!;
        using CudaBackend cuda = GpuDevices.OpenCuda();
        List<string> lines = [];
        foreach (bool f16 in new[] { true, false })
            Arm(cuda, directory, f16, lines);
        foreach (string line in lines)
            output.WriteLine(line);
        Assert.All(lines, static line => Assert.DoesNotContain("OVER", line, StringComparison.Ordinal));
    }

    private static void Arm(CudaBackend cuda, string directory, bool f16, List<string> lines)
    {
        using LongCatCheckpoint release = LongCatCheckpoint.Open(directory);
        LongCatConfig config = release.Config with { Depth = 2 };
        // Every block's weights stay in the map (mapped, not read): a gated LoRA is applied whole, and the two-block DiT loads only blocks 0 and 1.
        Dictionary<string, Tensor> weights = new(release.Weights, StringComparer.Ordinal);
        using IDisposable prepared = QuantizedWeightPolicy.PrepareForBackends(weights, [cuda], DType.F32);
        LongCatRecipeSupport.ApplyInt8WeightOnly(weights);
        LongCatRecipeSupport.LongCatLoraFiles files = LongCatRecipeSupport.Avatar16LoraFiles(directory);
        using LoraFile dmd = LoraFile.Load(files.DmdPath);
        using LoraFile opsd = LoraFile.Load(files.OpsdPath);
        AdjunctGate dmdGate = new(), opsdGate = new();
        using IDisposable? stack = RecipeLoraMerge.Apply((IReadOnlyList<LoraResolver.LoraSpec>?)null, cuda,
            new LoraMergeTargets { Transformer = weights }, "LongCatPeak",
            [new GatedLora(dmd, dmdGate, 1f, BorrowFactors: true), new GatedLora(opsd, opsdGate, 1f, BorrowFactors: true)]);
        using LongCatTransformer dit = new(config);
        dit.AllowF16Attention = f16;
        dit.LoadWeights(weights, release.IsInt8);
        cuda.PreloadWeights(dit.EnumerateWeights());
        using IDisposable gate = dmdGate.Enable(1f);
        try
        {
            // A warm-up forward first: the plan caches and workspaces the first call creates are not the step's activations.
            MeasureForward(cuda, dit, config, Frames[0]);
            foreach (int frames in Frames)
                lines.Add(Point(cuda, dit, config, frames, f16));
        }
        finally
        {
            cuda.FreeWeights(dit.EnumerateWeights());
            cuda.TrimMemoryPool();
        }
    }

    /// <summary>Measures one forward and formats its line, marked OVER when the peak is above the estimate's whole headroom.</summary>
    private static string Point(CudaBackend cuda, LongCatTransformer dit, LongCatConfig config, int frames, bool f16)
    {
        using AttentionEvidenceSession evidence = AttentionEvidence.Begin();
        (long reserved, long nonPool) = MeasureForward(cuda, dit, config, frames);
        string calls = string.Join(" ", evidence.Snapshot()
            .Where(static e => e.Kind == AttentionEvidenceKind.Execution && e.QueryTokens > 1000)
            .Select(static e => $"{e.Implementation}:{e.QueryTokens}x{e.KeyCapacity}").Distinct());
        long tokens = LongCatRecipeSupport.TokenCount(frames, LatentHeight, LatentWidth);
        long headroom = LongCatRecipeSupport.ActivationHeadroomBytes(tokens, config.HiddenSize, config.FfnHiddenDim);
        string line = string.Create(CultureInfo.InvariantCulture,
            $"{cuda.Capabilities.Name} f16={f16} frames={frames} tokens={tokens} poolReservedPeakMiB={reserved >> 20} nonPoolMiB={nonPool >> 20} "
            + $"bytesPerToken={(double)(reserved + nonPool) / tokens:F0} headroomMiB={headroom >> 20} attention=[{calls}]");
        if (reserved + nonPool > headroom)
            line += " OVER";
        if (Environment.GetEnvironmentVariable("HARTSY_LONGCAT_PEAK_OUT") is { Length: > 0 } outPath)
            File.AppendAllLines(outPath, [line]);
        return line;
    }

    /// <summary>One forward's pool reserved peak above the reservation before it, and the device memory it held outside the pool after it.</summary>
    private static (long Reserved, long NonPool) MeasureForward(CudaBackend cuda, LongCatTransformer dit, LongCatConfig config, int frames)
    {
        int pixelFrames = 1 + 4 * (frames - 1);
        using Tensor latent = LongCatTestData.Latent(config, frames, LatentHeight, LatentWidth, seed: 3);
        using Tensor text = LongCatTestData.Random(new TensorShape(TextRows, config.CaptionChannels), 4, scale: 0.4f);
        using Tensor windows = LongCatTestData.Random(new TensorShape(pixelFrames, LongCatAudioLayout.Whisper.WindowValues), 5);
        using Tensor audio = dit.ProjectAudio(cuda, windows, frames);
        LongCatConditioning conditioning = new(NumCondLatents: CondLatents);
        float[] timesteps = conditioning.FrameTimesteps(900f, frames);
        cuda.Sync();
        cuda.TrimMemoryPool();
        long freeBefore = cuda.FreeMemoryBytes();
        (long reservedBefore, _) = cuda.GetMemPoolUsage();
        cuda.GetMemPoolHighWater(reset: true);
        using (Tensor velocity = dit.Forward(cuda, latent, text, timesteps, in conditioning, ValidTokens, audio))
            cuda.Sync();
        (long reservedHigh, _) = cuda.GetMemPoolHighWater(reset: false);
        (long reservedAfter, _) = cuda.GetMemPoolUsage();
        long nonPool = freeBefore - cuda.FreeMemoryBytes() - (reservedAfter - reservedBefore);
        cuda.TrimMemoryPool();
        return (reservedHigh - reservedBefore, Math.Max(0, nonPool));
    }

    private sealed class PeakFactAttribute : FactAttribute
    {
        public PeakFactAttribute()
        {
            string? index = Environment.GetEnvironmentVariable(EnvName);
            if (string.IsNullOrWhiteSpace(index) || !File.Exists(index))
            {
                Skip = $"SKIPPED: {EnvName} is unset or not an existing file.";
                return;
            }
            LongCatRecipeSupport.LongCatLoraFiles files = LongCatRecipeSupport.Avatar16LoraFiles(Path.GetDirectoryName(Path.GetFullPath(index))!);
            if (!File.Exists(files.DmdPath) || !File.Exists(files.OpsdPath))
                Skip = $"SKIPPED: the 1.6 loraA and loraB are not beside {index}.";
            else if (GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}).";
        }
    }
}

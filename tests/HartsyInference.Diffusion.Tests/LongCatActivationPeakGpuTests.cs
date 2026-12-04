using System.Globalization;
using System.Runtime.InteropServices;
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

/// <summary>The activation peak of one LongCat-Video-Avatar forward on CUDA, measured: the released INT8 DiT cut to its first two blocks, resident,
/// with the 1.6 LoRA pair attached (DMD gate on), weight-only INT8, and a later run's five conditioning latents, at the 832x480 latent grid for three
/// clip lengths, with the self-attention F16 knob on and off. Each forward resets the allocator pool's high-water mark and reads it after: the
/// activation peak is the pool's used high-water less its used bytes before the forward. A forward runs all blocks the same way, so two blocks give
/// the peak of the whole DiT's forward. The lines it prints calibrate <see cref="LongCatRecipeSupport.ActivationHeadroomBytes"/>; the test asserts
/// only that the estimate's per-token and tile terms cover the measurement. Runs only when HARTSY_LONGCAT_INT8_INDEX names the 1.6 release's index
/// (loraA and loraB beside its folder) and a CUDA device opens.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class LongCatActivationPeakGpuTests(ITestOutputHelper output)
{
    private const string EnvName = "HARTSY_LONGCAT_INT8_INDEX";
    private const int LatentHeight = 60, LatentWidth = 104, TextRows = 512, ValidTokens = 16, CondLatents = 5;
    private static readonly int[] Frames = [6, 16, 25];

    [PeakFact]
    public void ForwardPeakIsCoveredByThePerTokenEstimate()
    {
        string index = Path.GetFullPath(Environment.GetEnvironmentVariable(EnvName)!);
        string directory = Path.GetDirectoryName(index)!;
        using CudaBackend cuda = GpuDevices.OpenCuda();
        List<string> lines = [];
        foreach (bool f16 in new[] { true, false })
            Arm(cuda, directory, f16, lines);
        foreach (string line in lines)
            output.WriteLine(line);
        Assert.All(lines, static line => Assert.DoesNotContain("OVER", line));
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
            {
                using AttentionEvidenceSession evidence = AttentionEvidence.Begin();
                (long peak, long reserved, long nonPool) = MeasureForward(cuda, dit, config, frames);
                string rows = string.Join(",", evidence.Snapshot()
                    .Where(static e => e.Kind == AttentionEvidenceKind.Execution && e.QueryTokens > 1000)
                    .Select(static e => e.Implementation).Distinct());
                long tokens = LongCatRecipeSupport.TokenCount(frames, LatentHeight, LatentWidth);
                long headroom = LongCatRecipeSupport.ActivationHeadroomBytes(tokens, config.HiddenSize, config.FfnHiddenDim);
                long estimate = headroom - LongCatRecipeSupport.FixedPoolBytes - LongCatRecipeSupport.SafetyBytes;
                lines.Add(string.Create(CultureInfo.InvariantCulture,
                    $"{cuda.Capabilities.Name} f16={f16} frames={frames} tokens={tokens} poolPeakMiB={peak >> 20} poolReservedPeakMiB={reserved >> 20} nonPoolMiB={nonPool >> 20} "
                    + $"perTokenAndTileEstimateMiB={estimate >> 20} bytesPerToken={(double)peak / tokens:F0} attention=[{rows}]"));
                if (peak + nonPool > headroom)
                    lines[^1] += $" OVER the headroom's {headroom >> 20} MiB";
                // Each line is written as it is measured, so a later failure keeps the earlier points.
                if (Environment.GetEnvironmentVariable("HARTSY_LONGCAT_PEAK_OUT") is { Length: > 0 } outPath)
                    File.AppendAllLines(outPath, [lines[^1]]);
            }
        }
        finally
        {
            cuda.FreeWeights(dit.EnumerateWeights());
            cuda.TrimMemoryPool();
        }
    }

    /// <summary>One forward's pool peak above its starting use, the pool's reserved peak above its starting reservation (what the driver sees), and
    /// the device memory it held outside the pool after it (workspaces).</summary>
    private static (long Peak, long Reserved, long NonPool) MeasureForward(CudaBackend cuda, LongCatTransformer dit, LongCatConfig config, int frames)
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
        (long reservedBefore, long usedBefore) = cuda.GetMemPoolUsage();
        ResetHighWater();
        using (Tensor velocity = dit.Forward(cuda, latent, text, timesteps, in conditioning, ValidTokens, audio))
            cuda.Sync();
        long usedHigh = Read(UsedMemHigh), reservedHigh = Read(ReservedMemHigh);
        (long reservedAfter, _) = cuda.GetMemPoolUsage();
        long nonPool = freeBefore - cuda.FreeMemoryBytes() - (reservedAfter - reservedBefore);
        cuda.TrimMemoryPool();
        return (usedHigh - usedBefore, reservedHigh - reservedBefore, Math.Max(0, nonPool));
    }

    private const int ReservedMemHigh = 6, UsedMemHigh = 8;

    private static void ResetHighWater()
    {
        nint pool = Pool();
        ulong zero = 0;
        Check(cuMemPoolSetAttribute(pool, ReservedMemHigh, ref zero));
        Check(cuMemPoolSetAttribute(pool, UsedMemHigh, ref zero));
    }

    private static long Read(int attribute)
    {
        Check(cuMemPoolGetAttribute(Pool(), attribute, out ulong value));
        return (long)value;
    }

    private static nint Pool()
    {
        Check(cuDeviceGetDefaultMemPool(out nint pool, 0));
        return pool;
    }

    private static void Check(int result)
    {
        if (result != 0)
            throw new InvalidOperationException($"A CUDA memory-pool call failed with {result}.");
    }

    [DllImport("nvcuda")]
    private static extern int cuDeviceGetDefaultMemPool(out nint pool, int device);

    [DllImport("nvcuda")]
    private static extern int cuMemPoolGetAttribute(nint pool, int attribute, out ulong value);

    [DllImport("nvcuda")]
    private static extern int cuMemPoolSetAttribute(nint pool, int attribute, ref ulong value);

    private sealed class PeakFactAttribute : FactAttribute
    {
        public PeakFactAttribute()
        {
            string? index = Environment.GetEnvironmentVariable(EnvName);
            if (string.IsNullOrWhiteSpace(index) || !File.Exists(index))
                Skip = $"SKIPPED: {EnvName} is unset or not an existing file.";
            else if (GpuDevices.CudaFailure is { } failure)
                Skip = $"SKIPPED: no usable CUDA device ({failure}).";
        }
    }
}

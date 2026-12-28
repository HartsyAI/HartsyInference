using System.Diagnostics;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.FastFrames;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests;

/// <summary>A fact skipped unless both <c>FF_REAL_CONVERSION_PT</c> and <c>FF_REAL_CONVERSION_ST</c> name files. It does not look at
/// <c>FF_REAL_PARITY_DIR</c>, which belongs to the parity fact.</summary>
internal sealed class ConversionFactAttribute : FactAttribute
{
    public ConversionFactAttribute()
    {
        if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("FF_REAL_CONVERSION_PT"))
            || string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("FF_REAL_CONVERSION_ST")))
        {
            Skip = "SKIPPED: FF_REAL_CONVERSION_PT and FF_REAL_CONVERSION_ST must both name the pickle and the converted file.";
        }
    }
}

/// <summary>The converted S generator equals the engine's own read of the Causal Forcing++ pickle, tensor for tensor. Both sides
/// go through the engine's reader (<c>PytorchEnvelopeReader</c> for the pickle, safetensors for the converted file), so this shows
/// the converter wrote what the reader read; it does not check the reader against upstream's <c>torch.load</c>, which the runbook
/// does not allow. Gated on <c>FF_REAL_CONVERSION_PT</c> and <c>FF_REAL_CONVERSION_ST</c> only.</summary>
public sealed class FastFramesConversionTests(ITestOutputHelper output)
{
    private const string Prefix = "model._fsdp_wrapped_module.";

    private sealed class ArchiveFactAttribute : FactAttribute
    {
        public ArchiveFactAttribute()
        {
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("FF_REAL_CONVERSION_PT")))
                Skip = "Set FF_REAL_CONVERSION_PT to a local FastFrames-S training archive.";
        }
    }

    [ArchiveFact]
    [Trait("Category", "Integration")]
    public void ArchiveForecastMatchesTheActualOwnedTensorsAtBothLoadPrecisions()
    {
        string path = Environment.GetEnvironmentVariable("FF_REAL_CONVERSION_PT")!;
        IReadOnlyList<PytorchTensorDescriptor> descriptors = FastFramesRecipe.InspectGenerator(path);
        Assert.NotEmpty(descriptors);
        using Process process = Process.GetCurrentProcess();
        foreach (bool cpu in new[] { false, true })
        {
            DType target = FastFramesRecipe.GeneratorType(cpu);
            HostMemoryEstimate estimate = FastFramesLoadProfile.FromDescriptors(descriptors, cpu, new(0), new(0)).Estimate;
            List<IDisposable> loaders = [];
            try
            {
                Dictionary<string, Tensor> weights = FastFramesRecipe.ReadGenerator(path, target, cpu, loaders);
                Assert.Equal(descriptors.Count, weights.Count);
                Assert.All(weights.Values, weight => Assert.Equal(target, weight.DType));
                long bytes = weights.Values.Sum(static tensor => tensor.DType.ComputeByteCount(tensor.Shape.ElementCount));
                Assert.Equal(estimate.OwnedBytes - estimate.ConversionScratchBytes, bytes);
                process.Refresh();
                output.WriteLine($"{target.Name} tensors={weights.Count} retained={bytes} conversionPeak={estimate.OwnedBytes} "
                    + $"workingSet={process.WorkingSet64} private={process.PrivateMemorySize64} processPeak={process.PeakWorkingSet64}");
            }
            finally
            {
                foreach (IDisposable loader in loaders) loader.Dispose();
            }
            process.Refresh();
            output.WriteLine($"After disposal workingSet={process.WorkingSet64} private={process.PrivateMemorySize64}");
        }
    }

    private sealed class CompanionsFactAttribute : FactAttribute
    {
        public CompanionsFactAttribute()
        {
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("FF_REAL_COMPANIONS")))
                Skip = "Set FF_REAL_COMPANIONS to the local FastFrames-S generator with both companions.";
        }
    }

    [CompanionsFact]
    [Trait("Category", "Integration")]
    public void TheSidecarForecastMatchesTheLoadersOwnedF32Weights()
    {
        string path = Environment.GetEnvironmentVariable("FF_REAL_COMPANIONS")!;
        (string refinerPath, string decoderPath) = FastFramesRecipe.Companions(path);
        FastFramesCompanion kv = FastFramesCompanion.Refiner(SafeTensorHeaderReader.Read(refinerPath));
        FastFramesCompanion pixel = FastFramesCompanion.Decoder(SafeTensorHeaderReader.Read(decoderPath));
        using CheckpointSource refinerFile = CheckpointSource.Open(refinerPath);
        using FastFramesKvRefiner refiner = new(FastFramesKvRefiner.DetectConfig(refinerFile.Weights, 12));
        refiner.LoadWeights(refinerFile.Weights);
        using CheckpointSource decoderFile = CheckpointSource.Open(decoderPath);
        using FastFramesPixelDecoder decoder = new(FastFramesPixelDecoder.DetectConfig(decoderFile.Weights));
        decoder.LoadWeights(decoderFile.Weights);
        Assert.Equal(kv.Retained, Count(refiner.EnumerateWeights()));
        Assert.Equal(pixel.Retained, Count(decoder.EnumerateWeights()));
        using Process process = Process.GetCurrentProcess();
        output.WriteLine($"KV retained={kv.Retained} peak={kv.Peak}, pixel retained={pixel.Retained} peak={pixel.Peak}, "
            + $"combined workingSet={process.WorkingSet64} private={process.PrivateMemorySize64} processPeak={process.PeakWorkingSet64}");

        static long Count(IEnumerable<Tensor> tensors) =>
            tensors.Sum(static tensor => tensor.DType.ComputeByteCount(tensor.Shape.ElementCount));
    }

    private sealed class EncoderFactAttribute : FactAttribute
    {
        public EncoderFactAttribute()
        {
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("FF_REAL_UMT5")))
                Skip = "Set FF_REAL_UMT5 to the local scaled FP8 umT5-XXL checkpoint.";
        }
    }

    [EncoderFact]
    [Trait("Category", "Integration")]
    public void TheUmT5ProfileMatchesPreparedWeightsAndEncoderDisposal()
    {
        string path = Environment.GetEnvironmentVariable("FF_REAL_UMT5")!;
        SafeTensorHeader header = SafeTensorHeaderReader.Read(path);
        FastFramesEncoder profile = Assert.IsType<FastFramesEncoder>(
            FastFramesEncoder.FromDescriptors(header.Tensors, header.FileLength, T5TextEncoderConfig.Umt5Xxl));
        List<IDisposable> loaders = [];
        using Process process = Process.GetCurrentProcess();
        T5TextEncoder encoder;
        try
        {
            (encoder, _) = VideoRecipeUtils.LoadUmt5(path, loaders);
            Assert.Contains(encoder, loaders);
            // This release stores all projections in FP8 and all F32 loader outputs are private copies.
            long bytes = encoder.EnumerateWeights().Where(t => t.DType == DType.F32)
                .Sum(t => t.ElementCount * sizeof(float));
            Assert.Equal(profile.Retained, bytes);
            Assert.Equal(profile.PromptBytes, FastFramesEncoder.MissingPromptBytes(encoder));
            process.Refresh();
            output.WriteLine($"Retained={bytes} prompt={profile.PromptBytes}, workingSet={process.WorkingSet64} "
                + $"private={process.PrivateMemorySize64} processPeak={process.PeakWorkingSet64}");
        }
        finally
        {
            new CompositeDisposable([.. loaders]).Dispose();
        }
        Assert.Throws<ObjectDisposedException>(() => FastFramesEncoder.MissingPromptBytes(encoder));
        process.Refresh();
        output.WriteLine($"After disposal workingSet={process.WorkingSet64} private={process.PrivateMemorySize64}");
    }

    [ConversionFact]
    public void TheConvertedSGeneratorEqualsTheEngineReadOfThePickle()
    {
        string pt = Environment.GetEnvironmentVariable("FF_REAL_CONVERSION_PT")!;
        string st = Environment.GetEnvironmentVariable("FF_REAL_CONVERSION_ST")!;

        List<IDisposable> loaders = [];
        try
        {
            // The engine's read of the pickle, as the converter reads it: F32 copies under generator_ema, the wrapper prefix stripped.
            Dictionary<string, Tensor> fromPickle = FastFramesRecipe.ReadGenerator(pt, DType.F32, castForCpu: true, loaders);
            // The converted file as the engine reads it: passthrough (no cast), prefix kept.
            Dictionary<string, Tensor> fromFile = FastFramesRecipe.ReadGenerator(st, DType.F32, castForCpu: true, loaders);

            Assert.Equal(fromPickle.Count, fromFile.Count);
            int compared = 0;
            foreach ((string key, Tensor pickleTensor) in fromPickle)
            {
                string fileKey = Prefix + key;
                Assert.True(fromFile.TryGetValue(fileKey, out Tensor? fileTensor), $"converted file has no '{fileKey}'.");
                Assert.Equal(pickleTensor.DType, fileTensor!.DType);
                Assert.Equal(pickleTensor.Shape, fileTensor.Shape);
                Assert.Equal(pickleTensor.ElementCount, fileTensor.ElementCount);
                ReadOnlySpan<float> a = pickleTensor.AsReadOnlySpan<float>();
                ReadOnlySpan<float> b = fileTensor.AsReadOnlySpan<float>();
                Assert.True(a.SequenceEqual(b), $"'{fileKey}' differs between the pickle read and the converted file.");
                compared++;
            }
            output.WriteLine($"compared {compared} tensors: the converted file equals the engine's read of the pickle, bit for bit.");
        }
        finally
        {
            foreach (IDisposable loader in loaders) loader.Dispose();
        }
    }
}

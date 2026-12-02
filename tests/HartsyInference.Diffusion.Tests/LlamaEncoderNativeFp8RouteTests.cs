using System.Diagnostics;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Vision.OpenVisionBanana;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The Qwen3 text encoders of FLUX.2 Klein and Open Vision Banana keep their FP8 projections off CUDA's native fp8 GEMM: on a card that
/// has one, the Open Vision Banana segmentation prompt encodes to the same features with <c>numerics.fp8Native</c> on and off. The control
/// clears the marks and shows the native route does move the features, so the agreement is not vacuous. Needs SM 8.9 or later and the
/// encoder file under <c>HARTSYINFERENCE_MODELS_DIR</c>; skipped elsewhere, and failed instead under <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c>.</summary>
[Trait("Category", "GpuIntegration")]
[Trait("Category", "Integration")]
public sealed class LlamaEncoderNativeFp8RouteTests(ITestOutputHelper output)
{
    internal const string Qwen3_4B = "text_encoders/qwen_3_4b.safetensors";
    internal const string Qwen3_8B = "text_encoders/qwen_3_8b.safetensors";
    internal const string Qwen3_8B_Fp8 = "text_encoders/Qwen3-8B-FP8/model-00001-of-00002.safetensors";

    /// <summary>Most the features may move between two encodes that should share the cast route (mean per-token relative L2). The two
    /// run the same kernels, so the distance should be zero; one Linear on the native route moves its own output by about a percent.
    /// The measured distances are in TROUBLESHOOTING.md, "Quant / FP8".</summary>
    private const double SameRouteBound = 1e-5;

    /// <summary>Least the native route must move the features for the control to count, well above the 16-bit route's own rounding.</summary>
    private const double NativeRouteFloor = 5e-2;

    private static readonly int[] Taps = [9, 18, 27];

    [Qwen3NativeFp8Fact(Qwen3_4B)]
    public void Qwen3_4BEncodesTheSameWithTheNativeFp8GemmOnAndOff() => Check(Qwen3_4B, LlamaStyleEncoderConfig.Qwen3_4B);

    [Qwen3NativeFp8Fact(Qwen3_8B)]
    public void Qwen3_8BEncodesTheSameWithTheNativeFp8GemmOnAndOff() => Check(Qwen3_8B, LlamaStyleEncoderConfig.Qwen3_8B);

    /// <summary>The FP8 shard set (<c>SideModels.Qwen3_8B_Fp8</c>): every projection is FP8 and carries the file's static activation
    /// scale, so this is the build the native route would move most.</summary>
    [Qwen3NativeFp8Fact(Qwen3_8B_Fp8)]
    public void Qwen3_8BFp8ShardsEncodeTheSameWithTheNativeFp8GemmOnAndOff() => Check(Qwen3_8B_Fp8, LlamaStyleEncoderConfig.Qwen3_8B);

    private void Check(string relativePath, LlamaStyleEncoderConfig config)
    {
        string path = Qwen3NativeFp8FactAttribute.EncoderPath(relativePath);
        using CudaBackend cuda = GpuDevices.OpenCuda();
        Assert.True(cuda.Fp8Executor.IsSupported, "this CUDA device has no native fp8 GEMM (SM 8.9 or later), so the route cannot be compared");

        IReadOnlyList<OvbLegendEntry> legend = OvbLegend.Build(["person", "car", "bus", "bicycle", "dog"], 0);
        using Qwen3Tokenizer tokenizer = new(maxLength: 512);
        (int[] ids, int realLength) = tokenizer.EncodeChatWithLength(OvbPrompts.SemanticSegmentation(legend, OvbSemsegStyle.Quickstart));
        TextEncoderPadding? padding = new IrisZPrompt(ids, realLength < ids.Length ? realLength : 0).Padding;

        // One shard names its whole set; a single file stands alone.
        using CheckpointSource source = CheckpointSource.OpenShards(
            HfCheckpointDirectory.CheckpointFiles(path), CheckpointOpenOptions.ForNvfp4Consumer(cuda));
        using LlamaStyleEncoder encoder = new(config);
        encoder.LoadWeights(new Dictionary<string, Tensor>(source.Weights, StringComparer.Ordinal));
        Tensor[] fp8 = encoder.EnumerateWeights().Where(weight => weight.DType.IsFp8).ToArray();
        Assert.NotEmpty(fp8);
        Assert.All(fp8, weight => Assert.True(weight.SkipNativeFp8Gemm));

        float[] Encode(string arm, bool native, bool marked)
        {
            cuda.EnableNativeFp8Gemm = native;
            foreach (Tensor weight in fp8) weight.SkipNativeFp8Gemm = marked;
            Stopwatch watch = Stopwatch.StartNew();
            try
            {
                using Tensor hidden = encoder.EncodeMultiLayer(cuda, [ids], Taps, interleavedLayout: false, padding);
                float[] values = hidden.AsReadOnlySpan<float>().ToArray();
                (long freeBytes, long totalBytes) = CudaMemory.GetMemInfo();
                output.WriteLine($"{arm}: {watch.ElapsedMilliseconds} ms (upload, encode, readback), "
                    + $"{(totalBytes - freeBytes) / (1024.0 * 1024.0):F0} MiB in use at the end of the encode");
                return values;
            }
            finally
            {
                cuda.FreeWeights(encoder.EnumerateWeights());
                cuda.FreeActivations();
            }
        }

        // The first encode pays the file read and the kernel loads, so it is not one of the timed arms.
        Encode("warm-up", native: false, marked: true);
        float[] cast = Encode("fp8Native off", native: false, marked: true);
        float[] loaded = Encode("fp8Native on, as loaded", native: true, marked: true);
        float[] unmarked = Encode("fp8Native on, marks cleared (the encoder before the fix)", native: true, marked: false);

        int width = cast.Length / ids.Length;
        double sameRoute = MeanRowError(loaded, cast, ids.Length, width);
        double nativeRoute = MeanRowError(unmarked, cast, ids.Length, width);
        output.WriteLine($"mean per-token relative L2 against fp8Native off: as loaded {sameRoute:E2}, marks cleared {nativeRoute:E2}");

        Assert.True(sameRoute <= SameRouteBound,
            $"the encoder's features move {sameRoute:E2} with numerics.fp8Native on (bound {SameRouteBound:E0}): "
            + "an FP8 projection reached the native fp8 GEMM");
        Assert.True(nativeRoute >= NativeRouteFloor,
            $"clearing the marks moved the features only {nativeRoute:E2} (floor {NativeRouteFloor:E0}): "
            + "the native route did not run, so the agreement above shows nothing");
    }

    /// <summary>The mean over tokens of <c>‖got − want‖ / ‖want‖</c>, each token one row of <paramref name="width"/> features.</summary>
    private static double MeanRowError(float[] got, float[] want, int rows, int width)
    {
        Assert.Equal(want.Length, got.Length);
        double sum = 0;
        for (int row = 0; row < rows; row++)
        {
            double difference = 0, norm = 0;
            for (int column = 0; column < width; column++)
            {
                double w = want[row * width + column];
                double d = got[row * width + column] - w;
                difference += d * d;
                norm += w * w;
            }
            sum += Math.Sqrt(difference / Math.Max(norm, 1e-30));
        }
        return sum / rows;
    }
}

/// <summary>A fact reported as skipped unless a CUDA device with a native fp8 GEMM opens and <c>HARTSYINFERENCE_MODELS_DIR</c> holds the encoder
/// file. With <c>HARTSY_REQUIRE_REAL_WEIGHTS=1</c> it is never skipped, so a missing card or file fails the test.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
internal sealed class Qwen3NativeFp8FactAttribute : FactAttribute
{
    private const string ModelsDirEnvironmentVariable = "HARTSYINFERENCE_MODELS_DIR";
    private const string RequireEnvironmentVariable = "HARTSY_REQUIRE_REAL_WEIGHTS";

    public Qwen3NativeFp8FactAttribute(string relativePath)
    {
        if (Environment.GetEnvironmentVariable(RequireEnvironmentVariable) == "1")
            return;
        if (EncoderPathOrNull(relativePath) is null)
        {
            Skip = $"SKIPPED: {ModelsDirEnvironmentVariable} does not hold {relativePath}; the native fp8 route check did not run.";
            return;
        }
        if (GpuDevices.CudaFailure is { } failure)
        {
            Skip = $"SKIPPED: no usable CUDA device ({failure}).";
            return;
        }
        using CudaBackend cuda = GpuDevices.OpenCuda();
        if (!cuda.Fp8Executor.IsSupported)
            Skip = "SKIPPED: this CUDA device has no native fp8 GEMM (SM 8.9 or later).";
    }

    /// <summary>The encoder file under the models root, or a failure naming what is missing.</summary>
    public static string EncoderPath(string relativePath) =>
        EncoderPathOrNull(relativePath)
        ?? throw new InvalidOperationException($"{ModelsDirEnvironmentVariable} must hold {relativePath}; the native fp8 route check cannot run.");

    private static string? EncoderPathOrNull(string relativePath)
    {
        string? root = Environment.GetEnvironmentVariable(ModelsDirEnvironmentVariable);
        if (string.IsNullOrWhiteSpace(root))
            return null;
        string path = Path.Combine(root, relativePath.Replace('/', Path.DirectorySeparatorChar));
        return File.Exists(path) ? path : null;
    }
}

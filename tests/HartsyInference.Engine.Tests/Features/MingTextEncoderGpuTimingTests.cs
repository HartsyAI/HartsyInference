using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Features;
using HartsyInference.LLM.Tests;
using Xunit;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>A fact that runs only on a CUDA box with the Ming-Image text encoder file: it is reported as skipped, with the reason, unless
/// <c>HARTSY_MING_GPU</c> is <c>1</c> and <c>HARTSY_MING_TEXT_ENCODER</c> names an existing file.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false)]
public sealed class RequiresMingGpuFactAttribute : FactAttribute
{
    public RequiresMingGpuFactAttribute()
    {
        if (Environment.GetEnvironmentVariable("HARTSY_MING_GPU") != "1")
        {
            Skip = "SKIPPED: set HARTSY_MING_GPU=1 (and HARTSY_MING_TEXT_ENCODER) to time the Ming-Image text encode on CUDA.";
            return;
        }
        string? path = Environment.GetEnvironmentVariable("HARTSY_MING_TEXT_ENCODER");
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
            Skip = "SKIPPED: HARTSY_MING_TEXT_ENCODER does not name an existing Ming-Image text-encoder file.";
    }
}

/// <summary>Opt-in 4090 timing of a real Ming-Image text encode (the PR 2 GPU job). Its log lines are the numbers the job reports.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class MingTextEncoderGpuTimingTests
{
    private const string Prompt = "a red apple on a white table";

    [RequiresMingGpuFact]
    public void TimesARealEncodeOnCuda()
    {
        string path = Environment.GetEnvironmentVariable("HARTSY_MING_TEXT_ENCODER")!;
        using IBackend backend = new CudaBackend(0, CudaPtxDirectory.Resolve());
        Stopwatch sw = Stopwatch.StartNew();
        using MingTextEncoder encoder = MingTextEncoder.Load(path);
        Console.WriteLine($"[ming-timing] load_ms={sw.ElapsedMilliseconds} working_set_mb={Process.GetCurrentProcess().WorkingSet64 >> 20}");

        sw.Restart();
        NamedConditioning cold = encoder.Encode(backend, [Prompt]);
        Tensor cold256 = cold.Streams[MingTextEncoder.ConnectorStream];
        Tensor coldDirect = cold.Streams[MingTextEncoder.DirectVlmStream];
        Console.WriteLine($"[ming-timing] encode_cold_ms={sw.ElapsedMilliseconds} connector={FormatShape(cold256)} directvlm={FormatShape(coldDirect)}");
        Assert.Equal(256, cold256.Shape[1]);
        Assert.Equal(2560, cold256.Shape[2]);
        Assert.Equal(3840, coldDirect.Shape[2]);
        Assert.Equal(new[] { 33 }, cold.Lengths[MingTextEncoder.DirectVlmStream]);
        AssertFinite(cold256);
        AssertFinite(coldDirect);

        sw.Restart();
        encoder.Encode(backend, [Prompt]);
        Console.WriteLine($"[ming-timing] encode_cached_ms={sw.ElapsedMilliseconds}");

        sw.Restart();
        NamedConditioning other = encoder.Encode(backend, [Prompt + " at sunset", "a cat"]);
        Console.WriteLine($"[ming-timing] encode_batch2_ms={sw.ElapsedMilliseconds} directvlm={FormatShape(other.Streams[MingTextEncoder.DirectVlmStream])} "
            + $"lengths={string.Join(",", other.Lengths[MingTextEncoder.DirectVlmStream])}");
        Assert.Equal(2, other.Streams[MingTextEncoder.ConnectorStream].Shape[0]);
        AssertFinite(other.Streams[MingTextEncoder.ConnectorStream]);
    }

    private static string FormatShape(Tensor t) => string.Join("x", Enumerable.Range(0, t.Shape.Rank).Select(i => t.Shape[i].ToString()));

    private static void AssertFinite(Tensor t)
    {
        foreach (float v in t.AsReadOnlySpan<float>())
            Assert.True(float.IsFinite(v), "a conditioning value is not finite");
    }
}

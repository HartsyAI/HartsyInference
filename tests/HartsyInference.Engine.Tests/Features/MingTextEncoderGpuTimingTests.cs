using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Tests.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>Opt-in 4090 timing of a real Ming-Image text encode (PR 2 GPU job). It runs only when <c>HARTSY_MING_TEXT_ENCODER</c> names the
/// Comfy-Org text-encoder file and <c>HARTSY_MING_GPU</c> is <c>1</c>; otherwise it returns without asserting. It prints one line per timing
/// so the job's log carries the numbers.</summary>
public sealed class MingTextEncoderGpuTimingTests
{
    private const string Prompt = "a red apple on a white table";

    [Fact]
    public void TimesARealEncodeOnCuda()
    {
        string? path = Environment.GetEnvironmentVariable("HARTSY_MING_TEXT_ENCODER");
        if (string.IsNullOrEmpty(path) || Environment.GetEnvironmentVariable("HARTSY_MING_GPU") != "1")
        {
            Console.WriteLine("SKIPPED: set HARTSY_MING_TEXT_ENCODER and HARTSY_MING_GPU=1 to time the Ming-Image text encode on CUDA.");
            return;
        }

        using IBackend backend = new CudaBackend(0, Ernie5ModelGpuParityTests.PtxDirectory());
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
        AssertFinite(cold256);
        AssertFinite(coldDirect);

        sw.Restart();
        encoder.Encode(backend, [Prompt]);
        Console.WriteLine($"[ming-timing] encode_cached_ms={sw.ElapsedMilliseconds}");

        sw.Restart();
        NamedConditioning other = encoder.Encode(backend, [Prompt + " at sunset", "a cat"]);
        Console.WriteLine($"[ming-timing] encode_batch2_ms={sw.ElapsedMilliseconds} directvlm={FormatShape(other.Streams[MingTextEncoder.DirectVlmStream])} lengths={string.Join(",", other.Lengths[MingTextEncoder.DirectVlmStream])}");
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

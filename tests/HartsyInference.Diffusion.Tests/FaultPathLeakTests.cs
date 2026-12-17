using System.Security.Cryptography;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Fault-path tensor safety of the weight loaders and shared helpers fixed after the MiniMax-H3 series: the H3 video VAE decoder,
/// encoder and audio VAE decoder loads, <see cref="CausalConv3d"/>'s constructor (and <see cref="Tensor.CastTo"/>'s same-dtype copy under it),
/// <see cref="AudioWeightNorm.Fuse"/>, <see cref="MRopeTable.BuildTensors"/> and <see cref="AttentionLayer"/>'s two output allocations.
/// Each test runs one whole lifecycle as its real caller does (build, use, release; on a failure, the caller's cleanup), counts the
/// allocation events of a clean run, then fails each event in turn: every tensor created must be disposed exactly once, except the
/// tensors the caller still owns, which must not be disposed at all. <see cref="TensorFaultProbe"/> tracks by thread, not by call stack.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class FaultPathLeakTests(ITestOutputHelper output) : IDisposable
{
    private readonly SafeTensorsLoader _codecs = DuoCodecFixture.Open("duo_l3b_codec_stream.safetensors");
    private readonly SafeTensorsLoader _encoder = DuoCodecFixture.Open("duo_l3_reference_weights.safetensors");
    private readonly List<Tensor> _widened = [];

    [Fact]
    public void TheVideoVaeDecoderLoadReleasesEveryCopyOnEveryFault() =>
        SweepEveryEvent(() =>
        {
            // The fixture builder disposes the decoder when LoadWeights throws, as MiniMaxH3Recipe.LoadVideoVae does.
            using MiniMaxH3VideoVaeDecoder decoder = DuoCodecFixture.VideoDecoder(_codecs);
        }, minEvents: 10);

    [Fact]
    public void TheVideoVaeEncoderLoadReleasesEveryConvolutionOnEveryFault() =>
        SweepEveryEvent(() =>
        {
            using MiniMaxH3VideoVaeEncoder encoder = DuoCodecFixture.VideoEncoder(_encoder.GetAllTensors());
        }, minEvents: 40);

    [Fact]
    public void TheAudioVaeDecoderLoadReleasesEveryCopyOnEveryFault()
    {
        Dictionary<string, Tensor> weights = DuoCodecFixture.WidenedAudioWeights(_codecs, _widened);
        SweepEveryEvent(() =>
        {
            using MiniMaxH3AudioVaeDecoder decoder = DuoCodecFixture.AudioDecoder(weights);
        }, minEvents: 10);
    }

    /// <summary>The audio decoder with the fold's and the weight-norm fuse's sources in the fixture's stored BF16, so both cast them.</summary>
    [Fact]
    public void TheAudioVaeDecoderLoadOf16BitWeightsReleasesEveryCastOnEveryFault()
    {
        Dictionary<string, Tensor> weights = SixteenBitCastSources();
        SweepEveryEvent(() =>
        {
            using MiniMaxH3AudioVaeDecoder decoder = DuoCodecFixture.AudioDecoder(weights);
        }, minEvents: 20);
    }

    public static TheoryData<DType, DType, bool> ConvForms => new()
    {
        { DType.F32, DType.F32, true },
        { DType.F32, DType.F32, false },
        { DType.F16, DType.F32, true },
        { DType.F32, DType.BF16, true },
        { DType.BF16, DType.BF16, false },
    };

    [Theory]
    [MemberData(nameof(ConvForms))]
    public void TheCausalConv3dConstructorReleasesItsCopiesOnEveryFault(DType weightDtype, DType computeDtype, bool withBias)
    {
        using Tensor weight = Seeded(new TensorShape(new long[] { 4, 3, 3, 3, 3 }), 11, weightDtype);
        using Tensor bias = Seeded(new TensorShape(4), 12, weightDtype);
        SweepEveryEvent(() =>
        {
            using CausalConv3d conv = new(weight, withBias ? bias : null, padT: 1, padH: 1, padW: 1, computeDtype: computeDtype);
        }, minEvents: 4);
    }

    [Fact]
    public void TheWeightNormFuseOf16BitPartsReleasesItsCastsAndOutputOnEveryFault()
    {
        Dictionary<string, Tensor> weights = new()
        {
            ["conv.weight_g"] = Seeded(new TensorShape(6, 1, 1), 21, DType.BF16),
            ["conv.weight_v"] = Seeded(new TensorShape(6, 4, 3), 22, DType.BF16),
        };
        try
        {
            SweepEveryEvent(() =>
            {
                using Tensor fused = AudioWeightNorm.Fuse(weights, "conv", out bool allocated);
                Assert.True(allocated);
            }, minEvents: 6);
        }
        finally
        {
            foreach (Tensor t in weights.Values) t.Dispose();
        }
    }

    [Fact]
    public void MRopeTablesReleaseBothTablesOnEveryFault()
    {
        int[] positions = [0, 1, 2, 3, 0, 1, 2, 3, 0, 0, 1, 1];
        double[] invFreq = [1.0, 0.1, 0.01, 0.001];
        byte[] pairAxes = [0, 1, 2, 0];
        SweepEveryEvent(() =>
        {
            (Tensor cos, Tensor sin) = MRopeTable.BuildTensors(positions, 4, 0, 4, invFreq, 1.0, pairAxes, headDim: 8, rotaryDim: 8);
            cos.Dispose();
            sin.Dispose();
        }, minEvents: 4);
    }

    public static TheoryData<OperandOwnership> Consumes => new() { OperandOwnership.All, OperandOwnership.Query, OperandOwnership.None };

    /// <summary>The head-major entry: the caller makes the operands, hands over those named in <paramref name="consume"/> and releases the rest
    /// itself. Whatever faults, every operand ends disposed exactly once.</summary>
    [Theory]
    [MemberData(nameof(Consumes))]
    public void HeadMajorAttentionReleasesTheOperandsItTookOverOnEveryFault(OperandOwnership consume)
    {
        using CpuBackend backend = new();
        AttentionLayer layer = AttentionLayer.Shared(2, 8);
        TensorShape shape = new(1, 2, 5, 8);
        SweepEveryEvent(() =>
        {
            Tensor? q = null, k = null, v = null;
            try
            {
                q = Seeded(shape, 31, DType.F32);
                k = Seeded(shape, 32, DType.F32);
                v = Seeded(shape, 33, DType.F32);
                OperandOwnership handed = consume;
                Tensor attn;
                try
                {
                    attn = layer.AttendHeadMajorOperands(backend, q, k, v, default, consume);
                }
                finally
                {
                    // From here the layer owns what it was handed, whether or not the call threw.
                    if (handed.HasFlag(OperandOwnership.Query)) q = null;
                    if (handed.HasFlag(OperandOwnership.Key)) k = null;
                    if (handed.HasFlag(OperandOwnership.Value)) v = null;
                }
                attn.Dispose();
            }
            finally
            {
                q?.Dispose();
                k?.Dispose();
                v?.Dispose();
            }
        }, minEvents: 7);
    }

    /// <summary>The cache entry: the query is handed over (its default), the caches stay the caller's.</summary>
    [Fact]
    public void CachedAttentionReleasesTheQueryItTookOverOnEveryFault()
    {
        using CpuBackend backend = new();
        AttentionLayer layer = AttentionLayer.Shared(2, 8);
        using Tensor keys = Seeded(new TensorShape(1, 2, 6, 8), 41, DType.F32);
        using Tensor values = Seeded(new TensorShape(1, 2, 6, 8), 42, DType.F32);
        SweepEveryEvent(() =>
        {
            Tensor q = Seeded(new TensorShape(1, 2, 2, 8), 43, DType.F32);
            using Tensor attn = layer.AttendCachedHeadMajor(backend, q, keys, values, new AttentionCacheView(6, 4, Causal: true));
        }, minEvents: 3);
    }

    /// <summary>The fixes add no op and move no write: the loaded weights and the outputs are bit-identical to the pin (`095147be7`). The
    /// digests were recorded on the pin with these same inputs. Every digest whose arithmetic is casts, copies, multiplies, double sums and
    /// <c>Math.Cos</c>/<c>Sin</c>/<c>MathF.Sqrt</c> is asserted: the video decoder, the encoder (its F32 convolutions copy through
    /// <c>Tensor.To</c>), the BF16 <c>CausalConv3d</c>, the MRope tables, and every audio decoder weight except the SnakeBeta
    /// <c>alpha</c>/<c>beta</c> (the folded <c>dec_in_proj</c>, every <c>AudioWeightNorm.Fuse</c> output and the borrowed biases), from F32
    /// and from BF16 sources. Left out, because they can differ by runtime and SIMD width: the SnakeBeta tensors (<c>MathF.Exp</c> in
    /// <c>ExpLoad</c>) and the two attention outputs (the CPU softmax). Those are only written out; the pull request records them for the
    /// pin and the branch on one machine.</summary>
    [Fact]
    public void SuccessPathsAreBitIdenticalToThePin()
    {
        Dictionary<string, string> digests = [];
        using (MiniMaxH3VideoVaeDecoder decoder = DuoCodecFixture.VideoDecoder(_codecs))
            digests["video decoder"] = Digest(decoder.EnumerateWeights());
        using (MiniMaxH3VideoVaeEncoder encoder = DuoCodecFixture.VideoEncoder(_encoder.GetAllTensors()))
            digests["video encoder"] = Digest(encoder.EnumerateWeights());
        Dictionary<string, Tensor> widened = DuoCodecFixture.WidenedAudioWeights(_codecs, _widened);
        using (MiniMaxH3AudioVaeDecoder decoder = DuoCodecFixture.AudioDecoder(widened))
        {
            digests["audio decoder"] = Digest(decoder.EnumerateWeights());
            digests["audio decoder without SnakeBeta"] = Digest(WithoutSnakeBeta(decoder, widened));
        }
        Dictionary<string, Tensor> sixteenBit = SixteenBitCastSources();
        using (MiniMaxH3AudioVaeDecoder decoder = DuoCodecFixture.AudioDecoder(sixteenBit))
        {
            digests["audio decoder (bf16)"] = Digest(decoder.EnumerateWeights());
            digests["audio decoder (bf16) without SnakeBeta"] = Digest(WithoutSnakeBeta(decoder, sixteenBit));
        }
        using (Tensor weight = Seeded(new TensorShape(new long[] { 4, 3, 3, 3, 3 }), 11, DType.F16))
        using (Tensor bias = Seeded(new TensorShape(4), 12, DType.F16))
        using (CausalConv3d conv = new(weight, bias, padT: 1, padH: 1, padW: 1, computeDtype: DType.BF16))
            digests["causal conv bf16"] = Digest(conv.EnumerateWeights());
        (Tensor cos, Tensor sin) = MRopeTable.BuildTensors([0, 1, 2, 3, 0, 1, 2, 3, 0, 0, 1, 1], 4, 0, 4, [1.0, 0.1, 0.01, 0.001], 1.0,
            [0, 1, 2, 0], 8, 8);
        using (cos)
        using (sin)
            digests["mrope"] = Digest([cos, sin]);
        using (CpuBackend backend = new())
        {
            AttentionLayer layer = AttentionLayer.Shared(2, 8);
            TensorShape shape = new(1, 2, 5, 8);
            using Tensor attn = layer.AttendHeadMajorOperands(backend, Seeded(shape, 31, DType.F32), Seeded(shape, 32, DType.F32),
                Seeded(shape, 33, DType.F32), default);
            digests["attention"] = Digest([attn]);
            using Tensor keys = Seeded(new TensorShape(1, 2, 6, 8), 41, DType.F32);
            using Tensor values = Seeded(new TensorShape(1, 2, 6, 8), 42, DType.F32);
            using Tensor cached = layer.AttendCachedHeadMajor(backend, Seeded(new TensorShape(1, 2, 2, 8), 43, DType.F32), keys, values,
                new AttentionCacheView(6, 4, Causal: true));
            digests["cached attention"] = Digest([cached]);
        }
        foreach ((string name, string digest) in digests)
        {
            output.WriteLine($"{name}: {digest}");
        }
        foreach ((string name, string digest) in PinDigests)
        {
            Assert.Equal(digest, digests[name]);
        }
    }

    private static readonly Dictionary<string, string> PinDigests = new()
    {
        ["video decoder"] = "8FB284D3BA3CA437",
        ["video encoder"] = "FDDDFF8082AA6949",
        ["causal conv bf16"] = "A97B9D19C520D686",
        ["mrope"] = "1D2436CACC31CBD1",
        ["audio decoder without SnakeBeta"] = "064803A0ADCCB9F1",
        ["audio decoder (bf16) without SnakeBeta"] = "064803A0ADCCB9F1",
    };

    /// <summary>The fixture's audio parameters widened to F32, except the ones the decoder casts itself (<c>dec_in_proj</c>, every
    /// weight-norm <c>weight_g</c>/<c>weight_v</c> and every SnakeBeta <c>alpha</c>/<c>beta</c>), which stay in the stored BF16.</summary>
    private Dictionary<string, Tensor> SixteenBitCastSources()
    {
        Dictionary<string, Tensor> raw = DuoCodecFixture.Weights(_codecs, "audio.w.");
        Dictionary<string, Tensor> weights = DuoCodecFixture.WidenedAudioWeights(_codecs, _widened);
        int kept = 0;
        foreach (string key in raw.Keys)
        {
            if ((key.StartsWith("dec_in_proj.", StringComparison.Ordinal) || key.EndsWith(".weight_g", StringComparison.Ordinal)
                || key.EndsWith(".weight_v", StringComparison.Ordinal) || key.EndsWith(".act.alpha", StringComparison.Ordinal)
                || key.EndsWith(".act.beta", StringComparison.Ordinal)) && raw[key].DType != DType.F32)
            {
                weights[key] = raw[key];
                kept++;
            }
        }
        Assert.True(kept > 2, $"only {kept} parameters are stored 16-bit.");
        return weights;
    }

    public void Dispose()
    {
        _widened.ForEach(t => t.Dispose());
        _encoder.Dispose();
        _codecs.Dispose();
    }

    /// <summary>Runs <paramref name="lifecycle"/> once clean (it must leave nothing behind), then fails each of its allocation events.</summary>
    internal static void SweepEveryEvent(Action lifecycle, int minEvents)
    {
        int events;
        using (TensorFaultProbe counter = new())
        {
            lifecycle();
            events = counter.Events;
            List<string> clean = counter.Leaks();
            Assert.True(clean.Count == 0, $"the clean run leaves {clean.Count}:{Environment.NewLine}{string.Join(Environment.NewLine, clean)}");
        }
        Assert.True(events >= minEvents, $"the lifecycle has only {events} allocation events.");

        List<string> failures = [];
        for (int n = 1; n <= events; n++)
        {
            using TensorFaultProbe probe = new() { FailAtEvent = n };
            try
            {
                lifecycle();
                failures.Add($"event {n}: finished; the fault was not raised.");
            }
            catch (InjectedTensorFault)
            {
            }
            catch (Exception ex)
            {
                failures.Add($"event {n}: {ex.GetType().Name} instead of the injected fault: {ex.Message}");
            }
            foreach (string leak in probe.Leaks())
            {
                failures.Add($"event {n} ({probe.FaultSite}): {leak}");
            }
        }
        Assert.True(failures.Count == 0,
            $"{failures.Count} problems over {events} fault points:{Environment.NewLine}{string.Join(Environment.NewLine, failures.Take(25))}");
    }

    private static Tensor Seeded(TensorShape shape, int seed, DType dtype)
    {
        Tensor f32 = DuoCodecFixture.Seeded(shape, seed);
        if (dtype == DType.F32)
        {
            return f32;
        }
        using (f32)
        {
            return f32.CastTo(dtype);
        }
    }

    /// <summary>The audio decoder's weights in order, minus the SnakeBeta <c>exp(alpha)</c>/<c>exp(beta)</c> tensors. Those are the only rank-1
    /// tensors the decoder makes itself apart from the folded <c>dec_in_proj</c> bias (its second weight); every other rank-1 weight is a bias
    /// borrowed from <paramref name="inputs"/>. The count check pins that exactly two per SnakeBeta parameter pair were left out.</summary>
    private static List<Tensor> WithoutSnakeBeta(MiniMaxH3AudioVaeDecoder decoder, Dictionary<string, Tensor> inputs)
    {
        HashSet<Tensor> borrowed = new(inputs.Values, ReferenceEqualityComparer.Instance);
        List<Tensor> all = [.. decoder.EnumerateWeights()];
        List<Tensor> kept = [];
        for (int i = 0; i < all.Count; i++)
        {
            bool snakeBeta = i != 1 && all[i].Shape.Rank == 1 && !borrowed.Contains(all[i]);
            if (!snakeBeta) kept.Add(all[i]);
        }
        int pairs = inputs.Keys.Count(key => key.EndsWith(".act.alpha", StringComparison.Ordinal));
        Assert.Equal(2 * pairs, all.Count - kept.Count);
        return kept;
    }

    private static string Digest(IEnumerable<Tensor> tensors)
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (Tensor t in tensors)
        {
            hash.AppendData(System.Text.Encoding.UTF8.GetBytes(t.DType.ToString()));
            hash.AppendData(System.Text.Encoding.UTF8.GetBytes(t.Shape.ToString()));
            hash.AppendData(t.AsReadOnlySpan<byte>());
        }
        return Convert.ToHexString(hash.GetHashAndReset())[..16];
    }
}

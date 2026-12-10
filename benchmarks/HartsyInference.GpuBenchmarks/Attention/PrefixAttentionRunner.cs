using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.GpuBenchmarks.Attention;

/// <summary>Times the attention call a frame-wise causal video model (FastFrames) makes per block: F16 token-major queries over the
/// leading rows of an F16 key/value buffer sized for the whole clip, read in place and pinned to cuDNN's token-major row, as
/// <c>AttentionLayer</c> issues it. Each prefix length is timed on its first call (which builds that length's execution plan) and
/// then steady, and the output digest is printed so two builds can be compared byte for byte.</summary>
public static class PrefixAttentionRunner
{
    /// <summary>Entry point: <c>prefix-attention [--q 1560] [--kv 1560,7800,15600,31200] [--rows 32760] [--heads 12] [--dim 128]
    /// [--trials 20] [--layout tm|hm] [--seed 1] [--ahead MS] [--engine N [--knobs TYPE:VALUE,...]]</c>. <c>hm</c> times head-major
    /// contiguous copies of the same operands instead (the copies are made outside the timed call). <c>--ahead</c> hints each length that
    /// many milliseconds before its first call. <c>--engine</c> plans every length with that cuDNN engine and knob choices instead of the
    /// heuristic's pick, to compare kernel configs; a different digest is a numerics change.</summary>
    public static int Run(string[] args)
    {
        Dictionary<string, string> o = new(StringComparer.Ordinal);
        for (int i = 0; i + 1 < args.Length; i += 2)
            o[args[i].TrimStart('-')] = args[i + 1];
        int q = Int(o, "q", 1560), heads = Int(o, "heads", 12), dim = Int(o, "dim", 128), trials = Int(o, "trials", 20);
        int[] kvs = o.GetValueOrDefault("kv", "1560,7800,15600,31200").Split(',').Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        int rows = Int(o, "rows", Math.Max(kvs.Max(), 21 * q));
        string layout = o.GetValueOrDefault("layout", "tm");
        // ahead N: hint each length N ms before its first call (IBackend.PrepareAttention), as a frame-wise model does a frame ahead.
        int aheadMs = Int(o, "ahead", -1);
        int seed = Int(o, "seed", 1);
        int width = heads * dim;
        float scale = 1f / MathF.Sqrt(dim);

        using BenchmarkFixture fx = new();
        IBackend be = fx.Backend;
        if (o.TryGetValue("engine", out string? engine))
        {
            (int, long)[] knobs = o.GetValueOrDefault("knobs", "").Split(',', StringSplitOptions.RemoveEmptyEntries)
                .Select(x => x.Split(':'))
                .Select(x => (int.Parse(x[0], CultureInfo.InvariantCulture), long.Parse(x[1], CultureInfo.InvariantCulture))).ToArray();
            fx.CudaBackend.CudnnSdpaForcedChoice = new Cuda.EngineChoice(long.Parse(engine, CultureInfo.InvariantCulture), knobs);
            Console.WriteLine($"cuDNN engine {engine} knobs [{o.GetValueOrDefault("knobs", "")}]");
        }
        Console.WriteLine($"device {be.Capabilities.DeviceName} layout {layout} q {q} heads {heads} dim {dim} buffer rows {rows} trials {trials}");
        Random rng = new(seed);
        using Tensor query = Fill(new Tensor(new TensorShape(q, width), DType.F16), rng);
        using Tensor keys = Fill(new Tensor(new TensorShape(rows, width), DType.F16), rng);
        using Tensor values = Fill(new Tensor(new TensorShape(rows, width), DType.F16), rng);
        be.PreloadWeights([query, keys, values]);
        be.Sync();
        Console.WriteLine("kv\tfirst_ms\tsteady_ms\tp10_ms\tp90_ms\ttflops\tplan_ms\tdigest\tfree_mb");
        foreach (int kv in kvs)
        {
            using Tensor output = new(new TensorShape(q, width), DType.F16);
            Action call = layout switch
            {
                "hm" => HeadMajor(be, output, query, keys, values, kv, heads, dim, scale),
                "fa2" => Fa2(be, output, query, keys, values, kv, heads, dim, scale),
                _ => () => be.Attention(Call(be, output, query, keys, values, kv, heads, dim, scale)),
            };
            if (aheadMs >= 0 && layout == "tm")
            {
                be.PrepareAttention(Call(be, output, query, keys, values, kv, heads, dim, scale));
                Thread.Sleep(aheadMs);
            }
            Stopwatch sw = Stopwatch.StartNew();
            call();
            be.Sync();
            double first = sw.Elapsed.TotalMilliseconds;
            call();
            be.Sync();
            double[] ms = new double[trials];
            for (int t = 0; t < trials; t++)
            {
                sw.Restart();
                call();
                be.Sync();
                ms[t] = sw.Elapsed.TotalMilliseconds;
            }
            Array.Sort(ms);
            // Back to back with one sync: the device time per call without the host's launch and sync gaps.
            sw.Restart();
            for (int t = 0; t < trials; t++)
                call();
            be.Sync();
            double streamed = sw.Elapsed.TotalMilliseconds / trials;
            double median = Math.Min(ms[trials / 2], streamed);
            double tflops = 4.0 * heads * q * (double)kv * dim / (median * 1e-3) / 1e12;
            string digest = Convert.ToHexString(SHA256.HashData(output.AsReadOnlySpan<byte>()))[..16].ToLowerInvariant();
            Console.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{kv}\t{first:F2}\t{median:F3}\t{ms[trials / 10]:F3}\t{ms[trials * 9 / 10]:F3}\t{tflops:F1}\t{first - median:F1}\t{digest}\t{be.FreeMemoryBytes() >> 20}"));
        }
        return 0;
    }

    /// <summary>The call <c>AttentionLayer</c> makes over the leading <paramref name="kv"/> rows of the F16 buffers, pinned to cuDNN's
    /// token-major row as its narrowed-cache path pins it.</summary>
    private static AttentionCall Call(IBackend be, Tensor output, Tensor query, Tensor keys, Tensor values, int kv, int heads, int dim, float scale) =>
        AttentionCall.FromTokenMajor(output, query, keys, values, null, heads, heads, dim, scale, allowF16: true, batch: 1) with
        {
            Key = AttentionOperand.LeadingRows(keys, kv, heads, dim),
            Value = AttentionOperand.LeadingRows(values, kv, heads, dim),
            PinnedRowId = "cudnn.tokenmajor",
        };

    /// <summary>Head-major copies of the query and of the leading <paramref name="kv"/> key and value rows, made once; the call times only
    /// the dense SDPA on them and the permute of the output back to token-major.</summary>
    private static Action HeadMajor(IBackend be, Tensor output, Tensor query, Tensor keys, Tensor values, int kv, int heads, int dim, float scale)
    {
        int q = (int)query.Shape[0];
        Tensor qh = new(new TensorShape(1, heads, q, dim), DType.F16);
        be.Permute0213(qh, query, q, heads, dim);
        Tensor kRows = new(new TensorShape(kv, heads * dim), DType.F16), vRows = new(new TensorShape(kv, heads * dim), DType.F16);
        StridedCopies.SliceAxis(be, kRows, keys, axis: 0, start: 0, length: kv);
        StridedCopies.SliceAxis(be, vRows, values, axis: 0, start: 0, length: kv);
        Tensor kh = new(new TensorShape(1, heads, kv, dim), DType.F16), vh = new(new TensorShape(1, heads, kv, dim), DType.F16);
        be.Permute0213(kh, kRows, kv, heads, dim);
        be.Permute0213(vh, vRows, kv, heads, dim);
        Tensor oh = new(new TensorShape(1, heads, q, dim), DType.F16);
        return () =>
        {
            be.Attention(AttentionCall.FromScaledDotProductAttention(oh, qh, kh, vh, null, scale, allowF16: true) with { PinnedRowId = "cudnn.f16" });
            be.Permute0213(output, oh, heads, q, dim);
        };
    }

    /// <summary>The engine's FA2 flash kernel (the causal prefill row, F32 queries over F16 head-major keys and values) on the same shape: a
    /// query offset of <c>kv − 1</c> lets every query see every key, so the causal kernel computes the unmasked attention. The F32 query
    /// and the head-major copies are made once; the output is cast back to F16 inside the call.</summary>
    private static Action Fa2(IBackend be, Tensor output, Tensor query, Tensor keys, Tensor values, int kv, int heads, int dim, float scale)
    {
        int q = (int)query.Shape[0];
        Tensor q16 = new(new TensorShape(1, heads, q, dim), DType.F16);
        be.Permute0213(q16, query, q, heads, dim);
        Tensor qh = new(new TensorShape(1, heads, q, dim), DType.F32);
        be.CastToF32(qh, q16);
        Tensor kRows = new(new TensorShape(kv, heads * dim), DType.F16), vRows = new(new TensorShape(kv, heads * dim), DType.F16);
        StridedCopies.SliceAxis(be, kRows, keys, axis: 0, start: 0, length: kv);
        StridedCopies.SliceAxis(be, vRows, values, axis: 0, start: 0, length: kv);
        Tensor kh = new(new TensorShape(1, heads, kv, dim), DType.F16), vh = new(new TensorShape(1, heads, kv, dim), DType.F16);
        be.Permute0213(kh, kRows, kv, heads, dim);
        be.Permute0213(vh, vRows, kv, heads, dim);
        Tensor oh = new(new TensorShape(1, heads, q, dim), DType.F32);
        Tensor o16 = new(new TensorShape(1, heads, q, dim), DType.F16);
        return () =>
        {
            be.FlashAttention(oh, qh, kh, vh, kvLen: kv, kvGroup: 1, causal: true, qOffset: kv - q, scale: scale);
            be.CastToF16(o16, oh);
            be.Permute0213(output, o16, heads, q, dim);
        };
    }

    private static Tensor Fill(Tensor t, Random rng)
    {
        Span<Half> span = t.AsSpan<Half>();
        for (int i = 0; i < span.Length; i++)
            span[i] = (Half)(rng.NextSingle() * 2f - 1f);
        return t;
    }

    private static int Int(Dictionary<string, string> o, string key, int fallback) =>
        o.TryGetValue(key, out string? v) ? int.Parse(v, CultureInfo.InvariantCulture) : fallback;
}

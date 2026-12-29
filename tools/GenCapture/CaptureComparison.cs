using System.Globalization;
using HartsyInference.Audio.Io;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Codec;

namespace HartsyInference.GenCapture;

/// <summary>Compares decoded outputs, with a mandatory numerical artifact for matched A/B runs.</summary>
internal static class CaptureComparison
{
    /// <summary>With --require, verify both manifests before accepting any output.</summary>
    public static int Run(Dictionary<string, string> opts)
    {
        string baseline = opts["baseline"], candidate = opts["candidate"];
        double maxAbs = Limit(opts, "max-abs", 1e-4), maxRel = Limit(opts, "max-rel", 1e-3);
        double logprobTol = Limit(opts, "logprob-tol", 1e-3);
        int pcmLsb = IntegerLimit(opts, "pcm-lsb", 1), pngLevels = IntegerLimit(opts, "png-levels", 0);
        string? required = opts.GetValueOrDefault("require")?.Replace('\\', '/');
        if (required is not null)
        {
            if (Path.GetExtension(required).ToLowerInvariant() is not (".safetensors" or ".bin" or ".png" or ".wav" or ".tsv"))
                throw new ArgumentException("--require needs a numerical output relative to the capture directory.");
            CaptureManifest.Verify(opts, required);
        }
        else if (opts.ContainsKey("baseline-commit") || opts.ContainsKey("candidate-commit"))
        {
            throw new ArgumentException("Supply --require when comparing commits.");
        }

        int failures = 0, compared = 0;
        bool checkedRequired = false;
        foreach (string rel in CaptureManifest.Files(baseline))
        {
            string b = Path.Combine(baseline, rel), c = Path.Combine(candidate, rel);
            if (!File.Exists(c))
            {
                Console.WriteLine($"  {rel}: FAIL missing in candidate");
                failures++;
                continue;
            }
            bool primary = rel == required;
            (bool pass, string detail) = Path.GetExtension(rel).ToLowerInvariant() switch
            {
                ".safetensors" => CompareSafeTensors(b, c, maxAbs, maxRel, primary),
                ".bin" => CompareRawF32(b, c, maxAbs, maxRel, primary),
                ".png" => ComparePng(b, c, pngLevels, primary),
                ".wav" => CompareWav(b, c, pcmLsb, primary),
                ".tsv" => CompareScores(b, c, logprobTol, primary),
                _ => CompareHash(b, c),
            };
            checkedRequired |= primary;
            compared++;
            if (!pass) failures++;
            Console.WriteLine($"  {rel}: {(pass ? "ok" : "FAIL")} {detail}");
        }
        if (compared == 0 || (required is not null && !checkedRequired))
            throw new InvalidDataException("No matching capture output was compared.");
        Console.WriteLine(failures == 0 ? $"PASS ({compared} file(s))" : $"FAIL: {failures} failure(s), {compared} comparison(s)");
        return failures == 0 ? 0 : 1;
    }

    private static (bool, string) CompareSafeTensors(string b, string c, double maxAbs, double maxRel, bool primary)
    {
        // The generic loader also supports data-less headers. Validate extents before touching mapped bytes.
        SafeTensorHeaderReader.Read(b);
        SafeTensorHeaderReader.Read(c);
        using SafeTensorsLoader lb = new(), lc = new();
        lb.Load(b);
        lc.Load(c);
        if (lb.Descriptors.Count == 0 || lb.Descriptors.Count != lc.Descriptors.Count)
            return (false, $"empty or unequal tensor counts ({lb.Descriptors.Count} vs {lc.Descriptors.Count})");
        double worstAbs = 0, worstRel = 0;
        bool baseSignal = false, candidateSignal = false;
        foreach ((string name, SafeTensorDescriptor expected) in lb.Descriptors)
        {
            if (!lc.Descriptors.TryGetValue(name, out SafeTensorDescriptor? actual)) return (false, $"{name} missing");
            if (expected.Shape != actual.Shape || expected.DType != actual.DType)
                return (false, $"{name} shape/dtype {actual.Shape} {actual.DType} vs {expected.Shape} {expected.DType}");
            if (expected.ByteLength == 0) return (false, $"{name} has no values");
            using Tensor eb = lb.GetTensor(name), ec = lc.GetTensor(name);
            // Discrete outputs (e.g. token indices) must match exactly. F32 rounds large integer IDs.
            if (eb.DType.Name is "I8" or "I16" or "I32" or "I64" or "U8" or "U16" or "U32" or "U64" or "BOOL")
            {
                if (expected.ByteLength > int.MaxValue) return (false, $"{name} exceeds the byte comparison limit");
                ReadOnlySpan<byte> bytes = eb.AsReadOnlySpan<byte>();
                if (!bytes.SequenceEqual(ec.AsReadOnlySpan<byte>())) return (false, $"{name} discrete values differ");
                bool nonzero = bytes.ContainsAnyExcept((byte)0);
                baseSignal |= nonzero;
                candidateSignal |= nonzero;
                continue;
            }
            if (eb.Shape.ElementCount > int.MaxValue) return (false, $"{name} exceeds the float comparison limit");
            using Tensor? fb = eb.DType == DType.F32 ? null : eb.CastTo(DType.F32);
            using Tensor? fc = ec.DType == DType.F32 ? null : ec.CastTo(DType.F32);
            ReadOnlySpan<float> left = (fb ?? eb).AsReadOnlySpan<float>(), right = (fc ?? ec).AsReadOnlySpan<float>();
            (double a, double r, string? bad) = Diff(left, right);
            if (bad is not null) return (false, $"{name} {bad}");
            if (a > maxAbs && r > maxRel) return (false, $"{name} maxAbs {a:E2} maxRel {r:E2}");
            baseSignal |= left.ContainsAnyExcept(0f);
            candidateSignal |= right.ContainsAnyExcept(0f);
            worstAbs = Math.Max(worstAbs, a);
            worstRel = Math.Max(worstRel, r);
        }
        if (primary && !(baseSignal && candidateSignal)) return (false, "all-zero tensor output");
        return (true, $"{lb.Descriptors.Count} tensor(s), worst maxAbs {worstAbs:E2} maxRel {worstRel:E2}");
    }

    private static (bool, string) CompareRawF32(string b, string c, double maxAbs, double maxRel, bool primary)
    {
        byte[] bb = File.ReadAllBytes(b), cb = File.ReadAllBytes(c);
        if (bb.Length != cb.Length) return (false, $"length {cb.Length} vs {bb.Length} bytes");
        if (bb.Length == 0 || bb.Length % sizeof(float) != 0) return (false, $"invalid F32 payload of {bb.Length} bytes");
        ReadOnlySpan<float> left = MemoryMarshal.Cast<byte, float>(bb), right = MemoryMarshal.Cast<byte, float>(cb);
        if (primary && (!left.ContainsAnyExcept(0f) || !right.ContainsAnyExcept(0f))) return (false, "all-zero F32 output");
        (double a, double r, string? bad) = Diff(left, right);
        if (bad is not null) return (false, bad);
        return (a <= maxAbs || r <= maxRel, $"{left.Length} floats, maxAbs {a:E2} maxRel {r:E2}");
    }

    private static (double, double, string?) Diff(ReadOnlySpan<float> e, ReadOnlySpan<float> a)
    {
        double maxAbs = 0, maxRel = 0;
        for (int i = 0; i < e.Length; i++)
        {
            float ev = e[i], av = a[i];
            if (!float.IsFinite(av) || !float.IsFinite(ev))
                return (double.NaN, double.NaN, $"non-finite value at [{i}]: {av} vs {ev}");
            double d = Math.Abs((double)av - ev);
            maxAbs = Math.Max(maxAbs, d);
            maxRel = Math.Max(maxRel, d / Math.Max(Math.Abs((double)ev), 1e-6));
        }
        return (maxAbs, maxRel, null);
    }

    private static (bool, string) ComparePng(string b, string c, int levels, bool primary)
    {
        (byte[] rb, int wb, int hb) = PngDecoder.DecodeFromFile(b);
        (byte[] rc, int wc, int hc) = PngDecoder.DecodeFromFile(c);
        if (wb != wc || hb != hc) return (false, $"size {wc}x{hc} vs {wb}x{hb}");
        if (primary && (!rb.AsSpan().ContainsAnyExcept((byte)0) || !rc.AsSpan().ContainsAnyExcept((byte)0)))
            return (false, "all-zero image");
        int worst = 0;
        long differing = 0, total = 0;
        for (int i = 0; i < rb.Length; i++)
        {
            int d = Math.Abs(rb[i] - rc[i]);
            if (d > 0) differing++;
            worst = Math.Max(worst, d);
            total += d;
        }
        return (worst <= levels, $"{wb}x{hb}, max level diff {worst}, mean {total / (double)rb.Length:F4}, "
            + $"{differing} of {rb.Length} channel values differ");
    }

    private static (bool, string) CompareWav(string b, string c, int lsb, bool primary)
    {
        WavFile.DecodedAudio ab = WavFile.Read(b), ac = WavFile.Read(c);
        if (ab.Length == 0 || ab.Channels.Length == 0) return (false, "no audio samples");
        if (ab.SampleRate != ac.SampleRate || ab.Channels.Length != ac.Channels.Length || ab.Length != ac.Length)
            return (false, $"format {ac.SampleRate}Hz x{ac.Channels.Length} {ac.Length} samples vs "
                + $"{ab.SampleRate}Hz x{ab.Channels.Length} {ab.Length}");
        bool baseSignal = false, candidateSignal = false;
        double worst = 0;
        for (int ch = 0; ch < ab.Channels.Length; ch++)
        {
            for (int i = 0; i < ab.Length; i++)
            {
                float a = ab.Channels[ch][i], v = ac.Channels[ch][i];
                if (!float.IsFinite(a) || !float.IsFinite(v)) return (false, $"non-finite sample [{ch},{i}]");
                baseSignal |= a != 0;
                candidateSignal |= v != 0;
                worst = Math.Max(worst, Math.Abs(a - v) * 32768.0);
            }
        }
        if (primary && !(baseSignal && candidateSignal)) return (false, "silent audio");
        return (worst <= lsb, $"{ab.Length} samples, max {worst:F2} LSB (16-bit)");
    }

    private static (bool, string) CompareScores(string b, string c, double tol, bool primary)
    {
        const string header = "index\ttoken_id\tlogprob\ttop_id\ttop_logprob";
        string[] lb = File.ReadAllLines(b), lc = File.ReadAllLines(c);
        if (!primary && lb.Length > 0 && !lb[0].StartsWith("index\ttoken_id", StringComparison.Ordinal))
            return CompareHash(b, c);
        if (lb.Length < 2 || lc.Length < 2) return (false, "no token scores");
        if (lb[0] != header || lc[0] != header) return (false, "expected a --scores-out TSV in both captures");
        if (lb.Length != lc.Length) return (false, $"{lc.Length - 1} rows vs {lb.Length - 1}");
        int idMismatch = 0, topMismatch = 0;
        double worst = 0;
        for (int i = 1; i < lb.Length; i++)
        {
            if (!ReadScore(lb[i], i - 1, out int id, out int top, out double score, out double best)
                || !ReadScore(lc[i], i - 1, out int actualId, out int actualTop, out double actualScore, out double actualBest))
                return (false, $"row {i} malformed or non-finite");
            if (id != actualId) idMismatch++;
            if (top != actualTop) topMismatch++;
            worst = Math.Max(worst, Math.Max(Math.Abs(score - actualScore), Math.Abs(best - actualBest)));
        }
        bool pass = idMismatch == 0 && topMismatch == 0 && worst <= tol;
        return (pass, $"{lb.Length - 1} tokens, forced-id mismatches {idMismatch}, top-id mismatches {topMismatch}, "
            + $"max |Δlogprob| {worst:E2} (tol {tol:E1})");
    }

    private static bool ReadScore(string row, int index, out int id, out int top, out double score, out double best)
    {
        id = top = 0;
        score = best = 0;
        string[] fields = row.Split('\t');
        return fields.Length == 5 && fields[0] == index.ToString(CultureInfo.InvariantCulture)
            && int.TryParse(fields[1], NumberStyles.None, CultureInfo.InvariantCulture, out id)
            && int.TryParse(fields[3], NumberStyles.None, CultureInfo.InvariantCulture, out top)
            && double.TryParse(fields[2], NumberStyles.Float, CultureInfo.InvariantCulture, out score) && double.IsFinite(score)
            && double.TryParse(fields[4], NumberStyles.Float, CultureInfo.InvariantCulture, out best) && double.IsFinite(best);
    }

    private static (bool, string) CompareHash(string b, string c)
    {
        bool same = CaptureManifest.Hash(b) == CaptureManifest.Hash(c);
        return (same, same ? "identical bytes" : "bytes differ (no typed comparison for this file)");
    }

    private static double Limit(Dictionary<string, string> opts, string key, double fallback)
    {
        if (!opts.TryGetValue(key, out string? value)) return fallback;
        if (double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double limit) && double.IsFinite(limit) && limit >= 0)
            return limit;
        throw new ArgumentException($"--{key} must be a finite, nonnegative number.");
    }

    private static int IntegerLimit(Dictionary<string, string> opts, string key, int fallback)
    {
        if (!opts.TryGetValue(key, out string? value)) return fallback;
        if (int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out int limit)) return limit;
        throw new ArgumentException($"--{key} must be a nonnegative integer.");
    }
}

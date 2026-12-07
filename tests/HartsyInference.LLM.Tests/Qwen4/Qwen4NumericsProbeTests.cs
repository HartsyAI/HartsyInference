using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Tests.Parity;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>Per-position numerics probe for the step-8 divergence. On the tiny checkpoint it runs four arms over the same ids:
/// CPU F32 (reference), CPU on the Q8_0 weights dequantized back to F32 (quantization error only), CUDA F32 and CUDA packed Q8_0 on
/// the device named by QWEN4_CUDA_ORDINAL. It writes every position's top-5 (id, logit) per arm to QWEN4_NUMERICS_OUT as JSON.
/// Stated before the run: CUDA F32 within 1e-3 absolute of the CPU reference (the parity tests' bound); CUDA packed Q8_0 within relative
/// RMS 0.03 of the CPU reference (the packed test's bound). Post-hoc, inherited from Qwen4PackedQ8Tests after a flip at a 3.4e-4 margin:
/// every top-1 flip sits inside a 1e-3 tie band of the reference.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Qwen4NumericsProbeTests
{
    private static readonly string FixtureRoot = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny");
    private static readonly string Dir = Path.Combine(FixtureRoot, "model");

    [CudaFact]
    public void Probe_TinyLogits_PerPosition_CpuRef_CpuDequant_CudaF32_CudaPackedQ8()
    {
        // An unset ordinal means device 0; a set-but-unparseable one fails loudly — a silent fallback would file one
        // card's numbers under the other's name on the two-GPU box this probe exists to tell apart.
        string? ordinalText = Environment.GetEnvironmentVariable("QWEN4_CUDA_ORDINAL");
        int ordinal = 0;
        if (!string.IsNullOrWhiteSpace(ordinalText))
        {
            Assert.True(int.TryParse(ordinalText, out ordinal) && ordinal >= 0,
                $"QWEN4_CUDA_ORDINAL='{ordinalText}' is not a non-negative device ordinal");
        }
        string outPath = Environment.GetEnvironmentVariable("QWEN4_NUMERICS_OUT")
            ?? Path.Combine(Path.GetTempPath(), $"qwen4-numerics-cuda{ordinal}.json");
        int[] ids = Qwen4EngineParityTests.ReadIds(FixtureRoot);

        float[] cpuRef;
        int vocab;
        using (IBackend cpu = new CpuBackend())
        using (Qwen4Model m = Qwen4Model.Load(Dir, cpu))
        {
            vocab = m.Config.VocabSize;
            cpuRef = m.Logits(ids);
        }

        float[] cpuDeq;
        Qwen4Weights deq = Qwen4ReferenceModel.LoadWeights(Dir, null);
        try
        {
            Qwen4PackedQ8Tests.PackMatrices(deq);
            DequantizeMatrices(deq);
            using (IBackend cpu = new CpuBackend())
            using (Qwen4Model m = Qwen4Model.FromWeights(cpu, deq))
            {
                cpuDeq = m.Logits(ids);
            }
        }
        finally
        {
            foreach (IDisposable d in deq.Owned) d.Dispose();
        }

        float[] cudaF32;
        using (IBackend cuda = new CudaBackend(ordinal, CudaPtxDirectory.Resolve()))
        using (Qwen4Model m = Qwen4Model.Load(Dir, cuda))
        {
            cudaF32 = m.Logits(ids);
        }

        float[] cudaQ8;
        Qwen4Weights q = Qwen4ReferenceModel.LoadWeights(Dir, null);
        try
        {
            Assert.True(Qwen4PackedQ8Tests.PackMatrices(q) > 0, "no matrix was packed");
            using (IBackend cuda = new CudaBackend(ordinal, CudaPtxDirectory.Resolve()))
            using (Qwen4Model m = Qwen4Model.FromWeights(cuda, q))
            {
                cudaQ8 = m.Logits(ids);
            }
        }
        finally
        {
            foreach (IDisposable d in q.Owned) d.Dispose();
        }

        int rows = cpuRef.Length / vocab;
        List<object> positions = new(rows);
        for (int r = 0; r < rows; r++)
        {
            int off = r * vocab;
            positions.Add(new
            {
                position = r,
                cpu_ref_top5 = Top(cpuRef, off, vocab, 5),
                cpu_ref_margin = Margin(cpuRef, off, vocab),
                cpu_dequant_top5 = Top(cpuDeq, off, vocab, 5),
                cuda_f32_top5 = Top(cudaF32, off, vocab, 5),
                cuda_q8_top5 = Top(cudaQ8, off, vocab, 5),
                maxabs_cudaF32_vs_cpuRef = MaxAbs(cudaF32, cpuRef, off, vocab),
                maxabs_cudaQ8_vs_cpuRef = MaxAbs(cudaQ8, cpuRef, off, vocab),
                maxabs_cudaQ8_vs_cpuDequant = MaxAbs(cudaQ8, cpuDeq, off, vocab),
                maxabs_cpuDequant_vs_cpuRef = MaxAbs(cpuDeq, cpuRef, off, vocab),
            });
        }

        double f32MaxAbs = MaxAbsAll(cudaF32, cpuRef);
        double q8RelRms = RelRms(cudaQ8, cpuRef);
        double q8VsDeqRelRms = RelRms(cudaQ8, cpuDeq);
        double deqRelRms = RelRms(cpuDeq, cpuRef);
        List<object> flips = new();
        for (int r = 0; r < rows; r++)
        {
            int off = r * vocab;
            int refTop = ArgMax(cpuRef, off, vocab);
            if (refTop != ArgMax(cudaQ8, off, vocab) || refTop != ArgMax(cudaF32, off, vocab) || refTop != ArgMax(cpuDeq, off, vocab))
            {
                flips.Add(new
                {
                    position = r,
                    cpu_ref_top = refTop,
                    cpu_ref_margin = Margin(cpuRef, off, vocab),
                    cpu_dequant_top = ArgMax(cpuDeq, off, vocab),
                    cuda_f32_top = ArgMax(cudaF32, off, vocab),
                    cuda_q8_top = ArgMax(cudaQ8, off, vocab),
                });
            }
        }

        var summary = new
        {
            cuda_ordinal_env = ordinalText,
            cuda_device = $"cuda:{ordinal}",
            vocab,
            positions = rows,
            maxabs_cudaF32_vs_cpuRef = f32MaxAbs,
            relrms_cudaQ8_vs_cpuRef = q8RelRms,
            relrms_cudaQ8_vs_cpuDequant = q8VsDeqRelRms,
            relrms_cpuDequant_vs_cpuRef = deqRelRms,
            top1_disagreements = flips,
            per_position = positions,
        };
        Directory.CreateDirectory(Path.GetDirectoryName(outPath)!);
        File.WriteAllText(outPath, JsonSerializer.Serialize(summary, new JsonSerializerOptions { WriteIndented = true }));

        Assert.True(f32MaxAbs <= 1e-3, $"CUDA F32 logits max abs diff {f32MaxAbs:G6} vs CPU (bound 1e-3); written to {outPath}");
        Assert.True(q8RelRms <= 0.03, $"CUDA packed Q8_0 logits relRMS {q8RelRms:G6} vs CPU (bound 0.03); written to {outPath}");
        foreach ((string arm, float[] logits) in new[] { ("cpu_dequant", cpuDeq), ("cuda_f32", cudaF32), ("cuda_q8", cudaQ8) })
        {
            for (int r = 0; r < rows; r++)
            {
                int off = r * vocab;
                if (ArgMax(cpuRef, off, vocab) != ArgMax(logits, off, vocab))
                    Assert.True(Margin(cpuRef, off, vocab) < 1e-3f, $"top-1 flip outside the tie band at position {r} ({arm}); written to {outPath}");
            }
        }
    }

    /// <summary>Replaces every Q8_0 matrix with its F32 dequantization, owned by the weights (the quantization-only reference).</summary>
    private static unsafe void DequantizeMatrices(Qwen4Weights loaded)
    {
        IGgufCodec codec = GgufCodecRegistry.Get(DType.Q8_0);
        foreach (string key in loaded.Matrices.Keys.ToList())
        {
            Tensor q8 = loaded.Matrices[key];
            if (q8.DType != DType.Q8_0) continue;
            long rows = q8.Shape[0], cols = q8.Shape[1];
            Tensor f = new(new TensorShape(rows, cols), DType.F32);
            codec.DequantizeToF32((byte*)q8.DataPointer, (float*)f.DataPointer, rows * cols);
            loaded.Owned.Add(f);
            loaded.Matrices[key] = f;
        }
    }

    private static object[] Top(float[] x, int offset, int n, int k)
    {
        IEnumerable<int> idx = Enumerable.Range(0, n).OrderByDescending(i => x[offset + i]).Take(k);
        return idx.Select(i => (object)new { id = i, logit = x[offset + i] }).ToArray();
    }

    private static float Margin(float[] x, int offset, int n)
    {
        float top = float.NegativeInfinity, second = float.NegativeInfinity;
        for (int i = 0; i < n; i++)
        {
            float v = x[offset + i];
            if (v > top) { second = top; top = v; } else if (v > second) second = v;
        }
        return top - second;
    }

    private static int ArgMax(float[] x, int offset, int n)
    {
        int best = 0;
        for (int i = 1; i < n; i++) if (x[offset + i] > x[offset + best]) best = i;
        return best;
    }

    private static double MaxAbs(float[] a, float[] b, int offset, int n)
    {
        double m = 0;
        for (int i = 0; i < n; i++) m = Math.Max(m, Math.Abs(a[offset + i] - b[offset + i]));
        return m;
    }

    private static double MaxAbsAll(float[] a, float[] b)
    {
        double m = 0;
        for (int i = 0; i < a.Length; i++) m = Math.Max(m, Math.Abs(a[i] - b[i]));
        return m;
    }

    private static double RelRms(float[] got, float[] want)
    {
        double num = 0, den = 0;
        for (int i = 0; i < want.Length; i++)
        {
            double e = got[i] - want[i];
            num += e * e;
            den += (double)want[i] * want[i];
        }
        return Math.Sqrt(num / den);
    }
}

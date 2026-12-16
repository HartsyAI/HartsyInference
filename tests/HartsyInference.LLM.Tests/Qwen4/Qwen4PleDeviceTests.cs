using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The PLE layer with its key and value projections run through a backend (<see cref="Qwen4PleDevice"/>) must give the host path's output
/// within float rounding, and a token-by-token run on the carried state must equal the whole-sequence run, EOS segment resets included. The CPU
/// backend stands in for the device here; the CUDA lane runs the same layer through the trunk.</summary>
public sealed class Qwen4PleDeviceTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DeviceProjections_MatchTheHostPath_PrefillAndDecode(bool withEos)
    {
        Qwen4Config cfg = Qwen4PleRowReadTests.Config(DType.F32);
        int rows = cfg.PleHeads * 7;
        using Tensor table = Qwen4PleRowReadTests.Table(DType.F32, rows, cfg.PleEmbedDim / cfg.PleHeads);
        Dictionary<string, float[]> weights = Qwen4PleRowReadTests.Weights(cfg);
        Qwen4PleLayer layer = Qwen4PleLayer.Create(cfg, cfg.PleLayers[0], weights,
            Qwen4GgufWeights.PleRows(Qwen4PleRowReadTests.Metadata(cfg), table, cfg));
        string p = $"model.language_model.layers.{cfg.PleLayers[0]}.ple.";
        int D = cfg.HcCount * cfg.HiddenSize, d = cfg.HiddenSize, E = cfg.PleEmbedDim;
        using Tensor key = HostMath.Tensor(weights[p + "key_proj.weight"], D, E);
        using Tensor value = HostMath.Tensor(weights[p + "value_proj.weight"], d, E);
        using CpuBackend backend = new();
        Qwen4PleDevice device = new(backend, key, value);

        int[] ids = withEos ? [5, 9, cfg.EosTokenId, 12, 40, cfg.EosTokenId, 3] : [5, 9, 31, 12, 40, 77, 3];
        Random random = new(7);
        float[] x = new float[ids.Length * D];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() - 0.5);

        float[] host = layer.Forward(x, ids);
        float[] viaDevice = layer.Forward(x, ids, 0, new Qwen4Rows(D), null, device);
        AssertClose(host, viaDevice);

        // One token at a time on the carried history equals the whole sequence.
        Qwen4Rows gated = new(D);
        List<float> stepped = [];
        for (int t = 0; t < ids.Length; t++)
        {
            float[] row = layer.Forward(x.AsSpan(t * D, D).ToArray(), ids[..(t + 1)], t, gated, null, device);
            stepped.AddRange(row);
        }
        AssertClose(host, stepped.ToArray());
    }

    /// <summary>A call reads only the ids its n-grams reach (the rows before it are a window, not the whole history): rows run one at a time,
    /// or in uneven chunks, on the carried history give the whole-sequence run's bits, with EOS segment resets at the start, back to back and
    /// at a chunk edge.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void ChunkedRuns_GiveTheWholeSequenceBits(int chunk)
    {
        Qwen4Config cfg = Qwen4PleRowReadTests.Config(DType.F32);
        int rows = cfg.PleHeads * 7;
        using Tensor table = Qwen4PleRowReadTests.Table(DType.F32, rows, cfg.PleEmbedDim / cfg.PleHeads);
        Qwen4PleLayer layer = Qwen4PleLayer.Create(cfg, cfg.PleLayers[0], Qwen4PleRowReadTests.Weights(cfg),
            Qwen4GgufWeights.PleRows(Qwen4PleRowReadTests.Metadata(cfg), table, cfg));
        int D = cfg.HcCount * cfg.HiddenSize, eos = cfg.EosTokenId;
        int[] ids = [eos, 5, 9, eos, eos, 12, 40, 7, eos, 3, 3, 8, 21, eos, 6];
        Random random = new(11);
        float[] x = new float[ids.Length * D];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() - 0.5);

        float[] whole = layer.Forward(x, ids);
        Qwen4Rows gated = new(D);
        List<float> chunked = [];
        for (int t = 0; t < ids.Length; t += chunk)
        {
            int n = Math.Min(chunk, ids.Length - t);
            chunked.AddRange(layer.Forward(x.AsSpan(t * D, n * D).ToArray(), ids.AsSpan(0, t + n), t, gated));
        }
        Assert.Equal(whole.Length, chunked.Count);
        for (int i = 0; i < whole.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(whole[i]) == BitConverter.SingleToInt32Bits(chunked[i]),
                $"element {i}: {whole[i]} vs {chunked[i]}");
    }

    /// <summary>The many-row path (<see cref="Qwen4PleLayer.ForwardRows"/>: backend ops after the table reads, a history that keeps only the
    /// conv window) against the host layer over the whole sequence, in passes shorter and longer than the conv's reach, EOS resets
    /// included.</summary>
    [Fact]
    public void ManyRowPath_MatchesTheHostPath_AcrossPasses()
    {
        Qwen4Config cfg = Qwen4PleRowReadTests.Config(DType.F32);
        int rows = cfg.PleHeads * 7;
        using Tensor table = Qwen4PleRowReadTests.Table(DType.F32, rows, cfg.PleEmbedDim / cfg.PleHeads);
        Dictionary<string, float[]> weights = Qwen4PleRowReadTests.Weights(cfg);
        Qwen4PleLayer layer = Qwen4PleLayer.Create(cfg, cfg.PleLayers[0], weights,
            Qwen4GgufWeights.PleRows(Qwen4PleRowReadTests.Metadata(cfg), table, cfg));
        int D = cfg.HcCount * cfg.HiddenSize, reach = (cfg.PleConvKernel - 1) * cfg.NgramSize;
        int[] passes = [2, reach + 4, 1, reach];
        int length = passes.Sum();
        Random random = new(11);
        int[] ids = new int[length];
        for (int i = 0; i < length; i++) ids[i] = i % 9 == 4 ? cfg.EosTokenId : random.Next(3, 90);
        float[] x = new float[length * D];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() - 0.5);

        float[] delta = layer.Forward(x, ids);
        float[] want = new float[x.Length];
        for (int i = 0; i < x.Length; i++) want[i] = x[i] + delta[i];

        Qwen4PleTensors w = layer.CreateTensors(null, null);
        using CpuBackend backend = new();
        Qwen4Rows gated = new(D, keepRows: reach);
        List<float> got = [];
        int start = 0;
        try
        {
            foreach (int T in passes)
            {
                float[] emb = layer.Embeddings(ids[..(start + T)], start, T);
                // ForwardRows takes the stream it is given.
                using Tensor y = layer.ForwardRows(backend, HostMath.Tensor(x.AsSpan(start * D, T * D), T, cfg.HcCount, cfg.HiddenSize), emb, T,
                    start, gated, w);
                got.AddRange(y.AsReadOnlySpan<float>().ToArray());
                start += T;
            }
        }
        finally
        {
            foreach (Tensor t in w.All()) t.Dispose();
        }
        AssertClose(want, got.ToArray());
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4f * Math.Max(1f, Math.Abs(expected[i])), $"element {i}: {expected[i]} vs {actual[i]}");
    }
}

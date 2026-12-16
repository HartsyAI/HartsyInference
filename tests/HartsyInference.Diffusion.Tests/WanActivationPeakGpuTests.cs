using System.Diagnostics;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Tests.Shared;
using HartsyInference.Video.Pipelines;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>What one Wan 14B forward at 848x480 and 81 frames needs beside its weights on CUDA, against the bytes the placement keeps free for it
/// (<c>WanVideoPipeline.WanActivationReserveBytes</c>). Synthetic fp8 weights, a few of the 40 blocks: every block runs the same way, so a few give
/// the whole model's activation peak. The cache of converted fp8 weights is measured apart, because it fills free memory on purpose and grows with
/// the number of blocks. Needs about 11 GB free on the card.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class WanActivationPeakGpuTests(ITestOutputHelper output)
{
    private const int Blocks = 4, Frames = 21, Height = 60, Width = 106, TextRows = 512;
    private static readonly WanVideoConfig Config = WanVideoConfig.T2V_A14B with { NumLayers = Blocks };

    [CudaDeviceFact]
    public void TheForwardsActivationsFitTheirReserve()
    {
        long tokens = (long)Frames * (Height / 2) * (Width / 2);
        long reserve = WanVideoPipeline.WanActivationReserveBytes(tokens, Config.InnerDim, sizeof(float));
        using Weights weights = new();
        (long live, _) = Measure(weights, keepConvertedWeights: false);
        (long cached, long kept) = Measure(weights, keepConvertedWeights: true);
        output.WriteLine($"{tokens} tokens: reserve {reserve >> 20} MiB, activations {live >> 20} MiB; "
            + $"with converted weights kept {cached >> 20} MiB, of which {kept >> 20} MiB stay after the forward ({Blocks} blocks)");
        Assert.InRange(live, 1, reserve);
    }

    /// <summary>The pool's peak use during one forward after a warm-up, and what it still holds afterwards.</summary>
    private (long Peak, long Kept) Measure(Weights weights, bool keepConvertedWeights)
    {
        using CudaBackend cuda = GpuDevices.OpenCuda();
        cuda.CacheWeightCasts = keepConvertedWeights;
        using WanVideoTransformer transformer = new(Config);
        transformer.LoadWeights(weights.Map);
        cuda.PreloadWeights(transformer.EnumerateWeights());
        using Tensor latent = Random(1, 1, 16, Frames, Height, Width), text = Random(2, TextRows, Config.TextDim);
        try
        {
            (_, long before) = cuda.GetMemPoolUsage();
            long peak = 0;
            for (int call = 1; call <= 2; call++)
            {
                cuda.GetMemPoolHighWater(reset: true);
                Stopwatch clock = Stopwatch.StartNew();
                using (Tensor velocity = transformer.Forward(cuda, latent, text, 700f)) _ = velocity.AsReadOnlySpan<float>().Length;
                cuda.Sync();
                (long reservedHigh, long usedHigh) = cuda.GetMemPoolHighWater(reset: false);
                peak = Math.Max(peak, usedHigh - before);
                cuda.FreeActivations();
                output.WriteLine($"converted weights kept {keepConvertedWeights}, call {call}: used {(usedHigh - before) >> 20} MiB, "
                    + $"reserved {reservedHigh >> 20} MiB, {clock.Elapsed.TotalSeconds:F1} s");
            }
            (_, long after) = cuda.GetMemPoolUsage();
            return (peak, after - before);
        }
        finally
        {
            cuda.FreeWeights(transformer.EnumerateWeights());
        }
    }

    private static Tensor Random(int seed, params long[] shape)
    {
        Random random = new(seed);
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        foreach (ref float value in tensor.AsSpan<float>()) value = (float)(random.NextDouble() - 0.5);
        return tensor;
    }

    /// <summary>A checkpoint of the 14B shape in fp8. The blocks share one host buffer per shape but are separate tensors, as the device caches see them.</summary>
    private sealed unsafe class Weights : IDisposable
    {
        private readonly Dictionary<string, Tensor> _buffers = [];

        public Weights()
        {
            int inner = Config.InnerDim;
            Dense("patch_embedding.weight", inner, 16, 1, 2, 2);
            Dense("patch_embedding.bias", inner);
            Dense("proj_out.weight", 64, inner);
            Dense("proj_out.bias", 64);
            Dense("scale_shift_table", 1, 2, inner);
            Linear("condition_embedder.time_embedder.linear_1", inner, Config.FreqDim);
            Linear("condition_embedder.time_embedder.linear_2", inner, inner);
            Linear("condition_embedder.time_proj", 6 * inner, inner);
            Linear("condition_embedder.text_embedder.linear_1", inner, Config.TextDim);
            Linear("condition_embedder.text_embedder.linear_2", inner, inner);
            for (int block = 0; block < Blocks; block++)
            {
                string name = $"blocks.{block}";
                Dense($"{name}.scale_shift_table", 1, 6, inner);
                foreach (string attention in new[] { "attn1", "attn2" })
                {
                    foreach (string projection in new[] { "to_q", "to_k", "to_v", "to_out.0" }) Linear($"{name}.{attention}.{projection}", inner, inner);
                    Dense($"{name}.{attention}.norm_q.weight", inner);
                    Dense($"{name}.{attention}.norm_k.weight", inner);
                }
                Dense($"{name}.norm2.weight", inner);
                Dense($"{name}.norm2.bias", inner);
                Linear($"{name}.ffn.net.0.proj", Config.FfnDim, inner);
                Linear($"{name}.ffn.net.2", inner, Config.FfnDim);
            }
        }

        public Dictionary<string, Tensor> Map { get; } = [];

        private void Linear(string name, int outputs, int inputs)
        {
            Map[$"{name}.weight"] = Shared(DType.F8E4M3, outputs, inputs);
            Dense($"{name}.bias", outputs);
        }

        private void Dense(string name, params long[] shape) => Map[name] = Shared(DType.F32, shape);

        private Tensor Shared(DType dtype, params long[] shape)
        {
            TensorShape size = new(shape);
            string key = $"{dtype} {size}";
            if (!_buffers.TryGetValue(key, out Tensor? buffer))
            {
                _buffers[key] = buffer = new Tensor(size, dtype);
                if (dtype == DType.F32)
                    foreach (ref float value in buffer.AsSpan<float>()) value = 0.01f;
                else
                    buffer.AsSpan<byte>().Fill(0x18);   // a small positive e4m3 value
            }
            return new Tensor(buffer.DataPointer, size, dtype);
        }

        public void Dispose()
        {
            foreach (Tensor tensor in Map.Values) tensor.Dispose();
            foreach (Tensor buffer in _buffers.Values) buffer.Dispose();
        }
    }
}

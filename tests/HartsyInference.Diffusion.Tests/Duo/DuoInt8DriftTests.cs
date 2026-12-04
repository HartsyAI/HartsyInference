using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Duo;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Duo;

/// <summary>What the int8 ConvRot repack costs on a small synthetic Duo DiT (hidden 256, 4 heads of 128, ffn 512, 4 blocks, ConvRot group 256 as
/// shipped, so out_proj and fc2 rotate two groups per row): the same BF16 weights run once as stored and once quantized by <see cref="DuoQuantizer"/>'s codec and widened on the host as the CPU
/// recipe does (<see cref="QuantizedWeightPolicy"/>), with the same inputs and the same replayed noise. Each block linear is drawn with a few
/// heavy input columns, the outlier pattern ConvRot exists for. On the CPU this is the weight-only error; a CUDA int8 GEMM also quantizes the
/// activations of the layers not kept at full precision, which <see cref="DuoInt8GpuTests"/> measures. The bounds were written before the first run.</summary>
public sealed class DuoInt8DriftTests(ITestOutputHelper output)
{
    private const int Hidden = 256, Heads = 4, HeadDim = 128, Inner = Heads * HeadDim, Ffn = 512, TextDim = 32, Layers = 4;
    private const int VideoIn = 96, AudioIn = 32, TimeEmbedHidden = 32, TimeEmbedDim = 16, Group = 256;
    private const int Shared = 3, BodyRows = 2, AudioSteps = 3, Height = 8, Width = 8, Steps = 2;
    internal const int RolloutBlocks = 6;

    /// <summary>Relative L2 of one block's clean latent, int8 against BF16. Bound set before the first run.</summary>
    internal const double BlockBound = 0.05;

    /// <summary>The largest block's relative L2 over the first block's, over a six-block rollout with eviction. Bound set before the first run.</summary>
    internal const double GrowthBound = 4.0;

    private static readonly string[] _linears = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];

    [Fact]
    public void EachLinearClassDecodesWithinAPercentOfItsBf16Weights()
    {
        Dictionary<string, float[]> master = MasterWeights();
        foreach (string layer in _linears)
        {
            double worst = 0, unrotated = 0;
            for (int block = 0; block < Layers; block++)
            {
                string key = $"blocks.{block}.{layer}.weight";
                (int rows, int columns) = Shape(key);
                using Tensor bf16 = Bf16(master[key], rows, columns);
                using Tensor decoded = Decode(bf16, Group), plain = Decode(bf16, 0);
                worst = Math.Max(worst, RelativeL2(Floats(decoded), Floats(bf16)));
                unrotated = Math.Max(unrotated, RelativeL2(Floats(plain), Floats(bf16)));
            }
            output.WriteLine($"{layer}: worst relative L2 of the int8 decode over {Layers} blocks {worst:E3} (unrotated, as a full-precision layer is stored: {unrotated:E3})");
            Assert.InRange(worst, 1e-6, 0.01);
        }
    }

    [Fact]
    public void TheFirstChunkMovesLittleWithOneBlockOrAllBlocksInt8()
    {
        Dictionary<string, float[]> master = MasterWeights();
        float[] reference = FirstBlock(master, quantized: _ => false);
        double all = RelativeL2(FirstBlock(master, quantized: _ => true), reference);
        output.WriteLine($"all {Layers} blocks int8: relative L2 of the first chunk's clean video {all:E3}");
        for (int block = 0; block < Layers; block++)
        {
            int only = block;
            double alone = RelativeL2(FirstBlock(master, quantized: b => b == only), reference);
            output.WriteLine($"block {block} alone int8: {alone:E3}");
            Assert.InRange(alone, 1e-7, BlockBound);
        }
        Assert.InRange(all, 1e-6, BlockBound);
    }

    [Fact]
    public void ASixBlockRolloutWithEvictionStaysWithinTheDriftBound()
    {
        Dictionary<string, float[]> master = MasterWeights();
        (IReadOnlyList<float[]> bf16, int bf16Cached) = Rollout(master, quantize: false);
        (IReadOnlyList<float[]> int8, int int8Cached) = Rollout(master, quantize: true);
        Assert.Equal(bf16Cached, int8Cached);
        // The window holds the prefix and two blocks, so blocks 2 to 5 run after evictions.
        Assert.True(bf16Cached < Prefix + (RolloutBlocks * BlockCommitRows), $"No eviction: {bf16Cached} rows held.");

        double[] drift = new double[RolloutBlocks];
        for (int block = 0; block < RolloutBlocks; block++)
        {
            drift[block] = RelativeL2(int8[block], bf16[block]);
            output.WriteLine($"block {block}: relative L2 of the clean video, int8 against BF16, {drift[block]:E3}");
        }
        output.WriteLine($"growth (largest / first) {drift.Max() / drift[0]:F2}");
        Assert.All(drift, d => Assert.InRange(d, 1e-7, BlockBound));
        Assert.True(drift.Max() / drift[0] <= GrowthBound, $"Drift grew {drift.Max() / drift[0]:F2}x over the rollout.");
    }

    private const int Prefix = Shared + (Height / 2 * (Width / 2));
    private const int BlockCommitRows = (5 * (Height / 2) * (Width / 2)) + (2 * AudioSteps);

    /// <summary>The clean video rows of the first block on <paramref name="backend"/> (the CPU by default), with the block linears of the blocks
    /// <paramref name="quantized"/> picks stored int8 and prepared for <paramref name="holder"/> (the backend by default).</summary>
    internal static float[] FirstBlock(Dictionary<string, float[]> master, Func<int, bool> quantized, IBackend? backend = null, IBackend? holder = null)
    {
        backend ??= TestBackends.Cpu;
        using Model model = Build(master, quantized, holder ?? backend);
        using DuoStreamCache cache = new(backend, blocks: Layers, width: Inner, capacityRows: 512);
        DuoChunkSession session = new(model.Transformer, backend, Sample(1), DuoRopePolicy.New, cache);
        session.Prefill(Values(2, Shared * TextDim, 1f), Values(30, (Height / 2 * (Width / 2)) * VideoIn, 1f));
        return session.GenerateBlock(0, Values(10, BodyRows * TextDim, 1f), Values(40, 5 * (Height / 2) * (Width / 2) * VideoIn, 1f),
            Values(50, 2 * AudioSteps * AudioIn, 1f), Steps, 1.0).Video;
    }

    internal static (IReadOnlyList<float[]> Video, int CachedRows) Rollout(Dictionary<string, float[]> master, bool quantize, IBackend? backend = null)
    {
        backend ??= TestBackends.Cpu;
        using Model model = Build(master, _ => quantize, backend);
        using DuoStreamCache cache = new(backend, blocks: Layers, width: Inner, capacityRows: Prefix + (2 * BlockCommitRows));
        DuoChunkSession session = new(model.Transformer, backend, Sample(RolloutBlocks), DuoRopePolicy.New, cache);
        session.Prefill(Values(2, Shared * TextDim, 1f), Values(30, (Height / 2 * (Width / 2)) * VideoIn, 1f));
        List<float[]> video = [];
        for (int block = 0; block < RolloutBlocks; block++)
        {
            video.Add(session.GenerateBlock(block, Values(10 + block, BodyRows * TextDim, 1f), Values(40 + block, 5 * (Height / 2) * (Width / 2) * VideoIn, 1f),
                Values(50 + block, 2 * AudioSteps * AudioIn, 1f), Steps, 1.0).Video);
        }
        return (video, cache.Length);
    }

    /// <summary>The transformer and what its weights borrow, disposed together.</summary>
    private sealed class Model(MiniMaxH3Transformer transformer, List<IDisposable> owned) : IDisposable
    {
        public MiniMaxH3Transformer Transformer { get; } = transformer;

        public void Dispose()
        {
            Transformer.Dispose();
            foreach (IDisposable item in owned)
            {
                item.Dispose();
            }
        }
    }

    /// <summary>Loads <paramref name="master"/>: block linears as BF16, or, for the blocks <paramref name="quantized"/> picks, as int8 ConvRot rows
    /// with their scale on <see cref="Tensor.QuantInfo"/>, prepared by the quant policy for <paramref name="holder"/> as the Duo recipe does: kept
    /// packed where it has an int8 path, widened to BF16 on the host where not.</summary>
    private static Model Build(Dictionary<string, float[]> master, Func<int, bool> quantized, IBackend holder)
    {
        List<IDisposable> owned = [];
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        foreach ((string key, float[] values) in master)
        {
            (int rows, int columns) = Shape(key);
            Tensor tensor = DuoQuantizer.IsQuantizedLinear(key, out _) ? Bf16(values, rows, columns) : F32(values, rows, columns);
            owned.Add(tensor);
            if (DuoQuantizer.IsQuantizedLinear(key, out _) && quantized(int.Parse(key.Split('.')[1])))
            {
                (Tensor weight, Tensor scale) = DuoQuantizer.Quantize(tensor, Group);
                weight.QuantInfo = new QuantWeightInfo { Format = DuoQuantizer.QuantFormat, RowScale = scale, ConvRotGroupSize = Group };
                owned.Add(weight);
                owned.Add(scale);
                tensor = weight;
            }
            weights[key] = tensor;
        }
        owned.Add(QuantizedWeightPolicy.PrepareForBackend(weights, holder, DType.BF16));
        MiniMaxH3Transformer transformer = new(Config());
        transformer.LoadWeights(weights);
        return new Model(transformer, owned);
    }

    private static MiniMaxH3Config Config() => new()
    {
        HiddenSize = Hidden, NumLayers = Layers, TokenRefinerNumLayers = 1, NumAttentionHeads = Heads, AttentionHeadDim = HeadDim, FfnHiddenSize = Ffn,
        LatentsDim = 24, HasAudio = true, AudioLatentsDim = AudioIn, TextDim = TextDim, OutputHeadCount = 4, TimeEmbedHiddenSize = TimeEmbedHidden,
        TimeEmbedDim = TimeEmbedDim,
    };

    private static DuoSampleInput Sample(int blocks) => new()
    {
        SampleId = 4,
        SharedDescriptionRows = 2,
        SharedCueRows = 1,
        Reference = new DuoGrid(1, Height, Width),
        Blocks = Enumerable.Range(0, blocks).Select(b => new DuoBlockInput
        {
            StartMs = 708.0 * b,
            BodyTextRows = BodyRows,
            Video = new DuoGrid(5, Height, Width),
            AudioSteps = AudioSteps,
            FrameStartsMs = Enumerable.Range(0, 5).Select(f => (708.0 * b) + (100.0 * f)).ToArray(),
        }).ToArray(),
        CleanBlocks = 0,
        NoisyBlocks = [0],
    };

    /// <summary>Every weight of the model as F32 values: projections drawn with standard deviation one over the square root of their input width,
    /// one input column in 64 of every block linear scaled by 8, norms one.</summary>
    internal static Dictionary<string, float[]> MasterWeights()
    {
        Dictionary<string, float[]> weights = new(StringComparer.Ordinal);
        int seed = 1;
        void Add(string key, bool outliers = false)
        {
            (int rows, int columns) = Shape(key);
            float[] values = Gaussian(rows * columns, seed++, 1f / MathF.Sqrt(columns));
            if (outliers)
            {
                for (int c = 0; c < columns; c += 64)
                {
                    for (int r = 0; r < rows; r++)
                    {
                        values[(r * columns) + c] *= 8f;
                    }
                }
            }
            weights[key] = values;
        }
        void Ones(string key) => weights[key] = Enumerable.Repeat(1f, Shape(key).Rows).ToArray();
        Add("video_patch_proj.weight");
        Add("audio_patch_proj.weight");
        Add("condition_proj.weight");
        Add("time_embedder.proj_in.weight");
        Add("time_embedder.proj_out.weight");
        Ones("token_refiner.final_norm.weight");
        Ones("final_layer.norm.weight");
        Add("final_layer.adaln_proj.linear.weight");
        Add("final_layer.video_out.weight");
        Add("final_layer.audio_out.weight");
        foreach (string prefix in Enumerable.Range(0, Layers).Select(b => $"blocks.{b}").Append("token_refiner.blocks.0"))
        {
            Ones($"{prefix}.norm1.weight");
            Ones($"{prefix}.norm2.weight");
            Ones($"{prefix}.attn.q_norm.weight");
            Ones($"{prefix}.attn.k_norm.weight");
            foreach (string layer in _linears)
            {
                Add($"{prefix}.{layer}.weight", outliers: true);
            }
            if (prefix.StartsWith("blocks.", StringComparison.Ordinal))
            {
                Add($"{prefix}.adaln_proj.linear.weight");
            }
        }
        return weights;
    }

    private static (int Rows, int Columns) Shape(string key)
    {
        string name = key[(key.StartsWith("token_refiner.blocks.", StringComparison.Ordinal) ? "token_refiner.blocks.0.".Length
            : key.StartsWith("blocks.", StringComparison.Ordinal) ? key.IndexOf('.', "blocks.".Length) + 1 : 0)..];
        return name switch
        {
            "video_patch_proj.weight" => (Hidden, VideoIn),
            "audio_patch_proj.weight" => (Hidden, AudioIn),
            "condition_proj.weight" => (Hidden, TextDim),
            "time_embedder.proj_in.weight" => (TimeEmbedHidden, 256),
            "time_embedder.proj_out.weight" => (TimeEmbedDim, TimeEmbedHidden),
            "final_layer.adaln_proj.linear.weight" => (2 * Hidden, TimeEmbedDim),
            "final_layer.video_out.weight" => (VideoIn, Hidden),
            "final_layer.audio_out.weight" => (AudioIn, Hidden),
            "adaln_proj.linear.weight" => (18 * Hidden, TimeEmbedDim),
            "attn.qkv_proj.weight" => (3 * Inner, Hidden),
            "attn.out_proj.weight" => (Hidden, Inner),
            "mlp.fc1.weight" => (2 * Ffn, Hidden),
            "mlp.fc2.weight" => (Hidden, Ffn),
            "attn.q_norm.weight" or "attn.k_norm.weight" => (HeadDim, 1),
            _ when name.EndsWith("norm.weight", StringComparison.Ordinal) || name.EndsWith("norm1.weight", StringComparison.Ordinal)
                || name.EndsWith("norm2.weight", StringComparison.Ordinal) => (Hidden, 1),
            _ => throw new ArgumentException($"No shape for '{key}'."),
        };
    }

    private static Tensor Decode(Tensor bf16, int group)
    {
        (Tensor weight, Tensor scale) = DuoQuantizer.Quantize(bf16, group);
        using (weight)
        using (scale)
        {
            return Int8ConvRotCodec.DequantToBf16(weight, scale, group);
        }
    }

    private static Tensor Bf16(float[] values, int rows, int columns)
    {
        using Tensor f32 = F32(values, rows, columns);
        return f32.CastTo(DType.BF16);
    }

    private static Tensor F32(float[] values, int rows, int columns)
    {
        Tensor tensor = columns == 1 ? new Tensor(new TensorShape(rows), DType.F32) : new Tensor(new TensorShape(rows, columns), DType.F32);
        values.AsSpan().CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static float[] Floats(Tensor tensor)
    {
        using Tensor f32 = tensor.CastTo(DType.F32);
        return f32.AsSpan<float>().ToArray();
    }

    internal static double RelativeL2(float[] value, float[] reference)
    {
        Assert.Equal(reference.Length, value.Length);
        double error = 0, norm = 0;
        for (int i = 0; i < value.Length; i++)
        {
            double d = value[i] - reference[i];
            error += d * d;
            norm += (double)reference[i] * reference[i];
        }
        return Math.Sqrt(error / norm);
    }

    private static float[] Gaussian(int count, int seed, float std)
    {
        Random random = new(seed);
        float[] values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = std * (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()));
        }
        return values;
    }

    private static float[] Values(int seed, int count, float scale) => Gaussian(count, 7000 + seed, scale);
}

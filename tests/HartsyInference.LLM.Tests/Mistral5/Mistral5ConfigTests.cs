using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Moe;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Mistral5;
using HartsyInference.LLM.Transformer.Quant;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.LLM.Tests.Mistral5;

public sealed class Mistral5ConfigTests
{
    private const int PackedExpertBytes = 2 * (64 * 32 / 2 + 64 * 32 / 32);
    private const string Params = """
        {
          "dim": 32, "hidden_dim": 64, "vocab_size": 256,
          "max_position_embeddings": 512, "n_layers": 5,
          "n_heads": 4, "n_kv_heads": 1, "head_dim": 8, "norm_eps": 0.00001,
          "layer_naming_convention": "megatron", "nope": "nope",
          "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16,
          "hybrid_layer_pattern": "M-*EM",
          "dsa": {"n_heads": 2, "head_dim": 8, "topk": 32, "sharing": "off,off,full,off,off"},
          "gdp": {
            "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 4,
            "conv_kernel_size": 4, "num_householder": 3, "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": DECAY}
          },
          "moe": {
            "num_experts": 16, "num_experts_per_tok": 3, "expert_hidden_dim": 64, "expert_latent_dim": 32,
            "routed_scale": 3.16, "renorm_strategy": "NORMALIZED_SIGMOID", "experts_fake_quant": "mxfp4",
            "router_bias_space": "BIAS"
          },
          "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}}
        }
        """;

    [Theory]
    [InlineData("score", "null", SelectionBiasSpace.Score, null)]
    [InlineData("logit", "-20", SelectionBiasSpace.Logit, -20f)]
    public void RetainsVariantBiasAndSeparatesCheckpointSlots(string bias, string decay,
        SelectionBiasSpace expectedBias, float? expectedFloor)
    {
        Mistral5Config config = Parse(bias, decay);
        Assert.Equal(expectedBias, config.RouterBiasSpace);
        Assert.Equal(expectedFloor, config.DeltaDecayFloor);
        Assert.Equal(3, config.Blocks.Count);
        Assert.Equal(new Mistral5Block(0, 1, true, false, false), config.Blocks[0]);
        Assert.Equal(new Mistral5Block(2, 3, false, true, true), config.Blocks[1]);
        Assert.Equal(new Mistral5Block(4, null, true, false, false), config.Blocks[2]);
        Assert.Equal(1, config.Blocks[0].FeedForwardWeightSlot);
        Assert.Equal(2, config.Blocks[1].FeedForwardWeightSlot);
        Assert.Null(config.Blocks[2].FeedForwardWeightSlot);
    }

    [Fact]
    public void RejectsAnOrphanFeedForwardSlot()
    {
        string json = Params.Replace("BIAS", "score", StringComparison.Ordinal).Replace("DECAY", "null", StringComparison.Ordinal)
            .Replace("M-*EM", "--*EM", StringComparison.Ordinal);
        Assert.Throws<InvalidDataException>(() => Mistral5Config.Parse(json));
    }

    [Theory]
    [InlineData("score", 2, 1)]
    [InlineData("logit", 0, 1)]
    public void LearnedBiasMovesSelectionOnly(string biasSpace, int first, int second)
    {
        Mistral5Config config = Parse(biasSpace, "null") with { Experts = 3, ExpertsPerToken = 2 };
        using CpuBackend backend = new();
        using Tensor logits = new(new TensorShape(1, 3), DType.F32);
        using Tensor bias = new(new TensorShape(3), DType.F32);
        using Tensor indices = new(new TensorShape(1, 2), DType.I32);
        using Tensor weights = new(new TensorShape(1, 2), DType.F32);
        ReadOnlySpan<float> raw = [2f, 1.5f, 0f];
        ReadOnlySpan<float> correction = [-0.4f, 0f, 0.4f];
        raw.CopyTo(logits.AsSpan<float>());
        correction.CopyTo(bias.AsSpan<float>());

        Mistral5Router.Route(backend, config, indices, weights, logits, bias);

        Assert.Equal(new[] { first, second }, indices.AsReadOnlySpan<int>().ToArray());
        float firstRaw = 1f / (1f + MathF.Exp(-raw[first]));
        float secondRaw = 1f / (1f + MathF.Exp(-raw[second]));
        Assert.Equal(config.RouterScale * firstRaw / (firstRaw + secondRaw), weights.AsReadOnlySpan<float>()[0], 6);
        Assert.Equal(config.RouterScale * secondRaw / (firstRaw + secondRaw), weights.AsReadOnlySpan<float>()[1], 6);
    }

    [Theory]
    [InlineData("M-*-M", 0)]
    [InlineData("M-*EM", PackedExpertBytes)]
    [InlineData("ME*EM", PackedExpertBytes)]
    public void MappedProjectionPreservesPartialWindowAndReducesBudget(string pattern, int expertBytes)
    {
        const int width = 32;
        const int rows = 517;
        const string prefix = "layers.0.shared_experts.w1";
        DirectoryInfo folder = Directory.CreateTempSubdirectory();
        try
        {
            string checkpointPath = Path.Combine(folder.FullName, "model.safetensors");
            File.WriteAllText(Path.Combine(folder.FullName, "params.json"),
                Params.Replace("BIAS", "logit", StringComparison.Ordinal).Replace("DECAY", "-20", StringComparison.Ordinal)
                    .Replace("M-*EM", pattern, StringComparison.Ordinal));
            using Tensor original = new(new TensorShape(rows, width), DType.F32);
            Span<float> values = original.AsSpan<float>();
            for (int i = 0; i < values.Length; i++)
                values[i] = (i % 21 - 10) / 32f;
            using Tensor bf16 = original.CastTo(DType.BF16);
            SafeTensorsMerger.Write(checkpointPath, [new(prefix + ".weight", bf16)]);

            using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(checkpointPath);
            using Mistral5Projection resident = Mistral5Projection.Load(checkpoint, prefix, rows, width);
            long residentBytes = checkpoint.EstimateHostBytes(32, 2);
            checkpoint.MapDenseProjections = true;
            using Mistral5Projection mapped = Mistral5Projection.Load(checkpoint, prefix, rows, width);
            long mappedBytes = checkpoint.EstimateHostBytes(32, 2);
            Assert.Equal((rows * width - Mistral5Checkpoint.ProjectionWindowRows * (width + 2)) * sizeof(float) - expertBytes,
                residentBytes - mappedBytes);

            using CpuBackend backend = new();
            using Tensor input = new(new TensorShape(2, width), DType.F32);
            using Tensor expected = new(new TensorShape(2, rows), DType.F32);
            using Tensor actual = new(expected.Shape, DType.F32);
            Span<float> inputs = input.AsSpan<float>();
            for (int i = 0; i < inputs.Length; i++)
                inputs[i] = (i % 17 - 8) / 16f;
            resident.Forward(backend, expected, input);
            mapped.Forward(backend, actual, input);
            Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), actual.AsReadOnlySpan<float>().ToArray());
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    [Fact]
    public void ExpertWindowReusesBothPackedProjectionsAndScalesAcrossRoutes()
    {
        DirectoryInfo folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "model.safetensors");
            File.WriteAllText(Path.Combine(folder.FullName, "params.json"),
                Params.Replace("BIAS", "score", StringComparison.Ordinal).Replace("DECAY", "null", StringComparison.Ordinal));
            WriteExperts(path);
            using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(path);
            Assert.Equal(PackedExpertBytes, Mistral5ExpertWindow.RequiredBytes(checkpoint.Config));
            using Mistral5ExpertWindow window = new(checkpoint.Config);
            using CpuBackend backend = new();
            using Tensor input = new(new TensorShape(1, 32), DType.F32);
            using Tensor hidden = new(new TensorShape(1, 64), DType.F32);
            using Tensor expected = new(input.Shape, DType.F32);
            using Tensor actual = new(input.Shape, DType.F32);
            input.AsSpan<float>().Fill(0.25f);
            PackedMxfp4Expert? previous = null;
            for (int id = 0; id < 2; id++)
            {
                PackedMxfp4Expert source = checkpoint.GetExpert(1, id);
                using Tensor up = source.Up.Packed, upScale = source.Up.Recipe.Scale!;
                using Tensor down = source.Down.Packed, downScale = source.Down.Recipe.Scale!;
                PackedMxfp4Expert staged = window.Read(source);
                AssertCopy(up, staged.Up.Packed, previous?.Up.Packed);
                AssertCopy(upScale, staged.Up.Recipe.Scale!, previous?.Up.Recipe.Scale);
                AssertCopy(down, staged.Down.Packed, previous?.Down.Packed);
                AssertCopy(downScale, staged.Down.Recipe.Scale!, previous?.Down.Recipe.Scale);
                Mistral5Expert.Forward(backend, expected, input, hidden, source, checkpoint.Config.FeedForwardClamp);
                Mistral5Expert.Forward(backend, actual, input, hidden, staged, checkpoint.Config.FeedForwardClamp);
                Assert.Equal(expected.AsReadOnlySpan<float>().ToArray(), actual.AsReadOnlySpan<float>().ToArray());
                previous = staged;
            }
        }
        finally
        {
            folder.Delete(recursive: true);
        }

        static void AssertCopy(Tensor source, Tensor copy, Tensor? previous)
        {
            Assert.True(MappedTensorReads.IsMappedView(source));
            Assert.False(MappedTensorReads.IsMappedView(copy));
            if (previous is not null)
                Assert.Same(previous, copy);
            Assert.Equal(source.Shape, copy.Shape);
            Assert.Equal(source.AsReadOnlySpan<byte>().ToArray(), copy.AsReadOnlySpan<byte>().ToArray());
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ResidentFp8ProjectionReusesBudgetedF32WeightAndMatchesBlockWidening(bool mapDenseProjections)
    {
        const string prefix = "layers.0.attention.wq";
        const string quantization = """
            "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK", "block_size_in": 32, "block_size_out": 1},
            """;
        DirectoryInfo folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "model.safetensors");
            // Isolate the scaled projection budget from any workspace used by routed experts.
            File.WriteAllText(Path.Combine(folder.FullName, "params.json"), Params.Replace("BIAS", "score", StringComparison.Ordinal)
                .Replace("M-*EM", "M-*-M", StringComparison.Ordinal)
                .Replace("DECAY", "null", StringComparison.Ordinal).Insert(1, quantization));
            using Tensor original = new(new TensorShape(4, 64), DType.F32);
            Span<float> values = original.AsSpan<float>();
            for (int i = 0; i < values.Length; i++)
                values[i] = (i % 43 - 21) / 32f;
            using Tensor weight = original.CastTo(DType.BF16);
            using Tensor scale = new(new TensorShape(4, 2), DType.F32);
            for (int i = 0; i < 8; i++)
                scale.AsSpan<float>()[i] = i % 2 == 0 ? 0.125f : 0.0625f;
            SafeTensorsMerger.Write(path, [new(prefix + ".weight", weight), new(prefix + ".qscale_weight", scale)]);

            using Mistral5Checkpoint checkpoint = Mistral5Checkpoint.Open(path);
            checkpoint.MapDenseProjections = mapDenseProjections;
            long stateBytes = checkpoint.EstimateSequenceBytes(32) + checkpoint.EstimateScratchBytes(32, 2);
            long residentBytes = (weight.Shape.ElementCount + scale.Shape.ElementCount) * sizeof(float);
            Assert.Equal(residentBytes, checkpoint.EstimateHostBytes(32, 2) - stateBytes);
            using Mistral5Projection projection = Mistral5Projection.Load(checkpoint, prefix, 4, 64);
            using Tensor packed = new(weight.Shape, DType.F8E4M3);
            using Tensor exponents = new(scale.Shape, DType.U8);
            Fp8BlockE8M0Codec.QuantizeBf16Rows(packed, exponents, weight, scale);
            using CpuBackend backend = new();
            List<Tensor> observed = [];
            IBackend traced = ForwardingBackend.Create(backend, (_, _, matrix, _) =>
            {
                observed.Add(matrix);
                return false;
            });
            using Tensor input = new(new TensorShape(2, 64), DType.F32);
            using Tensor reference = new(new TensorShape(2, 4), DType.F32);
            using Tensor actual = new(reference.Shape, DType.F32);
            for (int trial = 0; trial < 2; trial++)
            {
                Span<float> inputs = input.AsSpan<float>();
                for (int i = 0; i < inputs.Length; i++)
                    inputs[i] = (i % 17 - 8 + trial) / 16f;
                backend.Fp8BlockLinear(reference, input, packed, scale, null, blockRows: 1, blockCols: 32);
                projection.Forward(traced, actual, input);
                Assert.Equal(reference.AsReadOnlySpan<float>().ToArray(), actual.AsReadOnlySpan<float>().ToArray());
                Assert.Equal(trial + 1, observed.Count);
                Assert.Same(observed[0], observed[trial]);
                Assert.Equal(DType.F32, observed[trial].DType);
                Assert.True(observed[trial].OwnsMemory);
            }
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    private static void WriteExperts(string path)
    {
        List<KeyValuePair<string, Tensor>> tensors = [];
        try
        {
            for (int id = 0; id < 2; id++)
            {
                Add($"layers.2.experts.{id}.w1", 64, 32, 2 * id);
                Add($"layers.2.experts.{id}.w2", 32, 64, 2 * id + 1);
            }
            SafeTensorsMerger.Write(path, tensors);
        }
        finally
        {
            foreach (KeyValuePair<string, Tensor> entry in tensors)
                entry.Value.Dispose();
        }

        void Add(string prefix, int rows, int columns, int seed)
        {
            Tensor packed = new(new TensorShape(rows, columns / 2), DType.U8);
            tensors.Add(new(prefix + ".weight", packed));
            Tensor scale = new(new TensorShape(rows, columns / 32), DType.U8);
            tensors.Add(new(prefix + ".weight_scale", scale));
            Span<byte> weights = packed.AsSpan<byte>(), scales = scale.AsSpan<byte>();
            for (int i = 0; i < weights.Length; i++)
                weights[i] = (byte)((1 + (i + seed) % 7) | ((1 + (2 * i + seed) % 7) << 4));
            for (int i = 0; i < scales.Length; i++)
                scales[i] = (byte)(119 + (i + seed) % 6);
        }
    }

    private static Mistral5Config Parse(string bias, string decay)
        => Mistral5Config.Parse(Params.Replace("BIAS", bias, StringComparison.Ordinal).Replace("DECAY", decay, StringComparison.Ordinal));
}

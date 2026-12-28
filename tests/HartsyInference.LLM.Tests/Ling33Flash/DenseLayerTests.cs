using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Kda;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ling33Flash;

/// <summary>Exercises Ling's HF tensor mapping and the full-rank forget gate on contiguous and cached rows.</summary>
public sealed class DenseLayerTests(ITestOutputHelper log)
{
    private const string Config = """
        {
          "model_type":"bailing_moe_v3_vl",
          "text_config":{
            "model_type":"bailing_hybrid", "layer_group_size":[1,0,1], "num_hidden_layers":3,
            "first_k_dense_replace":2, "hidden_size":8, "intermediate_size":16,
            "num_attention_heads":2, "head_dim":4, "short_conv_kernel_size":4, "hidden_act":"silu",
            "no_kda_lora":true, "kda_safe_gate":true, "kda_lower_bound":-5.0, "rms_norm_eps":1e-6
          }
        }
        """;

    [Fact]
    public void DenseLayerSurvivesCheckpointDisposalAndCachesAcrossCalls()
    {
        using Ling33FlashDenseLayer layer = TinyLayer();
        float[] x = [.. Enumerable.Range(0, 40).Select(i => MathF.Sin(i))];
        float[] output = Run(layer, x, 5);
        Assert.NotEqual(x, output);
        Compare(log, output, Run(layer, x, 1), "tiny decode");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void RejectsMlaAndExpertsBeforeLoadingWeights(int index)
        => Assert.Throws<NotSupportedException>(() => TinyLayer(index));

    [Fact]
    public void RejectsTransposedTensorEvenWhenElementCountMatches()
        => Assert.Throws<InvalidDataException>(() => TinyLayer(transpose: true));

    [Trait("Category", "Integration")]
    [RealWeightsFact("LING33_LAYER0", "LING33_CONFIG", "LING33_INPUT_F32", "LING33_REFERENCE_F32")]
    public void OfficialFirstLayerMatchesPytorchWithAndWithoutCache()
    {
        string PathOf(string name) => Environment.GetEnvironmentVariable(name)!;
        using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(PathOf("LING33_CONFIG")));
        Stopwatch timer = Stopwatch.StartNew();
        using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles([PathOf("LING33_LAYER0")]);
        using Ling33FlashDenseLayer layer = new(checkpoint, config.RootElement, 0);
        log.WriteLine($"Mapped and expanded layer in {timer.Elapsed.TotalMilliseconds:F2} ms.");
        float[] input = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(PathOf("LING33_INPUT_F32"))).ToArray();
        float[] expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(PathOf("LING33_REFERENCE_F32"))).ToArray();
        Assert.Equal(5 * 4096, input.Length);
        Assert.Equal(input.Length, expected.Length);
        for (int run = 1; run <= 3; run++)
            Compare(log, expected, Run(layer, input, 5), $"prefill {run}");
        float[] decoded = Run(layer, input, 4);
        Compare(log, expected, decoded, "4 + 1 decode");
        if (Environment.GetEnvironmentVariable("LING33_ARTIFACTS") is { Length: > 0 } directory)
        {
            string output = Path.Combine(directory, $"ling33-layer0-{Guid.NewGuid():N}.f32");
            using FileStream file = new(output, FileMode.CreateNew, FileAccess.Write);
            file.Write(MemoryMarshal.AsBytes(decoded.AsSpan()));
            log.WriteLine($"Saved cached F32 sequence at {output}.");
        }
    }

    private float[] Run(Ling33FlashDenseLayer layer, float[] x, int chunk)
    {
        using CpuBackend backend = new();
        using KdaState state = new(layer.Settings);
        int width = layer.Settings.Hidden;
        float[] output = new float[x.Length];
        for (int start = 0; start < x.Length; start += chunk * width)
        {
            int count = Math.Min(chunk * width, x.Length - start);
            using Tensor rows = HostMath.Tensor(x.AsSpan(start, count), count / width, width);
            using Tensor result = new(rows.Shape, DType.F32);
            Stopwatch timer = Stopwatch.StartNew();
            layer.Forward(backend, rows, result, state);
            log.WriteLine($"{count / width} tokens in {timer.Elapsed.TotalMilliseconds:F2} ms.");
            result.AsReadOnlySpan<float>().CopyTo(output.AsSpan(start, count));
        }
        return output;
    }

    internal static void Compare(ITestOutputHelper log, float[] expected, float[] actual, string name)
    {
        Assert.Equal(expected.Length, actual.Length);
        double aa = 0, bb = 0, ab = 0, max = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double a = expected[i], b = actual[i];
            aa += a * a;
            bb += b * b;
            ab += a * b;
            max = Math.Max(max, Math.Abs(a - b));
        }
        double cosine = ab / Math.Sqrt(aa * bb);
        log.WriteLine($"{name} cosine {cosine:G12}, max absolute error {max:G6}, last values {string.Join(", ", actual[^6..])}");
        Assert.True(cosine >= 0.99999 && max <= 0.001, $"{name} cosine {cosine:G12}, max absolute error {max:G6}");
    }

    private static Ling33FlashDenseLayer TinyLayer(int index = 0, bool transpose = false)
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory();
        string path = Path.Combine(root.FullName, "model.safetensors");
        Dictionary<string, Tensor> weights = [];
        Random random = new(33);
        void Add(string name, params long[] shape)
        {
            Tensor tensor = new(new TensorShape(shape), DType.F32);
            weights.Add("model.layers.0." + name, tensor);
            foreach (ref float x in tensor.AsSpan<float>())
                x = name.Contains("norm", StringComparison.Ordinal) ? 1f : random.NextSingle() - 0.5f;
        }
        try
        {
            Add("input_layernorm.weight", 8);
            Add("post_attention_layernorm.weight", 8);
            Add("attention.A_log", 2);
            Add("attention.dt_bias", 8);
            Add("attention.o_norm.weight", 4);
            foreach (char projection in "qkvfgo")
                Add($"attention.{projection}_proj.weight", 8, 8);
            foreach (char conv in "qkv")
                Add($"attention.{conv}_conv1d.weight", 8, 1, 4);
            Add("attention.b_proj.weight", 2, 8);
            Add("mlp.gate_proj.weight", 16, 8);
            Add("mlp.up_proj.weight", 16, 8);
            Add("mlp.down_proj.weight", transpose ? [16, 8] : [8, 16]);
            SafeTensorsWriter.Save(path, weights);
            using JsonDocument config = JsonDocument.Parse(Config);
            using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles([path]);
            return new Ling33FlashDenseLayer(checkpoint, config.RootElement, index);
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
            File.Delete(path);
            root.Delete();
        }
    }
}

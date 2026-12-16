using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>A music load never quantizes: an int8 weight keeps its bytes and its scales, the LoRA rides beside it, and what the weight computes is the
/// dequantized weight plus the delta. Dense weights merge as before.</summary>
public sealed class Yue2LoraInt8Tests : IDisposable
{
    private const string Key = "model.layers.0.self_attn.q_proj.weight";

    private readonly string _folder = Directory.CreateTempSubdirectory("yue2-lora-int8").FullName;
    private readonly CpuBackend _cpu = new();

    public void Dispose()
    {
        _cpu.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    /// <summary>An int8_tensorwise <c>[16, 16]</c> weight with per-row scales and no rotation, quantized here from a dense one the way a published build was.</summary>
    private static Tensor Int8Weight()
    {
        Tensor dense = Yue2TinyLora.From(Enumerable.Range(0, 256).Select(i => 0.4f * MathF.Cos(i * 0.37f)).ToArray(), 16, 16);
        (Tensor weight, Tensor rowScale) = Int8ConvRotCodec.QuantizeFromF32(dense, 0);
        dense.Dispose();
        weight.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = rowScale, ConvRotGroupSize = 0 };
        return weight;
    }

    private MusicLoadContext Context(float weight, float? encoderWeight = null) => new()
    {
        Backend = _cpu,
        Loras = new LoraStack { Entries = [new LoraEntry { Model = Yue2TinyLora.Write(_folder, "lang" + weight, language: true, acoustic: false), Weight = weight, TextEncoderWeight = encoderWeight }] },
    };

    /// <summary>The expected output rows of <c>x · (W + s·B·A)ᵀ</c> worked out by hand from the dequantized weight.</summary>
    private static float[] Expected(Tensor int8, float[] x, int rows, float strength)
    {
        using Tensor dequantized = Int8ConvRotCodec.DequantToF32Exact(int8, int8.QuantInfo!.RowScale!);
        float[] down = Yue2TinyLora.Down("self_attn.q_proj", 16, 0);
        float[] up = Yue2TinyLora.Up("self_attn.q_proj", 16, 0);
        ReadOnlySpan<float> w = dequantized.AsSpan<float>();
        float[] result = new float[rows * 16];
        for (int row = 0; row < rows; row++)
        {
            for (int outIndex = 0; outIndex < 16; outIndex++)
            {
                float sum = 0f;
                for (int col = 0; col < 16; col++)
                {
                    float delta = 0f;
                    for (int r = 0; r < Yue2TinyLora.Rank; r++)
                    {
                        delta += up[outIndex * Yue2TinyLora.Rank + r] * down[r * 16 + col];
                    }
                    sum += x[row * 16 + col] * (w[outIndex * 16 + col] + strength * delta);
                }
                result[row * 16 + outIndex] = sum;
            }
        }
        return result;
    }

    private float[] Forward(Tensor weight, float[] x, int rows)
    {
        using Tensor input = Yue2TinyLora.From(x, rows, 16);
        using Tensor output = new(new TensorShape(rows, 16), DType.F32);
        _cpu.Linear(output, input, weight, null);
        return [.. output.AsSpan<float>()];
    }

    [Fact]
    public void AnInt8WeightKeepsItsBytesAndScalesAndComputesDequantizedWeightPlusTheDelta()
    {
        Tensor int8 = Int8Weight();
        sbyte[] before = [.. int8.AsSpan<sbyte>()];
        float[] scalesBefore = [.. int8.QuantInfo!.RowScale!.AsSpan<float>()];
        Dictionary<string, Tensor> ar = new() { [Key] = int8 };
        Dictionary<string, Tensor> nar = [];

        using HartsyInference.ModelAssets.Lora.LoraStack stack = MusicLoras.Merge(Context(0.75f), "YuE2", ar, nar)!;

        Tensor patched = ar[Key];
        Assert.Equal(DType.I8, patched.DType);
        Assert.Equal("int8_tensorwise", patched.QuantInfo!.Format);
        Assert.NotNull(patched.LowRankAdjunct);
        Assert.Equal(before, patched.AsSpan<sbyte>().ToArray());
        Assert.Equal(before, int8.AsSpan<sbyte>().ToArray());
        Assert.Equal(scalesBefore, patched.QuantInfo.RowScale!.AsSpan<float>().ToArray());

        float[] x = Enumerable.Range(0, 3 * 16).Select(i => MathF.Sin(i * 0.9f)).ToArray();
        float[] expected = Expected(int8, x, 3, 0.75f);
        float[] actual = Forward(patched, x, 3);
        // The adapter runs as two small GEMMs in F32 beside the int8 one, so the sums differ from the hand product by rounding only.
        float worst = expected.Zip(actual, (e, a) => MathF.Abs(e - a)).Max();
        Assert.True(worst < 1e-4f, $"largest difference {worst}");
        // And the delta is really there: without the adapter the output is the plain int8 product.
        float[] plain = Forward(int8.WithoutLowRankAdjunct(), x, 3);
        Assert.True(expected.Zip(plain, (e, p) => MathF.Abs(e - p)).Max() > 0.05f);
    }

    [Fact]
    public void ADenseWeightIsMergedAsBefore()
    {
        Dictionary<string, Tensor> ar = new() { [Key] = Yue2TinyLora.From(new float[256], 16, 16) };

        using HartsyInference.ModelAssets.Lora.LoraStack stack = MusicLoras.Merge(Context(1f), "YuE2", ar, new Dictionary<string, Tensor>())!;

        Assert.Null(ar[Key].LowRankAdjunct);
        Assert.NotEqual(0f, ar[Key].AsSpan<float>().ToArray().Max(MathF.Abs));
    }

    [Fact]
    public void AnInt8WeightAtZeroModelStrengthIsLeftExactlyAsItWas()
    {
        Tensor int8 = Int8Weight();
        Dictionary<string, Tensor> ar = new() { [Key] = int8 };

        using HartsyInference.ModelAssets.Lora.LoraStack stack = MusicLoras.Merge(Context(0f, encoderWeight: 0f), "YuE2", ar, new Dictionary<string, Tensor>())!;

        Assert.Same(int8, ar[Key]);
        Assert.Null(int8.LowRankAdjunct);
    }

    [Fact]
    public void WideningAnInt8WeightForABackendWithoutPackedKernelsKeepsTheDelta()
    {
        Tensor int8 = Int8Weight();
        Dictionary<string, Tensor> ar = new() { [Key] = int8 };
        using HartsyInference.ModelAssets.Lora.LoraStack stack = MusicLoras.Merge(Context(0.75f), "YuE2", ar, new Dictionary<string, Tensor>())!;

        // The CPU backend has no resident int8 path, so the policy widens the weight to a dense copy; the copy must still carry the adapter.
        using QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareForBackend(ar, _cpu);

        Tensor wide = ar[Key];
        Assert.NotEqual(DType.I8, wide.DType);
        Assert.NotNull(wide.LowRankAdjunct);
        float[] x = Enumerable.Range(0, 2 * 16).Select(i => MathF.Cos(i * 0.4f)).ToArray();
        float worst = Expected(int8, x, 2, 0.75f).Zip(Forward(wide, x, 2), (e, a) => MathF.Abs(e - a)).Max();
        // Widening goes through BF16, which rounds each weight to eight bits of mantissa: the bound is that rounding times the sums' size.
        Assert.True(worst < 0.02f, $"largest difference {worst}");
    }

    [Fact]
    public void TheResidencyPlanCountsTheAdaptersFactors()
    {
        Tensor int8 = Int8Weight();
        long plain = StageResidency.WeightBytes([int8]);
        Dictionary<string, Tensor> ar = new() { [Key] = int8 };
        using HartsyInference.ModelAssets.Lora.LoraStack stack = MusicLoras.Merge(Context(1f), "YuE2", ar, new Dictionary<string, Tensor>())!;

        long patched = StageResidency.WeightBytes([ar[Key]]);

        // Two factors of rank 2 on a 16 x 16 weight, in F32.
        Assert.Equal(plain + 2 * 16 * Yue2TinyLora.Rank * 4, patched);
    }

    [Fact]
    public void AnInt8LoadThatRunsAWholeSongWithTheAdapterChangesTheSong()
    {
        Yue2Config config = TinyYue2.Config;
        float[] Song(MusicLoadContext context)
        {
            Dictionary<string, Tensor> arWeights = TinyYue2.ArWeights(config.Ar);
            arWeights[Key] = Int8Weight();
            Yue2Weights weights = new(arWeights, TinyYue2.AcousticWeights(config), TinyOobleck.Weights(DType.F32, inputChannels: config.LatentDim), TinyYue2.TokenizerJson(), []);
            using LoadScope scope = new();
            using IMusicRunner runner = Yue2MusicModel.Build(context, scope, null, weights, config, TinyOobleck.ConfigWith(4, config.LatentDim));
            MusicRequest request = new()
            {
                Prompt = "la", Genre = "pop", Yue2Cot = "off", CfgScale = 1, Seed = 5, Duration = 0.2, InferSteps = 2, Yue2MinTokens = 0,
            };
            return runner.Synthesize(_cpu, request, null, CancellationToken.None).Left;
        }

        float[] plain = Song(new MusicLoadContext { Backend = _cpu });
        float[] patched = Song(Context(1f));

        Assert.NotEmpty(plain);
        Assert.NotEqual(plain, patched);
    }
}

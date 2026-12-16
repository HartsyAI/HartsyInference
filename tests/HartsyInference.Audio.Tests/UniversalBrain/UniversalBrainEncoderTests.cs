using HartsyInference.Audio.Models.UniversalBrain;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.UniversalBrain;

/// <summary>The encoder's handling of padding, unknown positions, empty windows and channel order, on a tiny random checkpoint (no
/// model files), and the config and device checks.</summary>
[Trait("Category", "Unit")]
public sealed unsafe class UniversalBrainEncoderTests : IDisposable
{
    private static readonly UniversalBrainConfig Tiny = new()
    {
        Dim = 12, Heads = 2, Depth = 2, Registers = 2, CnnChannels = [8, 8, 8, 8], CnnGroups = 8,
    };

    private readonly Dictionary<string, Tensor> _weights = TinyCheckpoint(Tiny);
    private readonly IBackend _backend = new CpuBackend();

    public void Dispose()
    {
        foreach (Tensor t in _weights.Values)
        {
            t.Dispose();
        }
    }

    [Fact]
    public void Encode_GivesOneTokenPerChannelAndPatch_AndPadsSamplesToWholePatches()
    {
        using UniversalBrainEncoder encoder = new(Tiny, _weights);
        float[] signal = Signal(3, 250, 1);
        float[] positions = [0.01f, 0.02f, 0.03f, -0.04f, 0.05f, 0.02f, 0.07f, -0.02f, 0.06f];
        UniversalBrainOutput output = encoder.Encode(_backend, signal, 3, 250, positions);
        Assert.Equal((3, 3, 12), (output.Channels, output.Patches, output.Width));
        Assert.Equal(3 * 3 * 12, output.Tokens.Length);
        Assert.Equal(2 * 12, output.Registers.Length);
        Assert.All(output.Tokens, v => Assert.True(float.IsFinite(v)));
        Assert.Contains(output.Tokens, v => v != 0f);

        float[] explicitlyPadded = new float[3 * 300];
        for (int c = 0; c < 3; c++)
        {
            signal.AsSpan(c * 250, 250).CopyTo(explicitlyPadded.AsSpan(c * 300));
        }
        UniversalBrainOutput same = encoder.Encode(_backend, explicitlyPadded, 3, 300, positions);
        Assert.Equal(output.Tokens, same.Tokens);
    }

    [Fact]
    public void Encode_APaddingChannel_HasZeroTokens_AndTakesNoPartInTheOthers()
    {
        using UniversalBrainEncoder encoder = new(Tiny, _weights);
        float[] three = Signal(3, 200, 2);
        float[] positions3 = [0.01f, 0.02f, 0.03f, -0.04f, 0.05f, 0.02f, 0.07f, -0.02f, 0.06f];
        UniversalBrainOutput without = encoder.Encode(_backend, three, 3, 200, positions3);

        float[] four = new float[4 * 200];
        three.CopyTo(four, 0);
        Signal(1, 200, 9).CopyTo(four, 3 * 200);
        float[] positions4 = [.. positions3, -0.1f, -0.1f, -0.1f];
        UniversalBrainOutput with = encoder.Encode(_backend, four, 4, 200, positions4);

        Assert.Equal(without.Tokens, with.Tokens[..without.Tokens.Length]);
        Assert.Equal(without.Registers, with.Registers);
        Assert.All(with.Tokens[without.Tokens.Length..], v => Assert.Equal(0f, v));
    }

    [Fact]
    public void Encode_AChannelAtTheOrigin_TakesTheLearnedUnknownEmbedding()
    {
        using UniversalBrainEncoder encoder = new(Tiny, _weights);
        float[] signal = Signal(1, 100, 3);
        UniversalBrainOutput atOrigin = encoder.Encode(_backend, signal, 1, 100, [0f, 0f, 0f]);
        UniversalBrainOutput nearOrigin = encoder.Encode(_backend, signal, 1, 100, [1e-7f, 0f, 0f]);
        Assert.NotEqual(atOrigin.Tokens, nearOrigin.Tokens);

        Dictionary<string, float[]> stages = [];
        encoder.Encode(_backend, signal, 1, 100, [0f, 0f, 0f], (name, values) => stages[name] = values.ToArray());
        float[] unknown = new ReadOnlySpan<float>((void*)_weights["tokenizers.eeg.encoder_pos_embeds.space.unknown"].DataPointer, 12).ToArray();
        for (int i = 0; i < 12; i++)
        {
            Assert.Equal(stages["cnn"][i] + unknown[i], stages["space"][i], 5);
        }
    }

    [Fact]
    public void Encode_ChannelOrderIsNotPartOfTheResult()
    {
        using UniversalBrainEncoder encoder = new(Tiny, _weights);
        float[] a = Signal(1, 200, 4), b = Signal(1, 200, 5);
        float[] ab = [.. a, .. b], ba = [.. b, .. a];
        float[] posAb = [0.01f, 0.02f, 0.03f, -0.04f, 0.05f, 0.02f], posBa = [-0.04f, 0.05f, 0.02f, 0.01f, 0.02f, 0.03f];
        UniversalBrainOutput first = encoder.Encode(_backend, ab, 2, 200, posAb);
        UniversalBrainOutput second = encoder.Encode(_backend, ba, 2, 200, posBa);
        for (int p = 0; p < 2; p++)
        {
            Assert.True(MaxAbsDiff(first.Token(0, p), second.Token(1, p)) < 1e-5);
            Assert.True(MaxAbsDiff(first.Token(1, p), second.Token(0, p)) < 1e-5);
        }
        Assert.True(MaxAbsDiff(first.Registers, second.Registers) < 1e-5);
    }

    [Fact]
    public void Encode_AWindowOfZeros_HasNoTokens_AndWrongShapesAreRefused()
    {
        using UniversalBrainEncoder encoder = new(Tiny, _weights);
        UniversalBrainOutput empty = encoder.Encode(_backend, new float[2 * 100], 2, 100, [0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f]);
        Assert.All(empty.Tokens, v => Assert.Equal(0f, v));
        Assert.All(empty.Registers, v => Assert.Equal(0f, v));
        Assert.Throws<ArgumentException>(() => encoder.Encode(_backend, new float[199], 2, 100, new float[6]));
        Assert.Throws<ArgumentException>(() => encoder.Encode(_backend, new float[200], 2, 100, new float[5]));
        Assert.Throws<ArgumentException>(() => encoder.Encode(_backend, new float[100 * 4097], 1, 100 * 4097, new float[3]));
    }

    [Fact]
    public void Constructor_NamesAMissingTensor()
    {
        Dictionary<string, Tensor> broken = new(_weights);
        broken.Remove("register_tokens");
        KeyNotFoundException error = Assert.Throws<KeyNotFoundException>(() => new UniversalBrainEncoder(Tiny, broken));
        Assert.Contains("register_tokens", error.Message);
    }

    [Theory]
    [InlineData("meg")]
    [InlineData("iEEG")]
    [InlineData("fmri")]
    [InlineData("fNIRS")]
    public void Devices_RefuseEveryOtherDeviceByName(string device)
    {
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => UniversalBrainDevices.RequireEeg(device));
        Assert.Contains(device.ToUpperInvariant(), error.Message);
        Assert.Contains("only EEG", error.Message);
    }

    [Fact]
    public void Devices_AcceptEeg_AndRejectAnUnknownName()
    {
        UniversalBrainDevices.RequireEeg(" EEG ");
        Assert.Throws<ArgumentException>(() => UniversalBrainDevices.RequireEeg("ecg"));
    }

    [Fact]
    public void Config_ReadsTheReleaseJson_AndRefusesWhatThePortDoesNotBuild()
    {
        string json = ReleaseConfigJson("false", "none", "center");
        UniversalBrainConfig read = UniversalBrainConfig.FromJson(json);
        Assert.Equal(UniversalBrainConfig.Base.Dim, read.Dim);
        Assert.Equal(UniversalBrainConfig.Base.PatchSamples, read.PatchSamples);
        Assert.Equal(2048, read.FeedForwardDim);
        Assert.Equal(2.0, read.TokenRateHz);
        Assert.Equal(0.2475, read.TokenCentreOffsetSeconds, 12);
        Assert.Throws<InvalidDataException>(() => UniversalBrainConfig.FromJson(ReleaseConfigJson("true", "none", "center")));
        Assert.Throws<InvalidDataException>(() => UniversalBrainConfig.FromJson(ReleaseConfigJson("false", "rotary", "center")));
        Assert.Throws<InvalidDataException>(() => UniversalBrainConfig.FromJson(ReleaseConfigJson("false", "none", "start")));
    }

    private static string ReleaseConfigJson(string causal, string posEmbed, string tokenTime) => $$$"""
        {"brain_model_config": {"encoder_dim": 768, "n_register_tokens": 4,
          "encoder": {"name": "TitanTransformer", "heads": 12, "depth": 12, "causal": {{{causal}}}, "pos_embed": "{{{posEmbed}}}"},
          "tokenizers": {"eeg": {"extractor": {"frequency": 200.0},
            "patchifiers": {
              "space": {"pos_embed": {"name": "ChannelPositionEmbeddings", "coordinate_scale": 5.0, "unknown_position": true}},
              "time": {"patch_size": 100, "pos_embed": {"name": "TimeInSeconds", "max_seq_len": 4096, "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "{{{tokenTime}}}"}
              }
            },
            "input_proj": {"name": "ConvStackPatchCnn", "channels": [128, 128, 128, 128], "kernel_sizes": [9, 7, 3, 3], "strides": [5, 4, 2, 2], "paddings": [4, 3, 1, 1], "groups": 8}
          }
        }
        }
        }
        """;

    private static double MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        double worst = 0;
        for (int i = 0; i < a.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(a[i] - b[i]));
        }
        return worst;
    }

    private static float[] Signal(int channels, int samples, int seed)
    {
        Random random = new(seed);
        float[] values = new float[channels * samples];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (float)((random.NextDouble() - 0.5) * 4);
        }
        return values;
    }

    private static Dictionary<string, Tensor> TinyCheckpoint(UniversalBrainConfig c)
    {
        Random random = new(11);
        Dictionary<string, Tensor> w = [];
        void Add(string key, double scale, double offset, params long[] shape)
        {
            Tensor t = new(new TensorShape(shape), DType.F32);
            Span<float> span = new((void*)t.DataPointer, (int)t.ElementCount);
            for (int i = 0; i < span.Length; i++)
            {
                span[i] = (float)(offset + ((random.NextDouble() - 0.5) * 2 * scale));
            }
            w[key] = t;
        }

        int dim = c.Dim, ffn = c.FeedForwardDim;
        for (int i = 0; i < c.Depth; i++)
        {
            string p = $"encoder.layers.{i}";
            Add($"{p}.attention_norm.weight", 0.1, 1, dim);
            Add($"{p}.ffn_norm.weight", 0.1, 1, dim);
            foreach (string name in new[] { "wq", "wk", "wv", "wo" })
            {
                Add($"{p}.attention.{name}.weight", 0.3, 0, dim, dim);
            }
            Add($"{p}.feed_forward.w1.weight", 0.2, 0, ffn, dim);
            Add($"{p}.feed_forward.w3.weight", 0.2, 0, ffn, dim);
            Add($"{p}.feed_forward.w2.weight", 0.2, 0, dim, ffn);
        }
        Add("encoder.norm.weight", 0.1, 1, dim);
        Add("register_tokens", 0.5, 0, c.Registers, dim);
        const string t = "tokenizers.eeg";
        Add($"{t}.encoder_modality_embed", 0.1, 0, dim);
        Add($"{t}.encoder_pos_embeds.space.frequencies", 4, 5, (dim + 5) / 6);
        Add($"{t}.encoder_pos_embeds.space.unknown", 0.5, 0, dim);
        Add($"{t}.encoder_pos_embeds.time.omega", 3, 3, dim / 2);
        int width = 1, length = c.PatchSamples;
        for (int i = 0; i < c.CnnChannels.Count; i++)
        {
            int channels = c.CnnChannels[i];
            Add($"{t}.input_proj.module.layers.{3 * i}.weight", 0.3, 0, channels, width, c.CnnKernels[i]);
            Add($"{t}.input_proj.module.layers.{3 * i}.bias", 0.1, 0, channels);
            Add($"{t}.input_proj.module.layers.{(3 * i) + 1}.weight", 0.1, 1, channels);
            Add($"{t}.input_proj.module.layers.{(3 * i) + 1}.bias", 0.1, 0, channels);
            length = ((length + (2 * c.CnnPaddings[i]) - c.CnnKernels[i]) / c.CnnStrides[i]) + 1;
            width = channels;
        }
        Add($"{t}.input_proj.module.proj.weight", 0.2, 0, dim, width * length);
        Add($"{t}.input_proj.module.proj.bias", 0.1, 0, dim);
        return w;
    }
}

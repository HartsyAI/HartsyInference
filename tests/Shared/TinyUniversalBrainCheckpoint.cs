using System.Globalization;
using HartsyInference.Audio.Models.UniversalBrain;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Tests.Shared;

/// <summary>A tiny random Universal Brain checkpoint (12 wide, 2 blocks) in the release's tensor names and config layout, so tests of the encoder,
/// the pipeline, the service, the CLI and the API run without the 0.5 GB release. Test support only.</summary>
internal static unsafe class TinyUniversalBrainCheckpoint
{
    /// <summary>The tiny model's configuration.</summary>
    public static readonly UniversalBrainConfig Config = new()
    {
        Dim = 12, Heads = 2, Depth = 2, Registers = 2, CnnChannels = [8, 8, 8, 8], CnnGroups = 8,
    };

    /// <summary>Writes <c>model.safetensors</c> and <c>config.json</c> of <see cref="Config"/> into <paramref name="folder"/>.</summary>
    public static void Write(string folder)
    {
        Directory.CreateDirectory(folder);
        Dictionary<string, Tensor> tensors = Tensors(Config);
        try
        {
            SafeTensorsWriter.Save(Path.Combine(folder, "model.safetensors"), tensors);
        }
        finally
        {
            foreach (Tensor t in tensors.Values)
            {
                t.Dispose();
            }
        }
        File.WriteAllText(Path.Combine(folder, "config.json"), ConfigJson(Config));
    }

    /// <summary>The release's <c>config.json</c> layout for <paramref name="c"/>.</summary>
    public static string ConfigJson(UniversalBrainConfig c)
    {
        string channels = string.Join(", ", c.CnnChannels.Select(v => v.ToString(CultureInfo.InvariantCulture)));
        string kernels = string.Join(", ", c.CnnKernels.Select(v => v.ToString(CultureInfo.InvariantCulture)));
        string strides = string.Join(", ", c.CnnStrides.Select(v => v.ToString(CultureInfo.InvariantCulture)));
        string paddings = string.Join(", ", c.CnnPaddings.Select(v => v.ToString(CultureInfo.InvariantCulture)));
        return $$$"""
            {"brain_model_config": {"encoder_dim": {{{c.Dim}}}, "n_register_tokens": {{{c.Registers}}},
              "encoder": {"name": "TitanTransformer", "heads": {{{c.Heads}}}, "depth": {{{c.Depth}}}, "causal": false, "pos_embed": "none"},
              "tokenizers": {"eeg": {"extractor": {"frequency": 200.0},
                "patchifiers": {
                  "space": {"pos_embed": {"name": "ChannelPositionEmbeddings", "coordinate_scale": 5.0, "unknown_position": true}},
                  "time": {"patch_size": 100, "pos_embed": {"name": "TimeInSeconds", "max_seq_len": 4096, "start_seconds": 0.0, "base": 640.0, "max_frequency": 10.0, "token_time": "center"}
                  }
                },
                "input_proj": {"name": "ConvStackPatchCnn", "channels": [{{{channels}}}], "kernel_sizes": [{{{kernels}}}], "strides": [{{{strides}}}], "paddings": [{{{paddings}}}], "groups": {{{c.CnnGroups}}}}
              }
            }
            }
            }
            """;
    }

    /// <summary>The checkpoint's tensors for <paramref name="c"/>; the caller disposes them.</summary>
    public static Dictionary<string, Tensor> Tensors(UniversalBrainConfig c)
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

using System.Text.Json;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Models.Whisper;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Audio.Tests.MagentaRt;

/// <summary>The tiny depthformer of <c>Fixtures/Magenta/depthformer_tiny.*</c>, made by <c>tools/magenta/dump_depthformer_tiny.py</c>
/// from upstream's JAX code: its configuration, its BF16-valued weights, and upstream's teacher-forced float32 run.</summary>
internal sealed class MagentaTinyDepthformer : IDisposable
{
    private readonly SafeTensorsLoader _weights = new();
    private readonly SafeTensorsLoader _reference = new();
    private readonly List<Tensor> _widened = [];

    public MagentaTinyDepthformer()
    {
        string directory = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Magenta");
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "depthformer_tiny.json")));
        JsonElement root = meta.RootElement;
        JsonElement style = root.GetProperty("musiccoca");
        JsonElement audio = root.GetProperty("input_audio");
        JsonElement output = root.GetProperty("output");
        JsonElement horizons = root.GetProperty("horizons");
        int audioVocab = audio.GetProperty("codebook_size").GetInt32() + 7;
        int audioLevels = audio.GetProperty("rvq_truncation_level").GetInt32();
        Config = new MagentaDepthformerConfig
        {
            Encoder = Spec(root.GetProperty("encoder")),
            Temporal = Spec(root.GetProperty("temporal")),
            Depth = Spec(root.GetProperty("depth")),
            EncoderPast = horizons[0].GetInt32(),
            TemporalPast = horizons[1].GetInt32(),
            CrossPast = horizons[2].GetInt32(),
            StyleLevels = style.GetProperty("rvq_truncation_level").GetInt32(),
            StyleTableLevels = style.GetProperty("rvq_levels").GetInt32(),
            StyleVocab = style.GetProperty("codebook_size").GetInt32() + 7,
            StyleEmbedding = style.GetProperty("embedding_size").GetInt32(),
            // Input audio levels, then role and the three guidance channels as in the real model.
            RegularVocab = [.. Enumerable.Repeat(audioVocab, audioLevels), 14, 32, 27, 32],
            AudioInputLevels = audioLevels,
            Codebooks = output.GetProperty("rvq_truncation_level").GetInt32(),
            CodebookSize = output.GetProperty("codebook_size").GetInt32(),
        };
        Steps = root.GetProperty("steps").GetInt32();
        WeightsPath = Path.Combine(directory, "depthformer_tiny.safetensors");
        _weights.Load(WeightsPath);
        _reference.Load(Path.Combine(directory, "depthformer_tiny_reference.safetensors"));
        Frames = Ints("frames");
        Forced = Ints("forced");
        TemporalInputs = Floats("temporal_inputs");
        TemporalOutputs = Floats("temporal_outputs");
        DepthLogits = Floats("depth_logits");
    }

    public MagentaDepthformerConfig Config { get; }

    /// <summary>The weights file, for <see cref="MagentaDepthformer.Open"/>.</summary>
    public string WeightsPath { get; }

    public int Steps { get; }

    /// <summary>Encoder input ids per step, <c>[steps, channels]</c>.</summary>
    public int[] Frames { get; }

    /// <summary>The output ids forced at each step, <c>[steps, codebooks]</c>.</summary>
    public int[] Forced { get; }

    public float[] TemporalInputs { get; }

    public float[] TemporalOutputs { get; }

    /// <summary>Upstream's uncapped depth logits, <c>[steps, codebooks, outputVocab]</c>.</summary>
    public float[] DepthLogits { get; }

    /// <summary>The model on the stored BF16 weights, or on the weights widened to F32 first.</summary>
    public MagentaDepthformer Model(bool widen) => MagentaDepthformer.FromTensors(Config, name =>
    {
        Tensor stored = _weights.GetTensor(name);
        if (!widen) return stored;
        Tensor wide = WhisperOps.EnsureF32(stored);
        _widened.Add(wide);
        return wide;
    });

    public void Dispose()
    {
        foreach (Tensor t in _widened) t.Dispose();
        _weights.Dispose();
        _reference.Dispose();
    }

    private static MagentaStackSpec Spec(JsonElement e) => new(e.GetProperty("num_layers").GetInt32(),
        e.GetProperty("model_dims").GetInt32(), e.GetProperty("hidden_dims").GetInt32(), e.GetProperty("num_heads").GetInt32(),
        e.GetProperty("dim_per_head").GetInt32());

    private int[] Ints(string name) => _reference.GetTensor(name).AsReadOnlySpan<int>().ToArray();

    private float[] Floats(string name) => _reference.GetTensor(name).AsReadOnlySpan<float>().ToArray();
}

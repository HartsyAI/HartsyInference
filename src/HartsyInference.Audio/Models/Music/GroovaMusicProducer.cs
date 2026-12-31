using HartsyInference.Audio.Models.LanguageModels.Qwen2;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Audio.Models.Music;

/// <summary>GroovaMusic Producer's paired Qwen stacks. Each language step predicts four stereo codec frames.</summary>
public sealed class GroovaMusicProducer : IDisposable
{
    private readonly TransformerConfig _config;
    private readonly int _residualLayers;
    private int Hidden => _config.HiddenSize;
    private const int FramesPerPatch = 4;
    private const int HistoryFrames = 16;
    private const int Features = 64;
    private const int MaxPositions = 9000;

    private static readonly TransformerConfig Base = Qwen2Model.ToTransformerConfig(new Qwen2Config
    {
        HiddenSize = 1536, NumHiddenLayers = 28, NumAttentionHeads = 12, NumKeyValueHeads = 2,
        IntermediateSize = 8960, VocabSize = 151936, MaxPositionEmbeddings = 131072,
    });

    private readonly GenericTransformer _main;
    private readonly GenericTransformer _residual;
    private readonly IReadOnlyDictionary<string, Tensor> _weights;
    private readonly Lazy<Dictionary<string, Tensor>> _packed;
    private readonly float[] _historyMean;
    private readonly float[] _historyStd;

    /// <summary>Loads the two transformer bodies and borrows the projection and acoustic weights.</summary>
    public GroovaMusicProducer(IReadOnlyDictionary<string, Tensor> weights, float[] historyMean, float[] historyStd)
        : this(weights, historyMean, historyStd, Base, 8)
    {
    }

    internal GroovaMusicProducer(IReadOnlyDictionary<string, Tensor> weights, float[] historyMean, float[] historyStd,
        TransformerConfig config, int residualLayers)
    {
        _config = config;
        _residualLayers = residualLayers;
        _weights = weights;
        _packed = new(PackDecoder);
        _historyMean = historyMean;
        _historyStd = historyStd;
        _main = GenericTransformer.LoadOwnedHeadless(config, weights, "base_lm._model", includeEmbedding: true);
        try
        {
            _residual = GenericTransformer.LoadOwnedHeadless(
                config with { NumLayers = residualLayers, NoRopeOnGlobalLayers = true },
                weights, "residual_lm._model", includeEmbedding: false);
        }
        catch
        {
            _main.Dispose();
            throw;
        }
    }

    /// <summary>Optional weights from the following decode stage, evicted first under memory pressure.</summary>
    internal IEnumerable<Tensor> VocoderWeights { get; init; } = [];

    /// <summary>Computes the number of complete patches needed for a duration, reserving space for the prefix.</summary>
    internal static int PatchCount(int prefix, double seconds)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(prefix);
        if (!double.IsFinite(seconds) || seconds <= 0 || seconds > (MaxPositions - prefix) * FramesPerPatch / 25d)
        {
            throw new ArgumentOutOfRangeException(nameof(seconds), "GroovaMusic needs a positive duration within its 9000-position prompt and audio budget.");
        }
        return (int)Math.Ceiling(seconds * 25 / FramesPerPatch);
    }

    /// <summary>Returns time-major 25 Hz latents, ending on the stop head or the requested duration.</summary>
    public Tensor Generate(IBackend backend, int[] prefix, double seconds, int steps, float guidance,
        int seed, Action<int, int>? progress, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        // CFG-Zero* skips the first interval, so one step would return the initial noise.
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 2);
        int patches = PatchCount(prefix.Length, seconds);
        int capacity = prefix.Length + patches;
        bool half = backend.Device.IsCuda && EngineKnobs.DitF16.Value && !EngineKnobs.HighPrecisionGemm.Value;
        using GroovaMusicAcoustics acoustic = new(backend, DecoderWeights(half), _historyMean, _historyStd);
        acoustic.Prepare(VocoderWeights, _residual.EnumerateWeights().Concat(_main.EnumerateWeights()));
        using IKvCache mainCache = KvCaches.ForDecode(_config.NumLayers, _config.NumKvHeads, _config.HeadDim, capacity);
        using IKvCache residualCache = KvCaches.ForDecode(_residualLayers, _config.NumKvHeads, _config.HeadDim, capacity);
        using Tensor hidden = new(new TensorShape(1, Hidden), DType.F32);
        using Tensor residual = new(new TensorShape(1, Hidden), DType.F32);
        using (Tensor text = _main.Forward(backend, prefix, 0, mainCache, cancel))
        using (Tensor silence = new(new TensorShape(prefix.Length, Hidden), DType.F32))
        {
            silence.AsSpan<float>().Clear();
            backend.SliceRows(hidden, text, prefix.Length - 1);
            ResidualStep(backend, text, silence, prefix.Length, 0, residualCache, residual, cancel);
        }

        Random random = new(seed);
        using Tensor padded = new(new TensorShape(HistoryFrames + patches * FramesPerPatch, Features), DType.F32);
        padded.AsSpan<float>()[..(HistoryFrames * Features)].Clear();
        using Tensor history = new(new TensorShape(HistoryFrames, Features), DType.F32);
        int frames = 0;
        for (int i = 0; i < patches; i++)
        {
            cancel.ThrowIfCancellationRequested();
            backend.SliceRows(history, padded, frames);
            using Tensor patch = acoustic.GeneratePatch(hidden, residual, history, Math.Min(i, 4), steps, guidance, random, cancel);
            backend.ScatterRowsGeneric(padded, patch, HistoryFrames + frames);
            frames += FramesPerPatch;
            progress?.Invoke(i + 1, patches);
            if (i + 1 == patches || (i > 10 && acoustic.ShouldStop(hidden)))
            {
                break;
            }

            int position = prefix.Length + i;
            using Tensor encoded = acoustic.Encode(patch, cancel);
            using Tensor embedding = encoded.Reshape(new TensorShape(1, 1, Hidden));
            using Tensor next = _main.ForwardEmbeds(backend, embedding, 1, position, mainCache, cancel: cancel);
            using Tensor row = next.Reshape(new TensorShape(1, Hidden));
            using Tensor quantized = acoustic.Quantize(row);
            backend.SliceRows(hidden, quantized, 0);
            ResidualStep(backend, hidden, encoded, 1, position, residualCache, residual, cancel);
        }

        Tensor latents = new(new TensorShape(frames, Features), DType.F32);
        try
        {
            backend.SliceRows(latents, padded, HistoryFrames);
            return latents;
        }
        catch
        {
            latents.Dispose();
            throw;
        }
    }

    private void ResidualStep(IBackend backend, Tensor state, Tensor features, int length, int position,
        IKvCache cache, Tensor destination, CancellationToken cancel)
    {
        using Tensor rows = state.Reshape(new TensorShape(length, Hidden));
        using Tensor joined = new(new TensorShape(length, 2 * Hidden), DType.F32);
        backend.Concat(joined, [rows, features], 1);
        using Tensor fused = new(new TensorShape(length, Hidden), DType.F32);
        backend.Linear(fused, joined, _weights["fusion_concat_proj.weight"], _weights["fusion_concat_proj.bias"]);
        using Tensor inputs = fused.Reshape(new TensorShape(1, length, Hidden));
        using Tensor output = _residual.ForwardEmbeds(backend, inputs, length, position, cache, cancel: cancel);
        backend.SliceRows(destination, output, length - 1);
    }

    internal IReadOnlyDictionary<string, Tensor> DecoderWeights(bool half) => half ? _packed.Value : _weights;

    // Only the repeated flow decoder runs in half precision. Keep the borrowed weights for reference requests.
    private Dictionary<string, Tensor> PackDecoder()
    {
        Dictionary<string, Tensor> packed = new(_weights);
        try
        {
            for (int i = 0; i < 16; i++)
            {
                string layer = $"feat_decoder.estimator.decoder.layers.{i}.";
                string attention = layer + "self_attn.";
                string mlp = layer + "mlp.";
                Fuse(attention, "qkv", "weight", "q", "k", "v");
                if (_weights.ContainsKey(attention + "q_proj.bias"))
                    Fuse(attention, "qkv", "bias", "q", "k", "v");
                Fuse(mlp, "gate_up", "weight", "gate", "up");
                Cast(attention + "o_proj.weight");
                Cast(mlp + "down_proj.weight");
            }
            return packed;
        }
        catch
        {
            DisposePacked(packed);
            throw;
        }

        void Cast(string key)
        {
            Tensor source = packed[key];
            if (source.DType == DType.F16) return;
            packed[key] = source.CastTo(DType.F16);
            if (!_weights.ContainsKey(key)) source.Dispose();
        }

        void Fuse(string prefix, string output, string suffix, params string[] inputs)
        {
            string[] keys = inputs.Select(name => prefix + name + "_proj." + suffix).ToArray();
            string key = prefix + output + "_proj." + suffix;
            packed[key] = ProjectionOps.ConcatRows(keys.Select(name => _weights[name]).ToArray());
            if (suffix == "weight") Cast(key);
            foreach (string name in keys) packed.Remove(name);
        }
    }

    private void DisposePacked(Dictionary<string, Tensor> packed)
    {
        foreach ((string name, Tensor tensor) in packed)
            if (!ReferenceEquals(tensor, _weights.GetValueOrDefault(name))) tensor.Dispose();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_packed.IsValueCreated) DisposePacked(_packed.Value);
        _residual.Dispose();
        _main.Dispose();
    }
}

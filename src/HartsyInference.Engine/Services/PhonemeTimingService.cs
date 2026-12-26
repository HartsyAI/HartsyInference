using System.Security.Cryptography;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.PyTorch;

namespace HartsyInference.Engine.Services;

/// <summary>A greedy CTC phoneme event. The sample index locates the center of the first winning frame
/// in a run at 16 kHz. The score is the winning probability on that frame, not a duration or word boundary.</summary>
public readonly record struct PhonemePeak(string Symbol, int CenterSample, float Probability);

/// <summary>Offline phoneme timing for mono speech with the original facebook/wav2vec2-lv-60-espeak-cv-ft
/// checkpoint (revision ae45363b). The caller owns the backend and reserves it for this service until disposal.</summary>
public sealed class PhonemeTimingService : IDisposable
{
    private const string ModelHash = "3173BDE9E9CE490FA0F989E413C42F25BC1820C020ADC1E6B9B87025B3CFCC5E";
    private const string VocabHash = "D732AB2456C0C017930001DC9AF0B41B3B93D25B2EB9740BF9D925508D7D87D0";
    private const int Window = 400;
    private const int Stride = 320;

    private readonly object _gate = new();
    private readonly IBackend _backend;
    private readonly PytorchPickleLoader _loader = new();
    private readonly Wav2Vec2Encoder _encoder = new(Wav2Vec2EncoderConfig.Large with
    {
        ExactGelu = true,
        BiasedNormalizeVariance = true,
    });
    private readonly string[] _vocabulary;
    private readonly Tensor _weight;
    private readonly Tensor _bias;
    private readonly Tensor[] _staged = [];
    private readonly Tensor[] _owned = [];
    private bool _disposed;

    /// <summary>Load <c>pytorch_model.bin</c> and <c>vocab.json</c> from the local snapshot.
    /// Verify the exact trained tensors and label order before staging the encoder.</summary>
    public PhonemeTimingService(IBackend backend, string directory)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        _backend = backend;
        try
        {
            using FileStream vocabulary = OpenPinned(directory, "vocab.json", VocabHash);
            Dictionary<string, int> ids = JsonSerializer.Deserialize<Dictionary<string, int>>(vocabulary)
                ?? throw new InvalidDataException("The phoneme vocabulary is empty.");
            _vocabulary = ids.OrderBy(pair => pair.Value).Select(pair => pair.Key).ToArray();
            using FileStream model = OpenPinned(directory, "pytorch_model.bin", ModelHash);
            _loader.Load(model.Name);
            Dictionary<string, Tensor> all = _loader.GetAllTensors();
            const string prefix = "wav2vec2.";
            _encoder.LoadWeights(all.Where(pair => pair.Key.StartsWith(prefix, StringComparison.Ordinal))
                .ToDictionary(pair => pair.Key[prefix.Length..], pair => pair.Value, StringComparer.Ordinal));
            _weight = all["lm_head.weight"];
            _bias = all["lm_head.bias"];
            _staged = [.. _encoder.EnumerateWeights(), _weight, _bias];
            _owned = [.. _staged.Except<Tensor>(all.Values, ReferenceEqualityComparer.Instance)];
            _backend.PreloadWeights(_staged);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Estimate phoneme peaks on a complete 25 ms to 15 second utterance. Samples are normalized
    /// mono PCM at 16 kHz. Audio on either side of a peak can influence the prediction.</summary>
    public PhonemePeak[] Estimate(ReadOnlySpan<float> samples)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Validate(samples);
            using Tensor features = _encoder.EncodeFinal(_backend, samples);
            using Tensor logits = new(new TensorShape(features.Shape[0], _vocabulary.Length), DType.F32);
            _backend.Linear(logits, features, _weight, _bias);
            _backend.Sync();
            return Collapse(logits.AsSpan<float>(), _vocabulary);
        }
    }

    internal static void Validate(ReadOnlySpan<float> samples)
    {
        if (samples.Length < Window || samples.Length > 15 * 16000)
            throw new ArgumentOutOfRangeException(nameof(samples), "Expected 400 to 240000 samples at 16 kHz.");
        foreach (float value in samples)
            if (!float.IsFinite(value) || value is < -1 or > 1)
                throw new ArgumentException("Expected finite normalized PCM samples.", nameof(samples));
    }

    internal static PhonemePeak[] Collapse(Span<float> logits, string[] vocabulary)
    {
        List<PhonemePeak> result = [];
        int previous = 0;
        for (int offset = 0, center = Window / 2; offset < logits.Length; offset += vocabulary.Length, center += Stride)
        {
            Span<float> row = logits.Slice(offset, vocabulary.Length);
            int best = 0;
            for (int i = 0; i < row.Length; i++)
            {
                if (!float.IsFinite(row[i])) throw new InvalidOperationException("Nonfinite phoneme logits.");
                if (row[i] > row[best]) best = i;
            }
            // Blank (0) separates repeated phones. Start, end and unknown (1..3) are not phonemes.
            if (best > 3 && best != previous)
            {
                LogSumExp.LogSoftmaxInPlace(row);
                result.Add(new PhonemePeak(vocabulary[best], center, MathF.Exp(row[best])));
            }
            previous = best;
        }
        return [.. result];
    }

    private static FileStream OpenPinned(string directory, string name, string expected)
    {
        FileStream stream = File.OpenRead(Path.Combine(directory, name));
        try
        {
            if (Convert.ToHexString(SHA256.HashData(stream)) != expected)
                throw new InvalidDataException($"Expected {name} from facebook/wav2vec2-lv-60-espeak-cv-ft at ae45363b.");
            stream.Position = 0;
            return stream;
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    /// <summary>Release this model's device weights and local checkpoint.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            try
            {
                if (_staged.Length != 0) _backend.FreeWeights(_staged);
            }
            finally
            {
                foreach (Tensor tensor in _owned) tensor.Dispose();
                _loader.Dispose();
            }
        }
    }
}

using HartsyInference.Core.Backends;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.MusicCoca;

/// <summary>MusicCoCa's text path as <c>magenta_rt/musiccoca.py</c> runs it: tokenize, encode, optionally map to audio
/// space with seeded NumPy noise, L2-normalize, and quantize to 12 style tokens. Loads the four files under
/// <c>resources/musiccoca</c> of google/magenta-realtime-3.</summary>
public sealed class MusicCocaTextModel : IDisposable
{
    /// <summary>The embedding width.</summary>
    public const int Width = 768;

    private readonly MusicCocaTokenizer _tokenizer;
    private readonly MusicCocaTextEncoder _encoder;
    private readonly MusicCocaMapper _mapper;
    private readonly MusicCocaQuantizer _quantizer;

    /// <summary>Opens the text encoder, mapper and quantizer graphs and the SentencePiece model in
    /// <paramref name="musicCocaDirectory"/>.</summary>
    public MusicCocaTextModel(string musicCocaDirectory)
    {
        ArgumentException.ThrowIfNullOrEmpty(musicCocaDirectory);
        _tokenizer = new MusicCocaTokenizer(Path.Combine(musicCocaDirectory, "spm.model"));
        _encoder = new MusicCocaTextEncoder(Path.Combine(musicCocaDirectory, "text_encoder.tflite"));
        try
        {
            _mapper = new MusicCocaMapper(Path.Combine(musicCocaDirectory, "mapper.tflite"));
            try
            {
                string quantizer = Path.Combine(musicCocaDirectory, "pretrained_vector_quantizer.tflite");
                _quantizer = new MusicCocaQuantizer(quantizer);
            }
            catch
            {
                _mapper.Dispose();
                throw;
            }
        }
        catch
        {
            _encoder.Dispose();
            throw;
        }
    }

    /// <summary>Every weight the backend reads across the text tower, mapper and quantizer; each is a borrowed view
    /// built once at load, so a backend that keeps weights resident uploads each one once.</summary>
    public IEnumerable<Tensor> EnumerateWeights() =>
        _encoder.EnumerateWeights().Concat(_mapper.EnumerateWeights()).Concat(_quantizer.EnumerateWeights());

    /// <summary>The ids the text graph reads: the start id and the lowercased prompt's pieces.</summary>
    public int[] Tokenize(string prompt) => _tokenizer.Encode(prompt);

    /// <summary>The raw (unnormalized) text tower output.</summary>
    public float[] EncodeRaw(IBackend backend, string prompt) => _encoder.Encode(backend, _tokenizer.Encode(prompt));

    /// <summary>The raw text tower output for ids already tokenized (start id first, at most 128).</summary>
    public float[] EncodeIds(IBackend backend, ReadOnlySpan<int> ids) => _encoder.Encode(backend, ids);

    /// <summary>The unit-length style embedding of <paramref name="prompt"/>. With <paramref name="mapperSeed"/> the
    /// raw embedding first goes through the mapper with <c>np.random.RandomState(seed).randn(768)</c> as its noise, as
    /// upstream's <c>embed(..., use_mapper=True, mapper_seed=seed)</c>.</summary>
    public float[] Embed(IBackend backend, string prompt, int? mapperSeed = null)
    {
        float[] embedding = EncodeRaw(backend, prompt);
        if (mapperSeed is int seed)
        {
            embedding = _mapper.Map(backend, embedding, MapperNoise(seed));
        }
        Normalize(embedding);
        return embedding;
    }

    /// <summary>Maps a raw text embedding to audio space with the given noise; the result is unnormalized.</summary>
    public float[] Map(IBackend backend, ReadOnlySpan<float> rawEmbedding, ReadOnlySpan<float> noise) =>
        _mapper.Map(backend, rawEmbedding, noise);

    /// <summary>The 12 style tokens of an embedding; the embedding is L2-normalized first, as upstream's
    /// <c>tokenize</c>.</summary>
    public int[] Tokenize(IBackend backend, ReadOnlySpan<float> embedding)
    {
        float[] unit = embedding.ToArray();
        Normalize(unit);
        return _quantizer.Tokenize(backend, unit);
    }

    /// <summary>The mapper noise upstream draws for <paramref name="seed"/>: NumPy legacy normals cast to
    /// float32.</summary>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="seed"/> is negative: NumPy's <c>RandomState</c> raises for it, and a cast would
    /// silently turn it into a large seed.</exception>
    public static float[] MapperNoise(int seed)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(seed);
        float[] noise = new float[Width];
        new NumpyRandomState((uint)seed).FillStandardNormal(noise);
        return noise;
    }

    /// <summary>Scales <paramref name="values"/> to unit L2 length in place; a zero vector is left as it is, as
    /// upstream's <c>_l2_normalize</c>.</summary>
    public static void Normalize(Span<float> values)
    {
        float sum = 0f;
        foreach (float v in values)
        {
            sum += v * v;
        }
        if (sum <= 0f)
        {
            return;
        }
        float scale = 1f / MathF.Sqrt(sum);
        for (int i = 0; i < values.Length; i++)
        {
            values[i] *= scale;
        }
    }

    public void Dispose()
    {
        _quantizer.Dispose();
        _mapper.Dispose();
        _encoder.Dispose();
    }
}

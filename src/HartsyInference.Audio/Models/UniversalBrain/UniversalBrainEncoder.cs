using HartsyInference.Audio.Dsp.Positional;
using HartsyInference.Audio.Layers;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.UniversalBrain;

/// <summary>The Universal Brain base encoder on EEG: one 768-wide token per channel and 0.5 s time patch, and four register tokens.
/// A research encoder for neuroscience work, not a medical device and not for diagnosis; the weights are CC-BY-NC-4.0.</summary>
/// <remarks><para>A window is channels × samples at <see cref="UniversalBrainConfig.SampleRateHz"/>, already filtered, resampled and
/// scaled (see <c>RecordingFilter</c>), with one position per channel in MNI305 metres. A channel whose three coordinates are all
/// <see cref="UniversalBrainConfig.InvalidPosition"/> is padding and takes no part; one at the origin has no known position and
/// takes the learned unknown-position embedding. Samples are zero-padded to a whole number of patches; a window of all zeros has no
/// tokens. Only real tokens attend, as upstream does, so the encoder runs on the live channels alone.</para>
/// <para>Implemented from <c>facebookresearch/universal-brain</c> and the <c>neuroai</c> pretrain modules (pins in
/// <c>tools/parity/universal_brain_encoder_reference.py</c>).</para></remarks>
public sealed unsafe class UniversalBrainEncoder : IDisposable
{
    private const string Family = "UniversalBrain";
    private const string Tokenizer = "tokenizers.eeg";

    private readonly UniversalBrainConfig _config;
    private readonly List<Tensor> _owned = [];
    private readonly UniversalBrainPatchCnn _cnn;
    private readonly PreNormEncoderStack _stack;
    private readonly float[] _frequencies;
    private readonly float[] _omega;
    private readonly float[] _unknown;
    private readonly float[] _modality;
    private readonly float[] _registers;

    /// <summary>Reads the encoder from a release checkpoint (<c>model.safetensors</c>). The tensors stay owned by the caller's checkpoint.</summary>
    public UniversalBrainEncoder(UniversalBrainConfig config, IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);
        _config = config;
        int dim = config.Dim;
        int ffn = config.FeedForwardDim;
        PreNormBlockWeights[] blocks = new PreNormBlockWeights[config.Depth];
        for (int i = 0; i < blocks.Length; i++)
        {
            string p = $"encoder.layers.{i}";
            blocks[i] = new PreNormBlockWeights(
                Take(weights, $"{p}.attention_norm.weight", dim),
                Take(weights, $"{p}.attention.wq.weight", dim, dim),
                Take(weights, $"{p}.attention.wk.weight", dim, dim),
                Take(weights, $"{p}.attention.wv.weight", dim, dim),
                Take(weights, $"{p}.attention.wo.weight", dim, dim),
                Take(weights, $"{p}.ffn_norm.weight", dim),
                Take(weights, $"{p}.feed_forward.w1.weight", ffn, dim),
                Take(weights, $"{p}.feed_forward.w3.weight", ffn, dim),
                Take(weights, $"{p}.feed_forward.w2.weight", dim, ffn));
        }
        _stack = new PreNormEncoderStack(dim, config.Heads, ffn, config.NormEps, blocks, Take(weights, "encoder.norm.weight", dim));
        try
        {
            _cnn = new UniversalBrainPatchCnn(config, weights, $"{Tokenizer}.input_proj.module", _owned);
            int frequencyCount = (dim + 5) / 6;
            if (FourierPositionEmbedding.Width(3, frequencyCount) != dim)
            {
                throw new InvalidDataException($"{Family}: a width of {dim} is not 3 coordinates × sin and cos × {frequencyCount} frequencies.");
            }
            _frequencies = Read(weights, $"{Tokenizer}.encoder_pos_embeds.space.frequencies", frequencyCount);
            _unknown = Read(weights, $"{Tokenizer}.encoder_pos_embeds.space.unknown", dim);
            _omega = Read(weights, $"{Tokenizer}.encoder_pos_embeds.time.omega", dim / 2);
            _modality = Read(weights, $"{Tokenizer}.encoder_modality_embed", dim);
            _registers = Read(weights, "register_tokens", config.Registers, dim);
        }
        catch
        {
            // the stack and the tensors made so far are ours; a missing or misshapen tensor must not leak them
            Dispose();
            throw;
        }
    }

    /// <summary>Every weight the encoder reads, for a backend to keep resident.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _cnn.EnumerateWeights().Concat(_stack.EnumerateWeights());

    /// <summary>Encodes one window. <paramref name="signal"/> is <c>[channels, samples]</c> row-major, <paramref name="positions"/>
    /// <c>[channels, 3]</c>. <paramref name="stageProbe"/>, when given, is called with a stage's name and values for the parity checks
    /// (<c>patches</c>, <c>cnn</c>, <c>space</c>, <c>time</c>, <c>sequence</c>, <c>block0</c>, each over the live tokens).</summary>
    /// <exception cref="ArgumentException">The shapes do not match, the window is longer than the time embedding reaches, or it holds more than
    /// <see cref="UniversalBrainConfig.MaxWindowTokens"/> tokens (cut longer recordings into windows first).</exception>
    public UniversalBrainOutput Encode(IBackend backend, ReadOnlySpan<float> signal, int channels, int samples, ReadOnlySpan<float> positions,
        UniversalBrainStageProbe? stageProbe = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (channels <= 0 || samples <= 0 || signal.Length != (long)channels * samples)
        {
            throw new ArgumentException($"The signal holds {signal.Length} values, not {channels} channels × {samples} samples.", nameof(signal));
        }
        if (positions.Length != (long)channels * 3)
        {
            throw new ArgumentException($"{channels} channels need {(long)channels * 3} position values, got {positions.Length}.", nameof(positions));
        }
        int dim = _config.Dim;
        int patchSamples = _config.PatchSamples;
        long patchCount = ((long)samples + patchSamples - 1) / patchSamples;
        if (patchCount > _config.MaxTimePatches)
        {
            throw new ArgumentException($"{samples} samples make {patchCount} patches; the encoder's time embedding reaches {_config.MaxTimePatches}.", nameof(samples));
        }
        if (channels * patchCount > UniversalBrainConfig.MaxWindowTokens)
        {
            throw new ArgumentException(
                $"{channels} channels × {patchCount} patches are {channels * patchCount} tokens in one window; the limit is {UniversalBrainConfig.MaxWindowTokens} "
                + "(upstream encodes 8 s windows, so cut the recording into windows first).", nameof(samples));
        }
        int patches = (int)patchCount;
        int[] live = LiveChannels(signal, channels, samples, positions);
        float[] tokens = new float[(long)channels * patches * dim];
        float[] registersOut = new float[_config.Registers * dim];
        if (live.Length == 0)
        {
            return new UniversalBrainOutput(channels, patches, dim, tokens, registersOut);
        }

        int count = live.Length * patches;
        float[] sequence = new float[(count + _config.Registers) * dim];
        Span<float> padded = new float[count * patchSamples];
        FillPatches(signal, samples, live, patches, padded);
        stageProbe?.Invoke("patches", padded);
        using (Tensor input = Host(padded, count, 1, patchSamples))
        using (Tensor cnn = _cnn.Forward(backend, input))
        {
            backend.Sync();   // a result still on the device is read below
            cnn.AsReadOnlySpan<float>().CopyTo(sequence);
        }
        stageProbe?.Invoke("cnn", sequence.AsSpan(0, count * dim));
        AddEmbeddings(sequence, live, patches, positions, stageProbe);
        _registers.CopyTo(sequence.AsSpan(count * dim));
        stageProbe?.Invoke("sequence", sequence.AsSpan(0, count * dim));

        int rows = count + _config.Registers;
        using Tensor x = Host(sequence, 1, rows, dim);
        if (stageProbe is not null)
        {
            using Tensor first = _stack.ForwardBlocks(backend, x, 1);
            backend.Sync();
            stageProbe("block0", first.AsReadOnlySpan<float>());
        }
        using Tensor encoded = _stack.Forward(backend, x);
        backend.Sync();
        ReadOnlySpan<float> result = encoded.AsReadOnlySpan<float>();
        for (int j = 0; j < live.Length; j++)
        {
            result.Slice(j * patches * dim, patches * dim).CopyTo(tokens.AsSpan(live[j] * patches * dim, patches * dim));
        }
        result.Slice(count * dim, _config.Registers * dim).CopyTo(registersOut);
        return new UniversalBrainOutput(channels, patches, dim, tokens, registersOut);
    }

    private int[] LiveChannels(ReadOnlySpan<float> signal, int channels, int samples, ReadOnlySpan<float> positions)
    {
        bool present = false;
        foreach (float v in signal)
        {
            if (v != 0f)
            {
                present = true;
                break;
            }
        }
        if (!present)
        {
            return [];
        }
        List<int> live = new(channels);
        for (int c = 0; c < channels; c++)
        {
            if (!FourierPositionEmbedding.AllEqual(positions.Slice(c * 3, 3), UniversalBrainConfig.InvalidPosition))
            {
                live.Add(c);
            }
        }
        return [.. live];
    }

    private void FillPatches(ReadOnlySpan<float> signal, int samples, int[] live, int patches, Span<float> destination)
    {
        int patchSamples = _config.PatchSamples;
        for (int j = 0; j < live.Length; j++)
        {
            ReadOnlySpan<float> row = signal.Slice(live[j] * samples, samples);
            row.CopyTo(destination.Slice(j * patches * patchSamples, samples));
        }
    }

    private void AddEmbeddings(float[] sequence, int[] live, int patches, ReadOnlySpan<float> positions, UniversalBrainStageProbe? stageProbe)
    {
        int dim = _config.Dim;
        float[] space = new float[dim];
        float[] time = new float[patches * dim];
        for (int t = 0; t < patches; t++)
        {
            float seconds = SecondsEmbedding.TokenSeconds(t, _config.TokenRateHz, 0.0, _config.TokenCentreOffsetSeconds);
            SecondsEmbedding.Embed(seconds, _omega, time.AsSpan(t * dim, dim));
        }
        float[]? spaceProbe = stageProbe is null ? null : new float[live.Length * patches * dim];
        float[]? timeProbe = stageProbe is null ? null : new float[live.Length * patches * dim];
        for (int j = 0; j < live.Length; j++)
        {
            ReadOnlySpan<float> where = positions.Slice(live[j] * 3, 3);
            if (FourierPositionEmbedding.AllEqual(where, 0f))
            {
                _unknown.CopyTo(space, 0);
            }
            else
            {
                FourierPositionEmbedding.Embed(where, _frequencies, _config.CoordinateScale, space);
            }
            for (int t = 0; t < patches; t++)
            {
                Span<float> row = sequence.AsSpan(((j * patches) + t) * dim, dim);
                for (int i = 0; i < dim; i++)
                {
                    row[i] += space[i];
                }
                if (spaceProbe is not null)
                {
                    row.CopyTo(spaceProbe.AsSpan(((j * patches) + t) * dim, dim));
                }
                for (int i = 0; i < dim; i++)
                {
                    row[i] += time[(t * dim) + i];
                }
                if (timeProbe is not null)
                {
                    row.CopyTo(timeProbe.AsSpan(((j * patches) + t) * dim, dim));
                }
                for (int i = 0; i < dim; i++)
                {
                    row[i] += _modality[i];
                }
            }
        }
        if (stageProbe is not null)
        {
            stageProbe("space", spaceProbe!);
            stageProbe("time", timeProbe!);
        }
    }

    private static Tensor Host(ReadOnlySpan<float> values, int d0, int d1, int d2)
    {
        Tensor t = new(new TensorShape(d0, d1, d2), DType.F32);
        values.CopyTo(t.AsSpan<float>());
        return t;
    }

    private Tensor Take(IReadOnlyDictionary<string, Tensor> weights, string key, params long[] shape) =>
        CheckpointTensors.RequireF32(weights, Family, key, _owned, shape);

    private float[] Read(IReadOnlyDictionary<string, Tensor> weights, string key, params long[] shape)
    {
        Tensor t = CheckpointTensors.RequireF32(weights, Family, key, _owned, shape);
        return t.AsReadOnlySpan<float>().ToArray();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        _stack.Dispose();
        foreach (Tensor t in _owned)
        {
            t.Dispose();
        }
    }
}

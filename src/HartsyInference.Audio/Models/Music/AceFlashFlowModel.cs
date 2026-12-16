using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The flow stage of ACE Music V1 Flash: 24 Qwen3.5 layers over the text, the time step and one row for each music token, which predict the velocity of the audio
/// latents. The whole song is one sequence.</summary>
/// <remarks>The Gated DeltaNet layers scan forwards and backwards in turn, the attention layers see every row, and layers 18 to 23 also read 16 learned rows each. The weights
/// stay the caller's and must outlive the model. Follows <c>dit_model.py</c> and <c>dit_tower.py</c> in github.com/ACE-Music/ACE-Music-V1-Flash at commit
/// 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0); the weights have a licence of their own, see <see cref="AceFlashLanguageModel"/>.</remarks>
public sealed class AceFlashFlowModel : IDisposable
{
    /// <summary>Channels of an audio latent.</summary>
    public const int Channels = 128;

    /// <summary>Latent frames, and music tokens, in a second.</summary>
    public const int FramesPerSecond = 25;

    /// <summary>The longest song: 600 seconds.</summary>
    public const int MaxFrames = 600 * FramesPerSecond;

    private const int Layers = 24, FirstRefined = 18, TimeFrequencies = 256, MarkEvery = 5;

    /// <summary>What <see cref="Song.Velocity"/> and <see cref="Prepare"/> multiply with besides the trunk and the parts of <c>proj_in.weight</c> and <c>proj_out.weight</c>.</summary>
    private static readonly string[] StepWeights =
        ["target_proj.weight", "target_proj.bias", "t_embed.mlp.0.weight", "t_embed.mlp.0.bias", "t_embed.mlp.2.weight", "t_embed.mlp.2.bias", "proj_out.bias", "flow_head.weight", "flow_head.bias"];

    private static readonly string[] SongWeights =
        ["src_proj.weight", "src_proj.bias", "prompt_proj.weight", "prompt_proj.bias", "lyric_proj.weight", "lyric_proj.bias", "proj_in.bias", "embeddings.music_token_proj.weight"];

    private readonly Qwen35Model _trunk;
    private readonly Dictionary<int, LayerMemory> _memories = [];
    private readonly Dictionary<string, Tensor> _weights;
    private readonly Tensor _silence, _musicEmbedding, _timeMarks, _maskEmbedding, _nullVocal;
    private readonly Tensor _targetIn, _fixedIn, _projectOut;
    private int _disposed;

    private AceFlashFlowModel(Dictionary<string, Tensor> weights)
    {
        _weights = weights;
        _silence = Get("silence_latents");
        _musicEmbedding = Get("embeddings.music_token_embed.weight");
        _timeMarks = Get("embeddings.time_embed.weight");
        _maskEmbedding = Get("embeddings.mask_embed.weight");
        _nullVocal = Get("vocal_ref_encoder.null_token");
        foreach (string name in (string[])[.. StepWeights, .. SongWeights]) Get(name);
        Tensor projectIn = Plain(Get("proj_in.weight")), projectOut = Plain(Get("proj_out.weight"));
        Dictionary<string, Tensor> trunk = Under(weights, "layers.", "flow.layers.");
        trunk["flow.norm.weight"] = Get("final_norm.weight");
        Qwen35HfConfig config = Qwen35HfConfig.FromWeights(trunk, "flow");
        if (config.NumLayers != Layers) throw new InvalidDataException($"The flow stage of ACE Music V1 Flash has {Layers} layers; this checkpoint has {config.NumLayers} in a row.");
        for (int i = FirstRefined; i < config.NumLayers; i++)
        {
            using Tensor scale = Get($"layers.{i}.refiner_scale").CastTo(DType.F32);
            _memories[i] = new LayerMemory(Get($"layers.{i}.refiner_key"), Get($"layers.{i}.refiner_value"), scale.AsReadOnlySpan<float>()[0]);
        }
        _trunk = Qwen35Model.FromHuggingFace(trunk, config, 1, "flow", lmHeadKey: null);
        // The input projection reads [latent, silence, mask, mark]; only the latent changes from step to step, so it is two projections here.
        _targetIn = Columns(projectIn, 0, Hidden);
        _fixedIn = Columns(projectIn, Hidden, 3 * Hidden);
        // The release keeps the output projection as the transposed convolution it was trained as, the ComfyUI file as a matrix that is already turned.
        _projectOut = projectOut.Shape.Rank == 3 ? Transposed(projectOut) : Columns(projectOut, 0, Hidden);
    }

    private int Hidden => _trunk.DModel;

    /// <summary>Builds the model from a checkpoint's tensors: the release's <c>dit/weights.safetensors</c> or the ComfyUI file.</summary>
    public static AceFlashFlowModel Load(IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        const string comfy = "model.diffusion_model.";
        Dictionary<string, Tensor> named;
        if (weights.ContainsKey(comfy + "target_proj.weight"))
        {
            named = Under(weights, comfy, "");
            Rename(named, "embeddings.hk_music_token_embed.weight", "embeddings.music_token_embed.weight");
            Rename(named, "embeddings.hk_music_token_pair_proj.weight", "embeddings.music_token_proj.weight");
        }
        else
        {
            named = Under(weights, "model.", "");
            foreach ((string key, Tensor tensor) in Under(weights, "model.transformer.", "")) named[key] = tensor;
            if (weights.TryGetValue("silence_latents", out Tensor? silence)) named["silence_latents"] = silence;
            Rename(named, "embeddings.ace_music_token_embed.weight", "embeddings.music_token_embed.weight");
            Rename(named, "embeddings.ace_music_token_proj.weight", "embeddings.music_token_proj.weight");
        }
        return new AceFlashFlowModel(named);
    }

    /// <summary>The tensors whose name starts with <paramref name="prefix"/>, under <paramref name="into"/> instead.</summary>
    internal static Dictionary<string, Tensor> Under(IReadOnlyDictionary<string, Tensor> weights, string prefix, string into) =>
        weights.Where(w => w.Key.StartsWith(prefix, StringComparison.Ordinal)).ToDictionary(w => into + w.Key[prefix.Length..], w => w.Value, StringComparer.Ordinal);

    /// <summary>Every tensor the backend multiplies with at each step.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in _trunk.EnumerateWeights()) yield return t;
        yield return _targetIn;
        yield return _projectOut;
        foreach (string name in StepWeights) yield return Get(name);
    }

    /// <summary>Prepares a song: everything that does not change between steps.</summary>
    /// <param name="codes">The music tokens, one for each latent frame. At most <see cref="MaxFrames"/>.</param>
    /// <param name="prompt">The caption's encoding, <c>[1, tokens, 1024]</c>.</param>
    /// <param name="lyrics">The lyrics' encoding, <c>[1, tokens, 1024]</c>.</param>
    /// <param name="padOdd">Gives an odd number of frames a silent one more, which the result leaves out, as upstream does for a whole song
    /// and not for a window of one.</param>
    public Song Prepare(IBackend backend, IReadOnlyList<int> codes, Tensor prompt, Tensor lyrics, bool padOdd = true)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(codes);
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(lyrics);
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        ArgumentOutOfRangeException.ThrowIfZero(codes.Count, nameof(codes));
        ArgumentOutOfRangeException.ThrowIfGreaterThan(codes.Count, MaxFrames, nameof(codes));
        foreach (int code in codes)
        {
            if ((uint)code >= (uint)_musicEmbedding.Shape[0]) throw new ArgumentOutOfRangeException(nameof(codes), code, $"A music token is in [0, {_musicEmbedding.Shape[0]}).");
        }
        int frames = codes.Count, rows = frames + (padOdd ? frames % 2 : 0), hidden = Hidden;
        int promptRows = (int)prompt.Shape[1], lyricRows = (int)lyrics.Shape[1], audioStart = promptRows + lyricRows + 2;

        using Tensor silence = Rows(_silence, rows, i => i % (int)_silence.Shape[1]);
        Tensor fixedPart = new(new TensorShape(1, rows, hidden), DType.F32), prefix = new(new TensorShape(1, audioStart - 1, hidden), DType.F32);
        Tensor? pad = null;
        try
        {
            using (Tensor source = Project(backend, silence, "src_proj"), mask = Rows(_maskEmbedding, rows, i => i < frames ? 1 : 0),
                marks = Rows(_timeMarks, rows, i => i % MarkEvery == 0 ? Math.Min(i / MarkEvery + 1, (int)_timeMarks.Shape[0] - 1) : 0),
                joined = new(new TensorShape(1, rows, 3 * hidden), DType.F32), projected = new(new TensorShape(1, rows, hidden), DType.F32),
                tokens = Rows(_musicEmbedding, rows, i => codes[Math.Min(i, frames - 1)]), music = new(new TensorShape(1, rows, hidden), DType.F32))
            {
                backend.Concat(joined, [source, mask, marks], 2);
                backend.Linear(projected, joined, _fixedIn, Get("proj_in.bias"));
                backend.Linear(music, tokens, Get("embeddings.music_token_proj.weight"), null);
                backend.Add(fixedPart, projected, music);
            }
            using (Tensor promptIn = Project(backend, prompt, "prompt_proj"), lyricIn = Project(backend, lyrics, "lyric_proj"), vocal = _nullVocal.CastTo(DType.F32))
            {
                backend.Concat(prefix, [promptIn, lyricIn, vocal], 1);
            }
            pad = frames == rows ? null : Rows(_silence, 1, _ => frames % (int)_silence.Shape[1]);
            return new Song(this, backend, frames, rows, audioStart, prefix, fixedPart, pad, _trunk.PrepareWholeSequence(audioStart + rows, _memories, audioStart));
        }
        catch
        {
            fixedPart.Dispose();
            prefix.Dispose();
            pad?.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _trunk.Dispose();
        _targetIn.Dispose();
        _fixedIn.Dispose();
        _projectOut.Dispose();
    }

    private Tensor Get(string name) => _weights.TryGetValue(name, out Tensor? t) ? t : throw new KeyNotFoundException($"The ACE Music V1 Flash flow stage has no tensor '{name}'.");

    private Tensor Project(IBackend backend, Tensor input, string name)
    {
        Tensor weight = Get($"{name}.weight"), output = new(new TensorShape(1, input.Shape[1], weight.Shape[0]), DType.F32);
        backend.Linear(output, input, weight, Get($"{name}.bias"));
        return output;
    }

    private static void Rename(Dictionary<string, Tensor> weights, string from, string to)
    {
        if (weights.Remove(from, out Tensor? t)) weights[to] = t;
    }

    /// <summary>Rows of a table in F32, <c>[1, count, width]</c>.</summary>
    private static Tensor Rows(Tensor table, int count, Func<int, int> row)
    {
        int width = (int)table.Shape[table.Shape.Rank - 1];
        Tensor output = new(new TensorShape(1, count, width), DType.F32);
        unsafe
        {
            float* target = (float*)output.DataPointer;
            for (int i = 0; i < count; i++) Qwen35Model.CopyEmbeddingRow(table, row(i), width, target + (long)i * width);
        }
        return output;
    }

    /// <summary>The same projection, refused when it is stored in a form that cannot be cut or turned.</summary>
    private static Tensor Plain(Tensor matrix)
    {
        if (matrix.QuantInfo is not null || !(matrix.DType == DType.F32 || matrix.DType == DType.BF16 || matrix.DType == DType.F16))
        {
            throw new NotSupportedException($"The flow stage of ACE Music V1 Flash takes its input and output projections in F32, BF16 or F16; this checkpoint has one in {matrix.DType}.");
        }
        return matrix;
    }

    /// <summary>A block of a matrix's columns, in the matrix's own type.</summary>
    private static Tensor Columns(Tensor matrix, int first, int count)
    {
        int rows = (int)matrix.Shape[0], width = (int)matrix.Shape[1], size = matrix.DType.SizeInBytes;
        Tensor output = new(new TensorShape(rows, count), matrix.DType);
        ReadOnlySpan<byte> source = matrix.AsReadOnlySpan<byte>();
        Span<byte> target = output.AsSpan<byte>();
        for (int r = 0; r < rows; r++) source.Slice((r * width + first) * size, count * size).CopyTo(target[(r * count * size)..]);
        return output;
    }

    /// <summary>The matrix of a transposed convolution one frame wide, turned to multiply rows.</summary>
    private static Tensor Transposed(Tensor matrix)
    {
        using Tensor plain = matrix.CastTo(DType.F32);
        int rows = (int)matrix.Shape[0], columns = (int)matrix.Shape[1];
        using Tensor turned = new(new TensorShape(columns, rows), DType.F32);
        ReadOnlySpan<float> source = plain.AsReadOnlySpan<float>();
        Span<float> target = turned.AsSpan<float>();
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < columns; c++) target[c * rows + r] = source[r * columns + c];
        }
        return turned.CastTo(matrix.DType);
    }

    /// <summary>One song ready to be denoised.</summary>
    public sealed class Song : IDisposable
    {
        private readonly AceFlashFlowModel _model;
        private readonly IBackend _backend;
        private readonly int _rows, _audioStart;
        private readonly Tensor _prefix, _fixed;
        private readonly Tensor? _pad;
        private readonly Qwen35Model.WholeSequence _sequence;

        internal Song(AceFlashFlowModel model, IBackend backend, int frames, int rows, int audioStart, Tensor prefix, Tensor fixedPart, Tensor? pad, Qwen35Model.WholeSequence sequence)
        {
            _model = model;
            _backend = backend;
            Frames = frames;
            _rows = rows;
            _audioStart = audioStart;
            _prefix = prefix;
            _fixed = fixedPart;
            _pad = pad;
            _sequence = sequence;
            // Both live only on the device and serve every step.
            backend.PinActivation(prefix);
            backend.PinActivation(fixedPart);
        }

        /// <summary>Latent frames.</summary>
        public int Frames { get; }

        /// <summary>The velocity at flow time <paramref name="time"/> (1 is noise, 0 the song) for the noisy latents, both <c>[1, frames, 128]</c>. The caller owns the result.</summary>
        public Tensor Velocity(Tensor latents, double time)
        {
            IBackend backend = _backend;
            AceFlashFlowModel m = _model;
            int hidden = m.Hidden;
            Tensor? padded = null;
            if (_pad is not null)
            {
                padded = new Tensor(new TensorShape(1, _rows, Channels), DType.F32);
                backend.Concat(padded, [latents, _pad], 1);
            }
            Tensor packed = new(new TensorShape(1, _audioStart + _rows, hidden), DType.F32);
            using (padded)
            using (Tensor target = m.Project(backend, padded ?? latents, "target_proj"), projected = new(new TensorShape(1, _rows, hidden), DType.F32),
                audio = new(new TensorShape(1, _rows, hidden), DType.F32), step = Time(backend, (float)time))
            {
                backend.Linear(projected, target, m._targetIn, null);
                backend.Add(audio, projected, _fixed);
                backend.Concat(packed, [_prefix, step, audio], 1);
            }
            using Tensor states = m._trunk.ForwardWholeSequence(backend, packed, _sequence);
            using Tensor own = new(new TensorShape(1, Frames, hidden), DType.F32), turned = new(new TensorShape(1, Frames, hidden), DType.F32);
            backend.SliceRows(own, states, _audioStart);
            backend.Linear(turned, own, m._projectOut, m.Get("proj_out.bias"));
            return m.Project(backend, turned, "flow_head");
        }

        private Tensor Time(IBackend backend, float time)
        {
            const int half = TimeFrequencies / 2;
            using Tensor waves = new(new TensorShape(1, 1, TimeFrequencies), DType.F32);
            Span<float> values = waves.AsSpan<float>();
            for (int i = 0; i < half; i++)
            {
                float angle = time * MathF.Exp(-MathF.Log(10_000f) * i / half);
                values[i] = MathF.Cos(angle);
                values[half + i] = MathF.Sin(angle);
            }
            using Tensor wide = _model.Project(backend, waves, "t_embed.mlp.0"), active = new(wide.Shape, DType.F32);
            backend.Silu(active, wide);
            return _model.Project(backend, active, "t_embed.mlp.2");
        }

        public void Dispose()
        {
            _backend.UnpinActivation(_prefix);
            _backend.UnpinActivation(_fixed);
            _prefix.Dispose();
            _fixed.Dispose();
            _pad?.Dispose();
            _sequence.Dispose();
        }
    }
}

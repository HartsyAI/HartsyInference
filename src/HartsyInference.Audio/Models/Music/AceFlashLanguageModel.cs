using System.Text.RegularExpressions;
using HartsyInference.Audio.Dsp;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The language model of ACE Music V1 Flash: the Qwen3.5-2B text trunk with layers 8 to 15 run twice behind a learned boundary. It writes a
/// song's plan, its score and then its music tokens.</summary>
/// <remarks><para>Every stage starts from a fresh state and reads its whole prefix, as upstream's portable runtime does. The weights stay the
/// caller's and must outlive the model.</para>
/// <para>Follows github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0). The weights are licensed
/// separately: ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, Copyright © 2026 TimeDomain, Inc. All Rights
/// Reserved. A product that uses them must show "ACE Music" linked to https://acemusic.ai, and a service whose main purpose is making music from its
/// users' prompts needs a separate licence.</para></remarks>
public sealed partial class AceFlashLanguageModel : IAceFlashWriter
{
    /// <summary>The repeated block of the released checkpoint.</summary>
    private const int LoopStart = 8, LoopEnd = 16, LoopDepth = 2;

    /// <summary>The trunk's layers; the repeated block is a place in a trunk of exactly this length.</summary>
    internal const int Layers = 24;

    private const float OrthoEpsilon = 1e-6f;

    /// <summary>Tokens the attention cache holds before it grows: a song of about four minutes.</summary>
    private const int BuiltContext = 8192;

    private readonly Qwen35Model _trunk;
    private readonly GgufTokenizer _tokenizer;
    private readonly AceFlashVocabulary _vocabulary;
    private readonly Tensor _embedding, _musicHead;
    private int _disposed;

    private AceFlashLanguageModel(Qwen35Model trunk, GgufTokenizer tokenizer, AceFlashVocabulary vocabulary, Tensor embedding)
    {
        _trunk = trunk;
        _tokenizer = tokenizer;
        _vocabulary = vocabulary;
        _embedding = embedding;
        // A music token is one of 32,801 ids at the end of the table, so the stage multiplies by a copy of those rows instead of the 1.1 GB table.
        (int first, int count) = vocabulary.Window(AceFlashStage.Music);
        _musicHead = Yue2ArLm.SliceHeadWindow(embedding, first, count);
    }

    /// <summary>Builds the model from a checkpoint's tensors.</summary>
    /// <param name="weights">The trunk under <paramref name="prefix"/> (<c>layers.N.*</c>, <c>embed_tokens.weight</c>, <c>norm.weight</c>) and the boundary's tensors.</param>
    /// <param name="prefix">Where the trunk is: <c>text_encoders.lm</c> in the ComfyUI file, <c>model.language_model</c> in the release.</param>
    /// <param name="loop">The boundary's tensors, see <see cref="AceFlashLoopWeights"/>.</param>
    /// <param name="tokenizerJson">The Hugging Face <c>tokenizer.json</c> of the language model.</param>
    public static AceFlashLanguageModel Load(IReadOnlyDictionary<string, Tensor> weights, string prefix, AceFlashLoopWeights loop, ReadOnlySpan<byte> tokenizerJson)
    {
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(loop);
        Qwen35HfConfig config = ReadTrunk(weights, prefix);
        using MemoryStream json = new(tokenizerJson.ToArray(), writable: false);
        GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(json, eosToken: "<|endoftext|>");
        AceFlashVocabulary vocabulary = ReadVocabulary(tokenizer);
        if (vocabulary.Size != config.VocabSize)
        {
            throw new InvalidDataException($"The tokenizer ends at id {vocabulary.Size}; the embedding table has {config.VocabSize} rows.");
        }
        LoopLayerPlan plan = new(LoopStart, LoopEnd, LoopDepth, config.NumLayers);
        LoopInjection injection = new(plan, loop.Projection, loop.Scale, loop.Decay, loop.InitialState, OrthoEpsilon);
        Qwen35Model trunk = Qwen35Model.FromHuggingFace(weights, config, Math.Min(BuiltContext, injection.Positions), prefix, injection: injection);
        try
        {
            return new AceFlashLanguageModel(trunk, tokenizer, vocabulary, weights[$"{prefix}.embed_tokens.weight"]);
        }
        catch
        {
            trunk.Dispose();
            throw;
        }
    }

    /// <summary>Every tensor the backend multiplies with, for <see cref="IBackend.PreloadWeights"/>.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _trunk.EnumerateWeights().Append(_musicHead);

    /// <summary>Writes one song, see <see cref="AceFlashSongWriter.Write"/>.</summary>
    public AceFlashSong Write(IBackend backend, AceFlashSongRequest request, Action<AceFlashStage, int, int>? progress = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        return new AceFlashSongWriter(new TokenStream(this, backend), _vocabulary).Write(request, progress, cancel);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _trunk.Dispose();
        _musicHead.Dispose();
    }

    /// <summary>Clears the model and reads a prefix; the logits of its last position over the stage's window go to <paramref name="logits"/>.</summary>
    internal void Start(IBackend backend, AceFlashStage stage, int[] prefix, Span<float> logits)
    {
        _trunk.ResetState();
        Step(backend, stage, prefix, logits);
    }

    /// <summary>Reads more tokens; the logits of the last one over the stage's window go to <paramref name="logits"/>.</summary>
    internal void Step(IBackend backend, AceFlashStage stage, int[] tokens, Span<float> logits)
    {
        Tensor head = stage == AceFlashStage.Music ? _musicHead : _embedding;
        using Tensor last = _trunk.ForwardLastHidden(backend, tokens);
        using Tensor scores = new(new TensorShape(1, 1, head.Shape[0]), DType.F32);
        backend.Linear(scores, last, head, null);
        backend.Sync();
        scores.AsReadOnlySpan<float>()[..logits.Length].CopyTo(logits);
    }

    internal float[] AllocateLogits(AceFlashStage stage) => new float[_vocabulary.Window(stage).Count];

    /// <summary>Text to ids, with the special tokens' literals read as those tokens.</summary>
    internal int[] Encode(string text) => _tokenizer.Encode(text, addSpecial: true);

    /// <summary>Ids to text, with the special tokens written out.</summary>
    internal string Decode(IReadOnlyList<int> ids)
    {
        List<byte> bytes = [];
        foreach (int id in ids) bytes.AddRange(_tokenizer.TokenBytes(id, includeSpecial: true) ?? []);
        return System.Text.Encoding.UTF8.GetString(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(bytes));
    }

    /// <summary>The trunk's configuration, read from its tensors. A trunk of another length is refused; tensors under the prefix that the model does not use are logged.</summary>
    internal static Qwen35HfConfig ReadTrunk(IReadOnlyDictionary<string, Tensor> weights, string prefix)
    {
        Qwen35HfConfig config = Qwen35HfConfig.FromWeights(weights, prefix);
        if (config.NumLayers != Layers)
        {
            throw new InvalidDataException($"The ACE Music V1 Flash language model has {Layers} layers; this checkpoint has {config.NumLayers} in a row under '{prefix}'.");
        }
        string[] unused = UnusedTensors(weights.Keys, prefix);
        if (unused.Length > 0) Logs.Warning($"ACE Music V1 Flash: the language model does not use {unused.Length} tensors of the checkpoint, such as '{unused[0]}'.");
        return config;
    }

    internal static string[] UnusedTensors(IEnumerable<string> names, string prefix) =>
        [.. names.Where(name => name.StartsWith($"{prefix}.", StringComparison.Ordinal) && !KnownTensor().IsMatch(name[(prefix.Length + 1)..]))];

    private static AceFlashVocabulary ReadVocabulary(GgufTokenizer tokenizer)
    {
        int Id(string token) => tokenizer.SpecialId(token) ?? throw new InvalidDataException($"The ACE Music V1 Flash tokenizer has no '{token}' token.");
        AceFlashVocabulary vocabulary = new(Id("<|endoftext|>"), Id("<|im_end|>"), Id("</think>"), Id("<|00000|>"));
        foreach (int code in (int[])[1, 17, 1024, AceFlashVocabulary.MusicTokens - 1])
        {
            if (Id($"<|{code:D5}|>") != vocabulary.FirstMusic + code) throw new InvalidDataException("The music tokens of the tokenizer are not 32,768 ids in a row.");
        }
        return vocabulary;
    }

    /// <summary>The trunk's and the boundary's tensors, with what a quantized layer stores beside its weight.</summary>
    [GeneratedRegex(@"\A(?:scale|decay|(?:(?:embed_tokens|norm|projection|initial_state|layers\.(?:1?\d|2[0-3])\.(?:(?:input|post_attention)_layernorm|mlp\.(?:down|gate|up)_proj|self_attn\.(?:[kq]_norm|[koqv]_proj)|linear_attn\.(?:conv1d|in_proj_(?:a|b|qkv|z)|norm|out_proj)))\.(?:weight|weight_scale|comfy_quant))|layers\.(?:1?\d|2[0-3])\.linear_attn\.(?:A_log|dt_bias))\z", RegexOptions.CultureInvariant)]
    private static partial Regex KnownTensor();

    /// <summary>The model on one backend, sampled a token at a time.</summary>
    private sealed class TokenStream(AceFlashLanguageModel model, IBackend backend) : IAceFlashTokenStream
    {
        public int[] Encode(string text) => model.Encode(text);

        public string Decode(IReadOnlyList<int> ids) => model.Decode(ids);

        public IEnumerable<int> Sample(AceFlashStage stage, int[] prefix, IReadOnlyList<int> written, AceFlashSampling sampling, long seed, CancellationToken cancel)
        {
            float[] logits = model.AllocateLogits(stage);
            int first = model._vocabulary.Window(stage).First;
            uint rng = DeterministicRng.Seed(unchecked((int)seed));
            cancel.ThrowIfCancellationRequested();
            model.Start(backend, stage, prefix, logits);
            while (true)
            {
                model._vocabulary.Allow(stage, logits);
                int token = sampling.Draw(logits, first, written, ref rng);
                yield return token;
                cancel.ThrowIfCancellationRequested();
                model.Step(backend, stage, [token], logits);
            }
        }
    }
}

using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>Duo's Intent: the Qwen3-VL base (<c>intent/</c>) with the Duo adapter (<c>intent_adapter/</c>) applied as upstream loads it, the
/// adapter's tokenizer, the protocol manifest's checks and the video size the protocol fixes.</summary>
/// <remarks>
/// <para>Upstream (<c>duo/models/realization/modules/intent.py::load</c> at 068e357): the adapter's tokenizer; the base resized to
/// <c>len(tokenizer)</c> (151,681: embedding and untied head cut); PEFT's LoRA unmerged in F32 on q, k, v, o and <c>lm_head</c> with
/// <c>alpha / r</c>; the trainable-token rows replacing four embedding rows; the video processor sized to 1,024 to 16,384 pixels over the
/// 18-frame clip a 17-frame chunk becomes (<c>duo/preprocessing/video.py</c>, <c>visual_patch</c>). Here the LoRA rides on the projections as
/// adjuncts, the rows are rounded to the stored embedding dtype as PEFT's <c>.to(W)</c> does.</para>
/// <para>The engine resizes frames bilinearly where transformers' video processor uses bicubic, so encoded video matches upstream exactly only
/// for frames already at the processor's size.</para>
/// </remarks>
public sealed class DuoIntentModel : IDisposable
{
    /// <summary>Upstream's video processor bounds for the Intent (<c>shortest_edge=1024, longest_edge=16384</c>).</summary>
    public static readonly (long Min, long Max) VideoPixels = (1024, 16384);

    private int _disposed;

    private DuoIntentModel(Qwen3VlChatModel chat, DuoIntentTokens tokens, DuoIntentProtocolManifest manifest)
    {
        Chat = chat;
        Tokens = tokens;
        Manifest = manifest;
    }

    /// <summary>The chat model with the adapter applied.</summary>
    public Qwen3VlChatModel Chat { get; }

    /// <summary>The adapter's tokenizer.</summary>
    public DuoIntentTokens Tokens { get; }

    /// <summary>The protocol manifest the model was checked against.</summary>
    public DuoIntentProtocolManifest Manifest { get; }

    /// <summary>Opens the Intent from its base folder and adapter folder and runs the manifest's checks.</summary>
    /// <param name="load">How the base is stored and placed: block types for the decoder's projections and head, the converted-weight cache,
    /// a layer split (see <see cref="Qwen3VlChatModelOptions"/>). Its adapter, tokenizer and video bounds are the Duo ones and must be unset.
    /// Null loads the BF16 base as stored, which fits no 24 GB card (see <c>docs/Research/DUO_V1_WEIGHTS.md</c>, Intent fit).</param>
    /// <exception cref="InvalidDataException">A protocol check fails, or the adapter does not fit the base.</exception>
    public static DuoIntentModel Open(string intentFolder, string adapterFolder, IBackend backend, Qwen3VlChatModelOptions? load = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(intentFolder);
        ArgumentException.ThrowIfNullOrEmpty(adapterFolder);
        ArgumentNullException.ThrowIfNull(backend);
        if (load is { TextAdapter: not null } or { Tokenizer: not null } or { VideoPixels: not null })
            throw new ArgumentException("The Duo Intent sets its own adapter, tokenizer and video bounds.", nameof(load));
        DuoIntentProtocolManifest manifest = DuoIntentProtocolManifest.Read(Path.Combine(adapterFolder, DuoIntentProtocolManifest.FileName));
        string tokenizerPath = Path.Combine(adapterFolder, "tokenizer.json");
        ILlmTokenizer tokenizer;
        using (FileStream stream = File.OpenRead(tokenizerPath)) tokenizer = HfTokenizerJson.LoadByteLevelBpe(stream);
        using DuoIntentAdapterFile adapter = DuoIntentAdapterFile.Open(adapterFolder);
        manifest.Verify(adapterFolder, tokenizer, [.. adapter.TrainableTokenIds]);
        if (manifest.ExplicitSpeak is false || manifest.Speak is null)
            throw new InvalidDataException("The Intent protocol here needs the explicit speak token (Duo 1.0 and 1.2 declare it).");
        int vocab = TokenizerLength(tokenizerPath);
        Qwen3VlTextAdapter overlay = ToTextAdapter(adapter, vocab);
        Qwen3VlChatModel chat = Qwen3VlChatModel.Open(intentFolder, backend, (load ?? new Qwen3VlChatModelOptions()) with
        {
            TextAdapter = overlay, Tokenizer = tokenizer, VideoPixels = VideoPixels,
        });
        try
        {
            int layers = chat.Decoder.Config.Text.NumLayers;
            if (manifest.HiddenStateLayer is int k && (k < 1 || k > layers))
                throw new InvalidDataException($"The manifest's h50_layer {k} is outside the base's {layers} layers.");
            return new DuoIntentModel(chat, new DuoIntentTokens(tokenizer), manifest);
        }
        catch
        {
            chat.Dispose();
            throw;
        }
    }

    /// <summary>A protocol stream for <paramref name="description"/> on a new session of this model; dispose the returned forward with it.</summary>
    /// <param name="reserveContext">Allocate the session's KV cache for <see cref="DuoIntentStreamOptions.MaxIntentTokens"/> at once, so it never
    /// grows during the conversation.</param>
    public (DuoIntentStream Stream, Qwen3VlDuoIntentForward Forward) OpenStream(string description, DuoIntentStreamOptions? options = null,
        bool reserveContext = false)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        options ??= new DuoIntentStreamOptions();
        Qwen3VlDuoIntentForward forward = new(Chat, Manifest.HiddenStateLayer ?? 50, options.MaxIntentTokens, reserveContext);
        try
        {
            return (new DuoIntentStream(forward, Tokens, Manifest.ChunkToken, description, options), forward);
        }
        catch
        {
            forward.Dispose();
            throw;
        }
    }

    /// <summary>Encodes one user chunk's 17 frames (<c>[3, H, W]</c> F32 in [0, 1], all one size) as upstream does: the last frame repeated to
    /// 18, the clip sized as a whole, one block per frame pair. Keep the returned vision alive while any stream may rebuild with it.</summary>
    public (DuoIntentVisual Visual, Qwen3VlEncodedVision Encoded) EncodeChunk(IReadOnlyList<Tensor> frames)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(frames);
        if (frames.Count != DuoIntentText.FramesPerChunk)
            throw new ArgumentException($"An Intent chunk is {DuoIntentText.FramesPerChunk} frames; got {frames.Count}.", nameof(frames));
        Qwen3VlEncodedVision encoded = Chat.EncodeVideo([.. frames, frames[^1]]);
        int merge = Chat.VisionConfig.SpatialMergeSize;
        Qwen3VlVisualFeatures first = encoded.Blocks[0];
        DuoIntentVisual visual = new(encoded.Blocks.Count, first.MergedHeight * merge, first.MergedWidth * merge, merge) { Blocks = encoded.Blocks };
        return (visual, encoded);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        Chat.Dispose();
    }

    /// <summary>The overlay upstream's PEFT load amounts to: the cut vocabulary, the replaced rows and each LoRA module as an adjunct on its
    /// weight. The factors move to the overlay.</summary>
    /// <exception cref="InvalidDataException">A module is outside the text model, or the head's factor disagrees with the vocabulary.</exception>
    internal static Qwen3VlTextAdapter ToTextAdapter(DuoIntentAdapterFile adapter, int vocab)
    {
        const string Text = "model.language_model.";
        Dictionary<string, LowRankAdjunctTerm> deltas = new(StringComparer.Ordinal);
        foreach ((string module, (Tensor a, Tensor b)) in adapter.Projections)
        {
            string key = module == "lm_head" ? Qwen3VlTextAdapter.LmHeadKey
                : module.StartsWith(Text, StringComparison.Ordinal) ? module[Text.Length..] + ".weight"
                : throw new InvalidDataException($"The Intent adapter targets '{module}', which is not in the text model.");
            if (module == "lm_head" && b.Shape[0] != vocab)
                throw new InvalidDataException($"The adapter's lm_head LoRA has {b.Shape[0]} rows; the tokenizer has {vocab} tokens.");
            deltas[key] = new LowRankAdjunctTerm { Down = a, Up = b, Scale = adapter.Scale };
        }
        float[] rows = adapter.TokenRows.AsReadOnlySpan<float>().ToArray();
        adapter.ReleaseOwnership();
        adapter.TokenRows.Dispose();
        return new Qwen3VlTextAdapter
        {
            VocabSize = vocab, ReplacedTokenIds = adapter.TrainableTokenIds, ReplacedTokenRows = rows, Deltas = deltas,
        };
    }

    /// <summary>Hugging Face's <c>len(tokenizer)</c> for a <c>tokenizer.json</c>: one past the largest id of the vocabulary and the added tokens,
    /// which must leave no gaps.</summary>
    internal static int TokenizerLength(string tokenizerPath)
    {
        using FileStream stream = File.OpenRead(tokenizerPath);
        using JsonDocument doc = JsonDocument.Parse(stream);
        HashSet<int> ids = [.. doc.RootElement.GetProperty("model").GetProperty("vocab").EnumerateObject().Select(p => p.Value.GetInt32())];
        if (doc.RootElement.TryGetProperty("added_tokens", out JsonElement added))
        {
            foreach (JsonElement token in added.EnumerateArray()) ids.Add(token.GetProperty("id").GetInt32());
        }
        int length = ids.Max() + 1;
        if (ids.Count != length) throw new InvalidDataException($"{tokenizerPath} leaves gaps in its ids ({ids.Count} ids up to {length - 1}).");
        return length;
    }
}

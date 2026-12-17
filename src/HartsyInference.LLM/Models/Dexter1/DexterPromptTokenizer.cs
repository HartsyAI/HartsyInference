using System.Collections.Concurrent;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Models.Dexter1;

/// <summary>Turns the task text and the time markers of a Dexter-1 prefix into token ids with the checkpoint's own tokenizer
/// (<c>processor/tokenizer.json</c>). It only produces ids; the prefix itself is laid out by <see cref="DexterPrefixLayoutBuilder"/>.</summary>
public sealed class DexterPromptTokenizer
{
    private const string VisionStartToken = "<|vision_start|>";
    private const string VisionEndToken = "<|vision_end|>";

    private readonly ILlmTokenizer _tokenizer;
    private readonly ConcurrentDictionary<string, int[]> _markers = new(StringComparer.Ordinal);

    /// <param name="tokenizer">A byte-level BPE tokenizer that knows the two vision marker tokens.</param>
    /// <exception cref="InvalidDataException">The tokenizer has no <c>&lt;|vision_start|&gt;</c> or <c>&lt;|vision_end|&gt;</c> token.</exception>
    public DexterPromptTokenizer(ILlmTokenizer tokenizer)
    {
        _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
        VisionStartId = tokenizer.SpecialId(VisionStartToken)
            ?? throw new InvalidDataException($"The tokenizer has no '{VisionStartToken}' token, so it is not a Dexter-1 tokenizer.");
        VisionEndId = tokenizer.SpecialId(VisionEndToken)
            ?? throw new InvalidDataException($"The tokenizer has no '{VisionEndToken}' token, so it is not a Dexter-1 tokenizer.");
    }

    /// <summary>Id of the token that opens an image in the prefix.</summary>
    public int VisionStartId { get; }

    /// <summary>Id of the token that closes an image in the prefix.</summary>
    public int VisionEndId { get; }

    /// <summary>Opens the tokenizer of a checkpoint folder (<c>processor/tokenizer.json</c>).</summary>
    /// <exception cref="FileNotFoundException">The file is missing.</exception>
    public static DexterPromptTokenizer Open(string checkpointFolder)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointFolder);
        string path = Path.Combine(checkpointFolder, "processor", "tokenizer.json");
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"The Dexter checkpoint has no '{path}'.", path);
        }
        using FileStream stream = File.OpenRead(path);
        return new DexterPromptTokenizer(HfTokenizerJson.LoadByteLevelBpe(stream));
    }

    /// <summary>The ids of a task text as the checkpoint's preprocessor makes them: a newline is added when the text does not end with one,
    /// and no begin or end token is added. Text that spells a special token (<c>&lt;|im_end|&gt;</c>) becomes that token, as the Hugging Face
    /// tokenizer does.</summary>
    /// <exception cref="ArgumentException">The task is empty.</exception>
    public int[] Task(string task)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(task);
        return _tokenizer.Encode(task.EndsWith('\n') ? task : task + "\n", addSpecial: true);
    }

    /// <summary>The ids of a time marker text (<see cref="DexterTimestamp.Format"/>), kept for the next time the same marker comes up.</summary>
    /// <exception cref="InvalidDataException">The tokenizer produced no ids for the marker.</exception>
    public IReadOnlyList<int> Marker(string text)
    {
        ArgumentException.ThrowIfNullOrEmpty(text);
        if (!_markers.TryGetValue(text, out int[]? ids))
        {
            ids = _tokenizer.Encode(text, addSpecial: true);
            if (ids.Length == 0)
            {
                throw new InvalidDataException($"The tokenizer produced no ids for the time marker '{text}'.");
            }
            _markers[text] = ids;
        }
        return ids;
    }

    /// <summary>A prefix layout builder whose markers and image brackets come from this tokenizer.</summary>
    public DexterPrefixLayoutBuilder LayoutBuilder(DexterConfig config) => new(config, VisionStartId, VisionEndId, Marker);
}

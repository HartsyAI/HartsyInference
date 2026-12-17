using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The tokenizer a Qwen4 family GGUF carries (<c>tokenizer.ggml.*</c>), read the way a decision model reads a release's: the pre-tokenizer pattern of
/// <see cref="Qwen4ChatEncoder.PreTokenPattern"/> and no Unicode normalisation, as in the release's python (<see cref="Qwen4ReleaseTokenizer"/>), where the generic GGUF
/// reader puts text in normal form C for the <c>qwen4</c> pre-tokenizer name. The converter writes the release's unused special slots as <c>[PAD&lt;id&gt;]</c> of the
/// "unused" type; the release names them <c>&lt;|reserved_token_&lt;id&gt;|&gt;</c> and treats each as a control token, so they are read back as that: a request carrying
/// one is refused exactly as it is on the release (<see cref="Qwen4ReleaseTokenizer"/>).</summary>
internal static class Qwen4GgufTokenizer
{
    private const int ControlType = 3, UnusedType = 5;

    /// <exception cref="InvalidDataException">The file has no vocabulary or no merges.</exception>
    public static GgufTokenizer Load(GgufMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        string[] tokens = metadata.GetStringArray("tokenizer.ggml.tokens") ?? throw new InvalidDataException("The GGUF has no embedded tokenizer (tokenizer.ggml.tokens).");
        string[] merges = metadata.GetStringArray("tokenizer.ggml.merges") ?? throw new InvalidDataException("The GGUF has no BPE merges (tokenizer.ggml.merges).");
        int[]? types = metadata.GetIntArray("tokenizer.ggml.token_type");
        if (types is not null)
        {
            tokens = [.. tokens];
            types = [.. types];
            for (int id = 0; id < tokens.Length && id < types.Length; id++)
            {
                if (types[id] == UnusedType && tokens[id].StartsWith("[PAD", StringComparison.Ordinal))
                {
                    tokens[id] = $"<|reserved_token_{id}|>";
                    types[id] = ControlType;
                }
            }
        }
        int? eos = metadata.ContainsKey("tokenizer.ggml.eos_token_id") ? (int)metadata.GetUInt32("tokenizer.ggml.eos_token_id") : null;
        return new GgufTokenizer(tokens, merges, types, bosId: null, eos, extraStopIds: null,
            Qwen4ChatEncoder.PreTokenPattern, ignoreMerges: false, normalizeNfc: false);
    }
}

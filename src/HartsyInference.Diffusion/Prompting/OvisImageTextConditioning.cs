using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Diffusion.Prompting;

/// <summary>Ovis-Image text conditioning, as diffusers' <c>OvisImagePipeline._get_ovis_prompt_embeds</c> builds it: the prompt follows a fixed
/// description sentence inside one Qwen3 user turn (<c>enable_thinking=False</c>, so the assistant turn opens with an empty think block),
/// the tokens are cut at <see cref="WindowTokens"/>, a Qwen3 encoder returns its post-norm last hidden state, the first
/// <see cref="SkippedRows"/> rows are dropped and the rest is zero-padded to <see cref="PromptRows"/> rows. The DiT always sees
/// <see cref="PromptRows"/> text rows (padded rows are zero, which its context norm and projection turn into the projection bias).
/// <para>The 28 dropped rows are the turn opener and the sentence up to "background"; the first kept row is the sentence's final
/// <c>:</c> token, not the prompt's first word. That is upstream's hard-coded <c>user_prompt_begin_id</c>, kept as is.</para></summary>
public static class OvisImageTextConditioning
{
    /// <summary>The sentence every prompt follows (diffusers' <c>system_prompt</c>, sent as part of the user turn).</summary>
    public const string DescriptionPrefix =
        "Describe the image by detailing the color, quantity, text, shape, size, texture, spatial relationships of the objects and background: ";

    /// <summary>Text rows the DiT receives (upstream's <c>max_sequence_length</c>).</summary>
    public const int PromptRows = 256;

    /// <summary>Leading hidden-state rows dropped (upstream's <c>user_prompt_begin_id</c>).</summary>
    public const int SkippedRows = 28;

    /// <summary>Token window the template and prompt are truncated to before encoding.</summary>
    public const int WindowTokens = PromptRows + SkippedRows;

    /// <summary>A Qwen3 tokenizer sized for Ovis-Image's window. It pads with <c>&lt;|endoftext|&gt;</c> and truncates from the right, as the upstream tokenizer call does.</summary>
    public static Qwen3Tokenizer CreateTokenizer() => new(WindowTokens);

    /// <summary>The ids of the template around <paramref name="prompt"/> and the count before right-padding (at most <see cref="WindowTokens"/>).</summary>
    public static (int[] TokenIds, int RealLength) Tokenize(Qwen3Tokenizer tokenizer, string prompt)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        return tokenizer.EncodeChatWithLength(DescriptionPrefix + (prompt ?? string.Empty), includeThinkBlock: true);
    }

    /// <summary>Encodes <paramref name="prompt"/> into the DiT's text rows: an F32 tensor <c>[1, PromptRows, hidden]</c>.</summary>
    /// <remarks>Only the real tokens run through the encoder. It is causal and the upstream pad rows are multiplied by a zero mask
    /// afterwards, so skipping them gives the same rows without running the encoder over padding.</remarks>
    public static Tensor Encode(IBackend backend, LlamaStyleEncoder encoder, Qwen3Tokenizer tokenizer, string prompt)
    {
        (int[] ids, int realLength) = Tokenize(tokenizer, prompt);
        return EncodeTokens(backend, encoder, ids.AsSpan(0, realLength).ToArray());
    }

    /// <summary>The same as <see cref="Encode"/> from already tokenized, unpadded ids.</summary>
    public static Tensor EncodeTokens(IBackend backend, LlamaStyleEncoder encoder, int[] realTokenIds)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(realTokenIds);
        if (realTokenIds.Length > WindowTokens)
            throw new ArgumentException($"Ovis-Image encodes at most {WindowTokens} tokens (the template plus {PromptRows} of prompt); got {realTokenIds.Length}.", nameof(realTokenIds));
        if (realTokenIds.Length <= SkippedRows)
            throw new InvalidOperationException($"Ovis-Image's template produced {realTokenIds.Length} tokens; at least {SkippedRows + 1} are needed.");

        using Tensor hidden = encoder.Encode(backend, [realTokenIds]);
        int hiddenSize = (int)hidden.Shape[2];
        int kept = realTokenIds.Length - SkippedRows;
        Tensor rows = new(new TensorShape(1, PromptRows, hiddenSize), DType.F32);
        Span<float> destination = rows.AsSpan<float>();
        destination.Clear();
        hidden.AsReadOnlySpan<float>().Slice(SkippedRows * hiddenSize, kept * hiddenSize).CopyTo(destination);
        return rows;
    }
}

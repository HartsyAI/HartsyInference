namespace HartsyInference.Engine.Requests;

/// <summary>The non-streaming result of a text generation: the full text, why it stopped, token counts, and an optional native tool call the model emitted instead of finishing.</summary>
public sealed record TextResult
{
    /// <summary>The generated text: the answer alone when the model reasoned first (see <see cref="Reasoning"/>).</summary>
    public required string Text { get; init; }

    /// <summary>The reasoning the model wrote before its answer when its prompt ended inside a think block; empty otherwise. A reply that ran out
    /// of tokens mid-reasoning keeps its partial reasoning here with <see cref="Stop"/> = <see cref="StopReason.Length"/> and an empty
    /// <see cref="Text"/>. A reply that ends with end-of-sequence while still inside its reasoning keeps that reasoning here, with an empty
    /// <see cref="Text"/> and the normal stop.</summary>
    public string Reasoning { get; init; } = "";

    /// <summary>The model's reply as written, when <see cref="Text"/> is that reply cleaned (an image-to-SVG model's reply is rebuilt from an
    /// allow-list); null when <see cref="Text"/> is the reply itself.</summary>
    public string? RawText { get; init; }

    /// <summary>What the cleaning left out of <see cref="Text"/> or did to it, one line per kind; null or empty when it changed nothing.</summary>
    public IReadOnlyList<string>? Removed { get; init; }

    /// <summary>Why generation stopped.</summary>
    public StopReason Stop { get; init; } = StopReason.Stop;

    /// <summary>Prompt token count.</summary>
    public int PromptTokens { get; init; }

    /// <summary>Generated token count.</summary>
    public int CompletionTokens { get; init; }

    /// <summary>The last native tool call the model emitted; null when it produced plain text. Equal to the last of <see cref="ToolCalls"/>.</summary>
    public NativeToolCall? ToolCall { get; init; }

    /// <summary>Every native tool call the model emitted, in order; null or empty when it produced plain text.</summary>
    public IReadOnlyList<NativeToolCall>? ToolCalls { get; init; }

    /// <summary>Prefill wall time in milliseconds (prompt processing up to the first token); 0 when the path did not time it.</summary>
    public double PrefillMilliseconds { get; init; }

    /// <summary>Decode wall time in milliseconds (the tokens after the first); 0 when the path did not time it.</summary>
    public double DecodeMilliseconds { get; init; }

    /// <summary>Prompt tokens a reused prefix (the prompt cache) supplied, so the prefill did not run them; 0 when nothing was reused.</summary>
    public int CachedPromptTokens { get; init; }

    /// <summary>True when the reply ended inside a tool call that never closed (the token limit cut it while the model wrote the call):
    /// what the model
    /// wrote for that call, from its open marker on, is the end of <see cref="Text"/>, and the call is not in <see cref="ToolCalls"/>.
    /// <see cref="Stop"/>
    /// keeps its reason (<see cref="StopReason.Length"/> for a token-limit cut; <see cref="StopReason.ToolCall"/> when earlier calls
    /// completed).</summary>
    public bool ToolCallTruncated { get; init; }

    /// <summary>The token counts and timings as a <see cref="TextUsage"/>, which defines the rates.</summary>
    public TextUsage Usage => new(PromptTokens, CompletionTokens, CachedPromptTokens)
    {
        PrefillMilliseconds = PrefillMilliseconds, DecodeMilliseconds = DecodeMilliseconds, ToolCallTruncated = ToolCallTruncated,
    };

    /// <summary>One entry per completion token when <see cref="TextRequest.ReturnTokenScores"/> or <see cref="TextRequest.ForcedTokenIds"/>
    /// asked for them; null otherwise.</summary>
    public IReadOnlyList<TokenLogProb>? TokenScores { get; init; }
}

/// <summary>A completion token's natural-log probability under the raw logits, with the most likely token at that position.</summary>
public readonly record struct TokenLogProb(int TokenId, float LogProb, int TopTokenId, float TopLogProb);

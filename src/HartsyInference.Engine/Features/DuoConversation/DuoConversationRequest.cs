using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>What a Duo conversation opens with: the release, the assistant (portrait and description), the render settings, how the Intent is
/// stored and placed, and the user-speech recogniser. Unset render settings take the release recipe's defaults.</summary>
public sealed record DuoConversationRequest
{
    /// <summary>Most tokens a conversation's Intent context may hold. Its F32 KV cache is allocated whole at open: 512 KiB per token for the
    /// 32B Intent, 16 GiB at this limit.</summary>
    public const int MaxIntentTokensLimit = 32_768;

    /// <summary>Most tokens the Intent may decode per chunk.</summary>
    public const int MaxNewTokensLimit = 1024;

    /// <summary>The Duo release: a model id (<c>duo-v1-causal</c>, <c>duo-v1-2-causal</c>, <c>duo-v1-distill</c>) with the release folder as its
    /// local path. The folder holds <c>realization/</c>, <c>codec/</c>, <c>intent/</c> and <c>intent_adapter/</c>.</summary>
    public required ModelSpec Model { get; init; }

    /// <summary>The assistant's portrait.</summary>
    public required ImageData Portrait { get; init; }

    /// <summary>The assistant's description: appearance, setting and manner, as the Intent's system prompt takes it.</summary>
    public required string Description { get; init; }

    /// <summary>Output width; null takes the recipe's (576).</summary>
    public int? Width { get; init; }

    /// <summary>Output height; null takes the recipe's (768).</summary>
    public int? Height { get; init; }

    /// <summary>Denoise steps per block; null takes the release's own count.</summary>
    public int? Steps { get; init; }

    /// <summary>History window in frames, counting the current block.</summary>
    public int WindowFrames { get; init; } = 51;

    public long Seed { get; init; }

    /// <summary>Most tokens the Intent decodes per chunk (upstream 128).</summary>
    public int MaxNewTokens { get; init; } = 128;

    /// <summary>Most tokens the Intent's context holds; the conversation ends when it is full. Its KV cache is allocated for all of them at open
    /// (2 GiB for the 32B Intent at the default), and the split plans its stages for it.</summary>
    public int MaxIntentTokens { get; init; } = 4096;

    /// <summary>A GGUF block type for the Intent decoder's projections (<c>Q6_K</c> on a 24 GB card with a second device); null keeps BF16.</summary>
    public DType? IntentQuant { get; init; }

    /// <summary>Where the re-quantized Intent weights are cached; required with <see cref="IntentQuant"/>.</summary>
    public string? IntentQuantCache { get; init; }

    /// <summary>Devices the Intent's layers are split over after the engine's own (<c>cuda:1</c>); empty keeps it on one device.</summary>
    public IReadOnlyList<string> IntentExtraDevices { get; init; } = [];

    /// <summary>Layers per Intent device, the engine's device first; null splits by free memory.</summary>
    public IReadOnlyList<int>? IntentStageLayers { get; init; }

    /// <summary>A still image of the user shown to the Intent as every chunk's video; null shows mid-grey. Duo was trained on the user's
    /// camera.</summary>
    public ImageData? UserImage { get; init; }

    /// <summary>The recogniser's files for spoken turns, resolved by <see cref="Services.DuoSpeechSelection"/>: for Whisper an id
    /// (<c>whisper:base</c>, found only under the models root) or a checkpoint folder; for Qwen3-ASR the release's speech folder. Null takes
    /// typed turns only. Nothing is downloaded.</summary>
    public string? SpeechModel { get; init; }

    /// <summary>The recogniser: <c>whisper</c> (null, the default) or <c>qwen3-asr</c>. It needs <see cref="SpeechModel"/>.</summary>
    public string? SpeechEngine { get; init; }

    /// <summary>Where <c>qwen3-asr</c> runs: one device, or the recogniser's and the forced aligner's separated by a comma (<c>0,cpu</c>). Each is
    /// an ordinal of the engine's GPU kind (<c>1</c>), <c>cuda:N</c>, <c>vulkan:N</c> or <c>cpu</c>. Null runs it on the engine's device, as
    /// Whisper always runs. The memory plan counts it on the device it sits on.</summary>
    public string? SpeechDevice { get; init; }

    /// <summary>A voice clip for the assistant. Duo v1 has no voice input, so a request that sets it is refused.</summary>
    public AudioClip? Voice { get; init; }

    public DuoConversationOptions Options { get; init; } = new();

    /// <summary>Why the request's numbers are out of range, or null.</summary>
    public string? Refusal()
    {
        if (MaxIntentTokens < 64 || MaxIntentTokens > MaxIntentTokensLimit)
        {
            return $"MaxIntentTokens must be 64 to {MaxIntentTokensLimit}; got {MaxIntentTokens}.";
        }
        if (MaxNewTokens < 1 || MaxNewTokens > MaxNewTokensLimit)
        {
            return $"MaxNewTokens must be 1 to {MaxNewTokensLimit}; got {MaxNewTokens}.";
        }
        return MaxNewTokens >= MaxIntentTokens ? "MaxNewTokens must be below MaxIntentTokens." : null;
    }
}

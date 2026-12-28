using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>One prepared text-to-speech job: the request knobs plus the voice reference materialized in the forms the descriptors consume — mono 24 kHz samples, a temp WAV path for pipelines that take a file, and the raw clip for pipelines that need their own sample rate.</summary>
internal sealed record TtsJob
{
    /// <summary>The text to speak.</summary>
    internal required string Text { get; init; }

    /// <summary>Admit a Kyutai cache miss at the voice's actual length before transposing the embedding.</summary>
    internal Action<int>? BeforeKyutaiVoice { get; init; }

    /// <summary>Admit the actual voice length and scheduled frame capacity before Kyutai conditioning and KV allocation.</summary>
    internal Action<int, int>? BeforeKyutaiGenerate { get; init; }

    /// <summary>Retire the overlapping conditioning, cross-attention and self-attention claims as each phase completes.</summary>
    internal Action<int>? KyutaiCrossReady { get; init; }
    internal Action<int>? KyutaiSelfReady { get; init; }

    /// <summary>Retire decoder scratch before the output waits for a listener. Zero frames means generation ended.</summary>
    internal Action<int>? KyutaiDecoded { get; init; }

    /// <summary>Admit the generated frame count before bulk Mimi decoding. Streaming uses bounded chunks instead.</summary>
    internal Action<int>? BeforeKyutaiDecode { get; init; }

    /// <summary>Readmit a streamed Mimi chunk using the actual number of cached transformer rows.</summary>
    internal Action<int, int>? BeforeKyutaiChunk { get; init; }

    /// <summary>Transcript of the reference clip, for models that align against it (e.g. F5).</summary>
    internal string RefText { get; init; } = "";

    /// <summary>The raw voice reference, for descriptors that decode it at their own rate (NeuTTS 16 kHz, GPT-SoVITS 16/32 kHz).</summary>
    internal AudioClip? Reference { get; init; }

    /// <summary>Voice-reference samples at 24 kHz, or null when no reference was supplied.</summary>
    internal float[]? ReferenceMono24k { get; init; }

    /// <summary>Temp 24 kHz mono WAV of the reference, for models that take a file path (e.g. VibeVoice).</summary>
    internal string? ReferenceWavPath { get; init; }

    /// <summary>Voice references beyond <see cref="Reference"/> (see <c>SpeechRequest.References</c>); empty when none.</summary>
    internal IReadOnlyList<SpeechTurn> References { get; init; } = [];

    /// <summary>Earlier turns of the conversation, oldest first (see <c>SpeechRequest.History</c>); empty when none.</summary>
    internal IReadOnlyList<SpeechTurn> History { get; init; } = [];

    /// <summary>Receives the turns the job produced, for a model that revises takes; null when the caller does not want them.</summary>
    internal Action<IReadOnlyList<SpeechTurn>>? TurnSink { get; init; }

    /// <summary>Long-text chunk size in words (see <c>SpeechRequest.ChunkWords</c>); null synthesizes in one pass.</summary>
    internal int? ChunkWords { get; init; }

    /// <summary>Built-in voice name; null/empty is the model's default.</summary>
    internal string? Voice { get; init; }

    /// <summary>Speaking-rate multiplier; null is the model default.</summary>
    internal double? Speed { get; init; }

    /// <summary>Chatterbox expressiveness; null is the config default.</summary>
    internal double? Exaggeration { get; init; }

    /// <summary>F5 flow-matching steps (NFE); null is the model default.</summary>
    internal int? NfeStep { get; init; }

    /// <summary>Classifier-free guidance strength; null is the model default.</summary>
    internal double? CfgScale { get; init; }

    /// <summary>Loudness-normalize the output (Fish-Speech). Null uses the model default.</summary>
    internal bool? NormalizeLoudness { get; init; }

    /// <summary>Speaker identity for models that take a numeric speaker slot (CSM's <c>speaker</c>).</summary>
    internal int? SpeakerId { get; init; }

    /// <summary>Sampling temperature; null is the model default.</summary>
    internal double? Temperature { get; init; }

    /// <summary>Bark's coarse/waveform temperature; null is the model default.</summary>
    internal double? WaveformTemperature { get; init; }

    /// <summary>Nucleus sampling threshold; null is the model default.</summary>
    internal double? TopP { get; init; }

    /// <summary>Top-K cutoff (Dia: cfg_filter_top_k); null is the model default.</summary>
    internal int? TopK { get; init; }

    /// <summary>Max tokens to generate; null is the model default.</summary>
    internal int? MaxTokens { get; init; }

    /// <summary>8-way emotion vector in the reading model's own order (Zonos / IndexTTS-2); null is the model default.</summary>
    internal IReadOnlyList<double>? Emotion { get; init; }

    /// <summary>IndexTTS-2 emotion-reference clip; null uses the voice reference's own emotion.</summary>
    internal AudioClip? EmotionReference { get; init; }

    /// <summary>IndexTTS-2 emotion strength 0–1; null is 1.</summary>
    internal double? EmotionAlpha { get; init; }

    /// <summary>IndexTTS-2 free-text emotion description; null/empty when unused.</summary>
    internal string? EmotionText { get; init; }

    /// <summary>IndexTTS-2: classify <see cref="Text"/> itself for emotion.</summary>
    internal bool EmotionFromText { get; init; }

    /// <summary>Zonos speaking rate in phonemes per second; null is the model default.</summary>
    internal double? SpeakingRate { get; init; }

    /// <summary>Zonos pitch standard deviation; null is the model default.</summary>
    internal double? PitchStd { get; init; }

    /// <summary>AuK instruction (see <c>SpeechRequest.Instruction</c>); null/empty means zero-shot cloning of <see cref="Text"/>.</summary>
    internal string? Instruction { get; init; }

    /// <summary>Output length in seconds for models that cannot infer it; null lets the model decide.</summary>
    internal double? DurationSeconds { get; init; }

    /// <summary>Sampling seed; 0 leaves it unset.</summary>
    internal int Seed { get; init; }

    /// <summary>Stops the job; a model that checks it between its stages (Kokoro) throws at the next one, the rest
    /// finish the call they started.</summary>
    internal CancellationToken Cancel { get; init; }
}

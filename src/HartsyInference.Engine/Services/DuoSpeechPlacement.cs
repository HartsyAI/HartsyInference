using HartsyInference.Core.Backends;

namespace HartsyInference.Engine.Services;

/// <summary>The backends a conversation's recogniser runs on: the recogniser's and the forced aligner's, which may be one. The conversation service
/// owns any it made beside the engine's.</summary>
internal sealed record DuoSpeechPlacement(IBackend Recognizer, IBackend Aligner)
{
    /// <summary>Both backends on the engine's own device.</summary>
    public static DuoSpeechPlacement On(IBackend backend) => new(backend, backend);

    /// <summary>The distinct devices the recogniser places weights on, recogniser first.</summary>
    public IReadOnlyList<IBackend> Devices => Recognizer.Device == Aligner.Device ? [Recognizer] : [Recognizer, Aligner];
}

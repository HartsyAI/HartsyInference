using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Typed audio-effects surface: stem separation (Demucs, DeFormer) and speech enhancement (Resemble-Enhance).</summary>
public interface IFxService
{
    /// <summary>Separates stereo float PCM at the variant's sample rate in source order, opening only the supplied local file.</summary>
    (float[] Left, float[] Right)[] SeparateLocal(StemSeparatorInfo separator, string checkpoint, float[] left, float[] right,
        CancellationToken cancel = default) => throw new NotSupportedException("Local float separation is unavailable.");

    /// <summary>Separates the mix in <paramref name="request"/> into stems.</summary>
    Task<StemsResult> SeparateAsync(ModelSpec spec, FxSeparateRequest request, CancellationToken cancel = default);

    /// <summary>Enhances the audio in <paramref name="request"/>.</summary>
    Task<AudioResult> EnhanceAsync(ModelSpec spec, FxEnhanceRequest request, CancellationToken cancel = default);
}

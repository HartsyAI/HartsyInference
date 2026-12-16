using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The stage that writes a song's plan, score and music tokens.</summary>
internal interface IAceFlashWriter : IDisposable
{
    /// <summary>Every tensor the backend multiplies with.</summary>
    IEnumerable<Tensor> EnumerateWeights();

    /// <summary>Writes one song, see <see cref="AceFlashSongWriter.Write"/>.</summary>
    AceFlashSong Write(IBackend backend, AceFlashSongRequest request, Action<AceFlashStage, int, int>? progress, CancellationToken cancel);
}

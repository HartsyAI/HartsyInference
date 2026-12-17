using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Models;

/// <summary>Continuous audio-latent decoder (VAE decoder half): latents <c>[B, latent_dim, T]</c> → PCM <c>[B, channels, T · hop]</c>.</summary>
/// <remarks>Lets pipelines in one package (e.g. ACE-Step 1.5 in Diffusion) decode through a codec that lives in
/// another (Oobleck in Audio) without a cross-package reference — the composition root wires the concrete VAE in.</remarks>
public interface IAudioLatentDecoder
{
    /// <summary>Latent frames a decode in parts starts each part with; a smaller figure is used on the way down when the device refuses a part.</summary>
    const int DefaultPartFrames = 1024;

    /// <summary>Decodes latents <c>[B, latent_dim, T]</c> to PCM <c>[B, audio_channels, T · hop]</c> in ≈[-1, 1].</summary>
    Tensor Decode(IBackend backend, Tensor latent);

    /// <summary>Decodes like <see cref="Decode"/> but in parts of at most <paramref name="coreFrames"/> latent frames when the decoder can, so the
    /// device holds one part's activations rather than the song's. The default is one part. <paramref name="cancel"/> is checked before each part;
    /// <paramref name="onPart"/> gets (done, total) after each. The two make a fraction: the unit is the decoder's own and may change when a part is refused.</summary>
    Tensor DecodeInParts(IBackend backend, Tensor latent, int coreFrames, CancellationToken cancel, Action<int, int>? onPart)
    {
        cancel.ThrowIfCancellationRequested();
        Tensor audio = Decode(backend, latent);
        onPart?.Invoke(1, 1);
        return audio;
    }

    /// <summary>Enumerates weight tensors for GPU preload/free pairing.</summary>
    IEnumerable<Tensor> EnumerateWeights();
}

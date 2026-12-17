using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Core.Models;

/// <summary>Encode half of a waveform VAE: PCM <c>[B, channels, T]</c> → deterministic latent mean <c>[B, latent_dim, T / hop]</c>.</summary>
/// <remarks>Pipelines test their <see cref="IAudioLatentDecoder"/> for this interface when they also need
/// conditioning latents (e.g. ACE-Step 1.5's silence/reference-audio encode) — encode-capable codecs (Oobleck
/// with encoder weights) implement both.</remarks>
public interface IAudioLatentEncoder
{
    /// <summary>False when the loaded checkpoint is decode-only (no encoder weights).</summary>
    bool CanEncode { get; }

    /// <summary>PCM channel count the encoder expects (1 = mono, 2 = stereo).</summary>
    int AudioChannels { get; }

    /// <summary>Encodes PCM <c>[B, channels, T]</c> (T a multiple of the hop) to the latent mean <c>[B, latent_dim, T / hop]</c> — the distribution mode, the convention diffusion conditioning uses.</summary>
    Tensor EncodeMode(IBackend backend, Tensor pcm);

    /// <summary>Encodes like <see cref="EncodeMode"/> but in parts of at most <paramref name="coreFrames"/> latent frames when the encoder can, so the device
    /// holds one part's activations rather than the song's. The default is one part. <paramref name="cancel"/> is checked before each part;
    /// <paramref name="onPart"/> gets (done, total) after each. The two make a fraction: the unit is the encoder's own and may change when a part is refused.</summary>
    Tensor EncodeInParts(IBackend backend, Tensor pcm, int coreFrames, CancellationToken cancel, Action<int, int>? onPart)
    {
        cancel.ThrowIfCancellationRequested();
        Tensor latent = EncodeMode(backend, pcm);
        onPart?.Invoke(1, 1);
        return latent;
    }
}

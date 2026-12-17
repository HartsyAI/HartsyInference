using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Models;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Codecs.Oobleck;

/// <summary>Oobleck waveform VAE (Stability AI's Stable-Audio autoencoder; diffusers <c>AutoencoderOobleck</c>) — continuous 64-d latents at <c>sample_rate / hop</c> Hz ↔ stereo PCM.</summary>
/// <remarks>
/// Consumers: ACE-Step 1.5 (48 kHz, 25 Hz latents — <see cref="OobleckConfig.AceStep15"/>),
/// Stable Audio Open, and LTX-2's audio track.
///
/// <para>Weights load from the diffusers safetensors layout (<c>encoder.*</c> / <c>decoder.*</c>,
/// weight-normed convs as <c>weight_g</c>/<c>weight_v</c> fused at load, logscale snake params
/// exponentiated at load). Decode-only checkpoints (no <c>encoder.*</c> keys) are accepted —
/// <see cref="EncodeMode"/> then throws. <b>Numerics are validation-pending vs the Python
/// reference</b> (no weights in this environment); structure and shapes are CPU-tested.</para></remarks>
public sealed class OobleckVae : IAudioLatentDecoder, IAudioLatentEncoder, IDisposable
{
    private readonly OobleckConfig _config;
    private readonly OobleckDecoder _decoder;
    private readonly List<IDisposable> _owned = [];
    private OobleckEncoder? _encoder;
    private int _disposed;

    public OobleckVae(OobleckConfig config)
    {
        _config = config;
        _decoder = new OobleckDecoder(config, "decoder");
    }

    /// <summary>Latent dimensionality (decoder input channels).</summary>
    public int LatentDim => _config.DecoderInputChannels;

    /// <summary>Samples per latent frame.</summary>
    public int HopLength => _config.HopLength;

    /// <summary>True once encoder weights were found and loaded (needed for <see cref="EncodeMode"/>).</summary>
    public bool HasEncoder => _encoder is not null;

    /// <summary>Interface alias of <see cref="HasEncoder"/>.</summary>
    public bool CanEncode => _encoder is not null;

    /// <summary>PCM channel count (1 = mono, 2 = stereo).</summary>
    public int AudioChannels => _config.AudioChannels;

    /// <summary>Loads decoder (always) and encoder (when its keys are present) from a diffusers-layout weight dict. The fused and
    /// exponentiated tensors are owned copies, freed by <see cref="Dispose"/>; the tensors in <paramref name="w"/> stay the caller's.
    /// A load that throws frees what it built and leaves this instance disposed.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w)
    {
        ThrowIfDisposed();
        try
        {
            _decoder.LoadWeights(w, _owned);
            if (w.ContainsKey("encoder.layers.0.weight_g"))
            {
                _encoder = new OobleckEncoder(_config, "encoder");
                _encoder.LoadWeights(w, _owned);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>Decodes latents <c>[B, latent_dim, T]</c> → PCM <c>[B, audio_channels, T · hop]</c> in (approximately) <c>[-1, 1]</c> — the decoder has no output tanh, so callers should clamp when converting to integer sample formats.</summary>
    public Tensor Decode(IBackend backend, Tensor latent)
    {
        ThrowIfDisposed();
        if (latent.Shape.Rank != 3 || (int)latent.Shape[1] != _config.DecoderInputChannels)
            throw new ArgumentException(
                $"Expected latent [B, {_config.DecoderInputChannels}, T]; got {latent.Shape}.", nameof(latent));
        return _decoder.Forward(backend, latent, (int)latent.Shape[0], (int)latent.Shape[2]);
    }

    /// <summary>Frames of latent <see cref="DecodeTiled"/> finishes per tile, and the context it keeps either side.
    /// Both match the release's own <c>decode_core_frames</c> / <c>decode_halo_frames</c>.</summary>
    public const int DefaultCoreFrames = IAudioLatentDecoder.DefaultPartFrames;

    /// <summary>The smallest core a decode falls back to when the device refuses a larger part.</summary>
    public const int MinCoreFrames = OobleckParts.MinCoreFrames;

    /// <summary><inheritdoc cref="DefaultCoreFrames" path="/summary"/></summary>
    public const int DefaultHaloFrames = 16;

    /// <summary>Frames per tile for a decode that wants to keep the device working set small. A tile of different length sums its convolutions in a different order, so the samples agree with the larger tile within float rounding, not bit for bit.</summary>
    public const int LowMemoryCoreFrames = 512;

    /// <summary>The tile core to decode with: <see cref="LowMemoryCoreFrames"/> when <paramref name="lowMemory"/>, else <see cref="DefaultCoreFrames"/>.</summary>
    public static int CoreFramesFor(bool lowMemory) => lowMemory ? LowMemoryCoreFrames : DefaultCoreFrames;

    /// <summary>Upper bound on the device activation bytes decoding <paramref name="frames"/> latent frames at <paramref name="coreFrames"/> and
    /// <paramref name="haloFrames"/> holds at once: one full tile, or the whole song when it is no longer than a core. The weights are not included.</summary>
    public long TileActivationBytes(long frames, int coreFrames, int haloFrames)
        => _config.DecodeActivationBytes(frames <= coreFrames ? frames : Math.Min(frames, coreFrames + 2L * haloFrames));

    /// <summary>Decodes in bounded tiles — same result as <see cref="Decode"/>, but peak activation memory is set by
    /// the tile rather than by the song. The overload with a cancel token checks it before each tile;
    /// the one with <c>onTile</c> also gets (tiles done, tiles total) after each one.</summary>
    /// <remarks><para>The halo is what makes each tile's core <b>exact</b> rather than blended: every output sample
    /// in a core has its whole input support inside that tile, so there is no crossfade, no boundary smoothing and
    /// no seam — tiled and whole-song decodes agree sample for sample. That is also why this is safe to make the
    /// default: it changes memory, never numerics.</para>
    /// <para>Alignment is exact and independent of padding: a transpose conv maps input <c>i</c> to outputs
    /// <c>i·s + j − p</c>, so a tile starting at frame <c>left</c> produces output whose sample 0 is the whole
    /// song's sample <c>left · HopLength</c>, and that composes through the stack. Lengths are <b>not</b> a plain
    /// multiple though — see <see cref="OobleckConfig.DecodedLength"/>, which YuE2's odd stride makes 64 samples
    /// short — so the last tile ends where the whole decode ends rather than at a round boundary.</para></remarks>
    public Tensor DecodeTiled(IBackend backend, Tensor latent, int coreFrames = DefaultCoreFrames, int haloFrames = DefaultHaloFrames)
        => DecodeTiled(backend, latent, coreFrames, haloFrames, CancellationToken.None);

    /// <inheritdoc cref="DecodeTiled(IBackend, Tensor, int, int)"/>
    /// <param name="cancel">Checked before each tile.</param>
    public Tensor DecodeTiled(IBackend backend, Tensor latent, int coreFrames, int haloFrames, CancellationToken cancel)
        => DecodeTiled(backend, latent, coreFrames, haloFrames, cancel, onTile: null);

    /// <inheritdoc cref="DecodeTiled(IBackend, Tensor, int, int, CancellationToken)"/>
    /// <param name="onTile">Gets (tiles done, tiles total) after each tile; once the core has been made smaller, (frames done, frames total), so the fraction never goes back.</param>
    public unsafe Tensor DecodeTiled(IBackend backend, Tensor latent, int coreFrames, int haloFrames, CancellationToken cancel,
        Action<int, int>? onTile)
    {
        ThrowIfDisposed();
        cancel.ThrowIfCancellationRequested();
        if (latent.Shape.Rank != 3 || (int)latent.Shape[1] != _config.DecoderInputChannels)
            throw new ArgumentException(
                $"Expected latent [B, {_config.DecoderInputChannels}, T]; got {latent.Shape}.", nameof(latent));
        if (coreFrames < 1)
            throw new ArgumentOutOfRangeException(nameof(coreFrames), coreFrames, "A tile core must be at least one frame.");
        if (haloFrames < 0)
            throw new ArgumentOutOfRangeException(nameof(haloFrames), haloFrames, "A tile halo cannot be negative.");

        int batch = (int)latent.Shape[0], latentDim = _config.DecoderInputChannels, frames = (int)latent.Shape[2];
        int hop = _config.HopLength, channels = _config.AudioChannels;
        int total = checked((int)_config.DecodedLength(frames));
        return OobleckParts.Run(backend, "decode", frames, coreFrames, cancel, onTile,
            whole: () => Decode(backend, latent),
            allocate: () => new Tensor(new TensorShape(batch, channels, total), DType.F32),
            part: (audio, start, end) =>
            {
                float* destination = (float*)audio.DataPointer;
                float* source = (float*)latent.DataPointer;
                int left = Math.Max(0, start - haloFrames), right = Math.Min(frames, end + haloFrames);
                int span = right - left;

                using Tensor tile = new(new TensorShape(batch, latentDim, span), DType.F32);
                float* tileData = (float*)tile.DataPointer;
                for (int row = 0; row < batch * latentDim; row++)
                {
                    Buffer.MemoryCopy(source + (long)row * frames + left, tileData + (long)row * span,
                        (long)span * sizeof(float), (long)span * sizeof(float));
                }

                using Tensor decoded = Decode(backend, tile);
                int tileSamples = (int)decoded.Shape[2];
                // The final core runs to the end of the song, which the stack's edge loss leaves short of end·hop.
                int outStart = start * hop, outEnd = Math.Min(end * hop, total);
                int coreSamples = outEnd - outStart, cropStart = (start - left) * hop;
                if (cropStart + coreSamples > tileSamples)
                {
                    throw new InvalidOperationException(
                        $"An Oobleck tile of {span} frames decoded to {tileSamples} samples, too few to cover its "
                        + $"{coreSamples}-sample core at offset {cropStart}. Raise the halo.");
                }
                float* decodedData = (float*)decoded.DataPointer;
                for (int row = 0; row < batch * channels; row++)
                {
                    Buffer.MemoryCopy(decodedData + (long)row * tileSamples + cropStart,
                        destination + (long)row * total + outStart,
                        (long)coreSamples * sizeof(float), (long)coreSamples * sizeof(float));
                }
            });
    }

    /// <summary>Decodes in parts of at most <paramref name="coreFrames"/> frames, each with the context its samples need, so the result matches a whole
    /// decode while the device holds one part. When the device refuses a part, the finished parts stay and the rest continues with half the core down to
    /// <see cref="MinCoreFrames"/>; refused there too, it throws an <see cref="OutOfVramException"/> that <see cref="OutOfVramException.RetryCannotHelp"/> marks.</summary>
    /// <param name="coreFrames">The core size to start with.</param>
    public Tensor DecodeInParts(IBackend backend, Tensor latent, int coreFrames, CancellationToken cancel, Action<int, int>? onPart)
        => DecodeTiled(backend, latent, coreFrames, Math.Max(DefaultHaloFrames, _config.DecodeReachFrames()), cancel, onPart);

    /// <summary>Encodes like <see cref="EncodeMode"/> but in parts of at most <paramref name="coreFrames"/> latent frames, each read with the
    /// <see cref="OobleckConfig.EncodeReachFrames"/> of context it needs, so the result matches a whole encode while the device holds one part's activations. A source of one
    /// part is encoded whole, exactly as <see cref="EncodeMode"/> does. The source stays on the host; each part uploads its own slice. When the device refuses a
    /// part, the finished parts stay and the rest continues with half the core down to <see cref="MinCoreFrames"/>; refused there too, it throws an
    /// <see cref="OutOfVramException"/> that <see cref="OutOfVramException.RetryCannotHelp"/> marks.</summary>
    /// <param name="cancel">Checked before each part.</param>
    /// <param name="onPart">Gets (done, total) after each part, a fraction whose unit is the encoder's own: parts until a part is refused, frames after.</param>
    public unsafe Tensor EncodeInParts(IBackend backend, Tensor pcm, int coreFrames, CancellationToken cancel, Action<int, int>? onPart)
    {
        CheckEncodeInput(pcm);
        cancel.ThrowIfCancellationRequested();
        if (coreFrames < 1)
            throw new ArgumentOutOfRangeException(nameof(coreFrames), coreFrames, "A part core must be at least one frame.");

        int batch = (int)pcm.Shape[0], channels = _config.AudioChannels, half = _config.DecoderInputChannels;
        int hop = _config.HopLength, samples = (int)pcm.Shape[2], frames = samples / hop;
        int halo = _config.EncodeReachFrames();
        return OobleckParts.Run(backend, "encode", frames, coreFrames, cancel, onPart,
            whole: () => EncodeMode(backend, pcm),
            allocate: () => new Tensor(new TensorShape(batch, half, frames), DType.F32),
            part: (latent, start, end) =>
            {
                int left = Math.Max(0, start - halo), right = Math.Min(frames, end + halo);
                int span = (right - left) * hop;
                using Tensor slice = new(new TensorShape(batch, channels, span), DType.F32);
                float* source = (float*)pcm.DataPointer;
                float* sliceData = (float*)slice.DataPointer;
                for (int row = 0; row < batch * channels; row++)
                {
                    Buffer.MemoryCopy(source + (long)row * samples + (long)left * hop, sliceData + (long)row * span,
                        (long)span * sizeof(float), (long)span * sizeof(float));
                }

                using Tensor parameters = _encoder!.Forward(backend, slice, batch, span);
                int partFrames = (int)parameters.Shape[2], count = end - start, offset = start - left;
                if (partFrames != right - left)
                    throw new InvalidOperationException($"An Oobleck part of {right - left} frames encoded to {partFrames}.");
                float* parameterData = (float*)parameters.DataPointer;
                float* destination = (float*)latent.DataPointer;
                for (int b = 0; b < batch; b++)
                {
                    for (int channel = 0; channel < half; channel++)
                    {
                        Buffer.MemoryCopy(parameterData + ((long)b * parameters.Shape[1] + channel) * partFrames + offset,
                            destination + ((long)b * half + channel) * frames + start,
                            (long)count * sizeof(float), (long)count * sizeof(float));
                    }
                }
            });
    }

    private void CheckEncodeInput(Tensor pcm)
    {
        ThrowIfDisposed();
        if (_encoder is null)
            throw new InvalidOperationException("This Oobleck checkpoint has no encoder weights — decode-only.");
        if (pcm.Shape.Rank != 3 || (int)pcm.Shape[1] != _config.AudioChannels)
            throw new ArgumentException($"Expected PCM [B, {_config.AudioChannels}, T]; got {pcm.Shape}.", nameof(pcm));
        if (pcm.Shape[2] % _config.HopLength != 0)
            throw new ArgumentException($"PCM length {pcm.Shape[2]} must be a multiple of the hop ({_config.HopLength}).", nameof(pcm));
    }

    /// <summary>Encodes PCM <c>[B, audio_channels, T]</c> (T a multiple of <see cref="HopLength"/>) to the deterministic latent mean <c>[B, latent_dim, T / hop]</c> — diffusers' <c>latent_dist.mode()</c>, the convention ACE-Step and Stable Audio use for conditioning.</summary>
    public unsafe Tensor EncodeMode(IBackend backend, Tensor pcm)
    {
        CheckEncodeInput(pcm);
        Tensor parameters = _encoder!.Forward(backend, pcm, (int)pcm.Shape[0], (int)pcm.Shape[2]);
        try
        {
            // parameters = [B, 2·latent_dim, T_lat]; the mean is the first half of the channels.
            int batch = (int)parameters.Shape[0];
            int half = _config.DecoderInputChannels;
            int tLat = (int)parameters.Shape[2];
            Tensor mean = new(new TensorShape(batch, half, tLat), DType.F32);
            float* src = (float*)parameters.DataPointer;
            float* dst = (float*)mean.DataPointer;
            long perBatchSrc = (long)2 * half * tLat;
            long perBatchDst = (long)half * tLat;
            for (int b = 0; b < batch; b++)
                Buffer.MemoryCopy(src + b * perBatchSrc, dst + b * perBatchDst, perBatchDst * 4, perBatchDst * 4);
            return mean;
        }
        finally
        {
            parameters.Dispose();
        }
    }

    /// <summary>Enumerates all loaded weights for GPU preloading.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        ThrowIfDisposed();
        foreach (Tensor t in _decoder.EnumerateWeights()) yield return t;
        if (_encoder is not null)
            foreach (Tensor t in _encoder.EnumerateWeights()) yield return t;
    }

    /// <summary>The weights a <see cref="Decode"/> reads, without the encoder's: a decode stage uploads only these.</summary>
    public IEnumerable<Tensor> EnumerateDecoderWeights()
    {
        ThrowIfDisposed();
        return _decoder.EnumerateWeights();
    }

    /// <summary>The tensors this VAE built, for lifetime tests; they are disposed once <see cref="Dispose"/> ran.</summary>
    internal IReadOnlyList<IDisposable> OwnedTensors => _owned;

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed != 0, this);

    /// <summary>Frees the tensors this VAE built; the checkpoint tensors it was loaded from are not touched. Safe to call twice.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (IDisposable tensor in _owned) tensor.Dispose();
        _encoder = null;
    }
}

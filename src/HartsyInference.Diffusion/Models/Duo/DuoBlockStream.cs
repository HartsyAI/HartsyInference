using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Diffusion.Models.Duo;

/// <summary>What the decoders published after one block of a <see cref="DuoBlockStream"/>: video blocks (the decoder runs one block late, so the
/// first call publishes none), the audio as <c>[channel][sample]</c> float PCM (empty when nothing was published), and the time each phase
/// took.</summary>
public sealed record DuoStreamOutput(IReadOnlyList<DuoDecodedBlock> Video, float[] Audio, double DenoiseMilliseconds, double DecodeMilliseconds);

/// <summary>An open-ended Duo generation: the reference and the shared Intent rows are committed once, then each call denoises the next block from
/// its own body Intent rows and noise, commits it to the sliding history and streams it through the decoders. Unlike <see cref="DuoSession"/>, the
/// block count and each block's body row count are not known up front, which is what a conversation needs. The caller owns the transformer, the
/// cache and the decoders. A block cancelled or failed during its denoise steps leaves the history and <see cref="NextBlock"/> as they were, so the
/// same block can run again. A failure after that (in the eviction and commit, or in a decode after the commit) can leave the history changed or the
/// block committed without its output, so the caller must stop the stream.</summary>
public sealed class DuoBlockStream
{
    private readonly DuoChunkSession _chunks;
    private readonly MiniMaxH3Config _config;
    private readonly DuoGrid _video;
    private readonly DuoVideoStreamDecoder _videoDecoder;
    private readonly DuoAudioStreamDecoder _audioDecoder;
    private readonly Func<DuoCodecKind, IDisposable>? _decodeScope;
    private readonly Func<bool>? _releaseOnOutOfVram;
    private bool _ended;

    /// <param name="reference">The portrait latent grid: one frame at the output size over 16.</param>
    /// <param name="sharedRows">Rows of the shared Intent span the prefill commits.</param>
    /// <param name="decodeScope">Opened before a call that runs a decoder and disposed after it (see <see cref="DuoSession"/>); null runs the
    /// decoders as they are.</param>
    /// <param name="releaseOnOutOfVram">Called when a block or a decode runs out of device memory: true when it freed what the caller held beyond
    /// the per-call route, and the call is then retried once.</param>
    public DuoBlockStream(MiniMaxH3Transformer transformer, IBackend backend, MiniMaxH3Config config, DuoGrid reference, int sharedRows,
        DuoRopePolicy rope, DuoStreamCache cache, DuoVideoStreamDecoder video, DuoAudioStreamDecoder audio,
        Func<DuoCodecKind, IDisposable>? decodeScope = null, Func<bool>? releaseOnOutOfVram = null)
    {
        _decodeScope = decodeScope;
        _releaseOnOutOfVram = releaseOnOutOfVram;
        ArgumentNullException.ThrowIfNull(transformer);
        ArgumentNullException.ThrowIfNull(cache);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sharedRows);
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _videoDecoder = video ?? throw new ArgumentNullException(nameof(video));
        _audioDecoder = audio ?? throw new ArgumentNullException(nameof(audio));
        _video = reference with { Frames = DuoCodecSpec.Get("duo_5_17").Latents };
        DuoSampleInput sample = new()
        {
            SampleId = 0, SharedDescriptionRows = sharedRows, SharedCueRows = 0, Reference = reference, Blocks = [BlockInput(0, 0, _video)],
            CleanBlocks = 0, NoisyBlocks = [],
        };
        _chunks = new DuoChunkSession(transformer, backend ?? throw new ArgumentNullException(nameof(backend)), sample, rope, cache);
    }

    /// <summary>The block the next <see cref="Generate"/> denoises, or -1 before <see cref="Prefill"/>.</summary>
    public int NextBlock => _chunks.NextBlock;

    /// <summary>The video grid of every block: five latent frames at the reference's size.</summary>
    public DuoGrid BlockGrid => _video;

    /// <summary>Commits the reference rows and the shared Intent rows. Runs once.</summary>
    public void Prefill(float[] sharedText, float[] referenceVideo) => _chunks.Prefill(sharedText, referenceVideo);

    /// <summary>Denoises the next block from <paramref name="bodyText"/> (whole rows of the text width; empty for none) and its noise, commits it and
    /// runs the decoders. Without <paramref name="renoise"/> the steps are Euler; with it each step re-noises the clean estimate.</summary>
    /// <exception cref="OperationCanceledException">Cancelled between denoise steps; nothing was committed.</exception>
    public DuoStreamOutput Generate(float[] bodyText, int bodyRows, float[] noiseVideo, float[] noiseAudio, int steps, double shift,
        DuoRenoise? renoise = null, Action<int>? onStep = null, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(bodyText);
        if (_ended)
        {
            throw new InvalidOperationException("The stream has ended; open a new one for another conversation.");
        }
        int block = _chunks.NextBlock;
        if (block < 0)
        {
            throw new InvalidOperationException("Prefill the stream before generating a block.");
        }
        DuoBlockInput input = BlockInput(block, bodyRows, _video);
        if (input.AudioSteps != _audioDecoder.BlockSteps)
        {
            throw new InvalidOperationException($"A block has {input.AudioSteps} audio steps; the audio stream takes {_audioDecoder.BlockSteps}.");
        }
        _chunks.PlaceBlock(block, input);
        long start = Stopwatch.GetTimestamp();
        Action<int>? blockStep = DuoOutOfVramRetry.Forward(onStep);
        (float[] rows, float[] audioRows) = DuoOutOfVramRetry.Run(_releaseOnOutOfVram, $"block {block}",
            () => _chunks.GenerateBlock(block, bodyText, noiseVideo, noiseAudio, steps, shift, blockStep, cancel, renoise));
        double denoise = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        start = Stopwatch.GetTimestamp();
        IReadOnlyList<DuoDecodedBlock> video;
        using (Tensor chunk = DuoSession.UnpackChunk(rows, _video, _config, block))
        {
            video = Decode(DuoCodecKind.Video, _videoDecoder.NextChunkDecodes, () => _videoDecoder.OnChunk(chunk));
        }
        float[] audio = Decode(DuoCodecKind.Audio, _audioDecoder.NextCallDecodes, () => _audioDecoder.OnBlock(audioRows));
        return new DuoStreamOutput(video, audio, denoise, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
    }

    private T Decode<T>(DuoCodecKind kind, bool decodes, Func<T> call) =>
        DuoOutOfVramRetry.Run(_releaseOnOutOfVram, $"{kind} decode", () => DuoDecodeScope.Run(_decodeScope, kind, decodes, call));

    /// <summary>Publishes what the decoders still hold (the last block's video). Ends the stream.</summary>
    public DuoStreamOutput End()
    {
        if (_ended)
        {
            return new DuoStreamOutput([], [], 0, 0);
        }
        _ended = true;
        long start = Stopwatch.GetTimestamp();
        IReadOnlyList<DuoDecodedBlock> video = Decode(DuoCodecKind.Video, _videoDecoder.EndDecodes, _videoDecoder.End);
        float[] audio = Decode(DuoCodecKind.Audio, _audioDecoder.NextCallDecodes, _audioDecoder.End);
        return new DuoStreamOutput(video, audio, 0, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
    }

    /// <summary>Block <paramref name="index"/> on the 24 fps clock with <paramref name="bodyRows"/> Intent rows: each latent frame starts where the
    /// frames before it end.</summary>
    public static DuoBlockInput BlockInput(int index, int bodyRows, DuoGrid video)
    {
        DuoCodecSpec codec = DuoCodecSpec.Get("duo_5_17");
        int first = index * codec.Frames;
        double[] starts = new double[codec.Latents];
        int frame = first;
        for (int latent = 0; latent < starts.Length; latent++)
        {
            starts[latent] = frame * 1000.0 / DuoCodecSpec.Fps;
            frame += codec.FrameSpans[latent];
        }
        return new DuoBlockInput
        {
            StartMs = first * 1000.0 / DuoCodecSpec.Fps, BodyTextRows = bodyRows, Video = video, AudioSteps = codec.AudioLatents,
            FrameStartsMs = starts,
        };
    }
}

using System.Globalization;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Engine.Recipes.Video;

public sealed partial class DuoRecipePipeline
{
    /// <summary><see cref="VideoRequest.Extra"/> key that marks a plan made for a conversation (<see cref="OpenConversation"/>): it names no run
    /// folder, so the recipe does not read one before the weights load.</summary>
    public const string ConversationKey = "DuoConversation";

    /// <summary>Opens a conversation's Realization over this pipeline: an open-ended block stream with its own history and decoders, seeded noise, and
    /// the portrait encoded at the prefill. The pipeline must outlive it (hold its lease); disposing it frees what it placed on the device.</summary>
    /// <exception cref="ArgumentException">The options are out of range or off the release's step grid, or one block passes the row limit.</exception>
    internal IDuoRealization OpenConversation(DuoRealizationOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (options.Width <= 0 || options.Height <= 0 || options.Width % 32 != 0 || options.Height % 32 != 0)
            throw new ArgumentException($"Duo sizes are multiples of 32; got {options.Width}x{options.Height}.", nameof(options));
        int smallest = 2 * DuoCodecSpec.Get("duo_5_17").Frames;
        if (options.WindowFrames < smallest)
            throw new ArgumentException($"A conversation keeps a window of at least {smallest} frames; got {options.WindowFrames}.", nameof(options));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.MaxBodyRows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.Steps);
        double shift = options.Shift ?? (_distilled ? DuoSchedule.DistillShift : DuoSchedule.CausalShift);
        if (DuoRunInput.MissingTime(DuoSchedule.Grid(options.Steps, shift), DuoRunInput.StageTimes(_distilled)) is float missing)
        {
            IReadOnlyList<int> fitting = DuoRunInput.StepsOnStageGrid(shift, _distilled);
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"{options.Steps} steps at shift {shift} reach time {missing:R}, which is not on this release's step grid; the steps that fit are: "
                + $"{string.Join(", ", fitting)}."), nameof(options));
        }
        return new Realization(this, options with { Shift = shift });
    }

    /// <summary>The Realization of one conversation over this pipeline's DiT and codecs.</summary>
    private sealed class Realization : IDuoRealization
    {
        private readonly DuoRecipePipeline _owner;
        private readonly DuoRealizationOptions _options;
        private readonly DuoGrid _reference;
        private DuoStreamCache? _cache;
        private DuoVideoStreamDecoder? _video;
        private DuoAudioStreamDecoder? _audio;
        private DuoBlockStream? _stream;
        private int _historyRows;
        private int _disposed;

        public Realization(DuoRecipePipeline owner, DuoRealizationOptions options)
        {
            _owner = owner;
            _options = options;
            _reference = new DuoGrid(1, options.Height / 16, options.Width / 16);
        }

        public int TextWidth => _owner._config.TextDim;

        public int NextBlock => _stream?.NextBlock ?? -1;

        public DuoDeviceNeed MemoryNeed(int sharedRows)
        {
            MiniMaxH3Config config = _owner._config;
            int rows = HistoryRows(sharedRows);
            long history = (long)rows * config.NumLayers * 2 * config.NumAttentionHeads * config.AttentionHeadDim * sizeof(float);
            long need = history + MiniMaxH3Recipe.MinimumActivationReserveBytes(config, _owner._backend);
            Core.Backends.DeviceMemoryUsage memory = _owner._backend.GetDeviceMemoryUsage();
            long available = memory.TotalBytes <= 0 ? -1 : memory.FreeBytes + Math.Max(0, memory.PoolReservedBytes - memory.PoolUsedBytes);
            return new DuoDeviceNeed(_owner._backend.Capabilities.Name, available, 0, need, history);
        }

        public void Prefill(float[] sharedRows, int rows)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_stream is not null)
                throw new InvalidOperationException("The Realization is already prefilled.");
            MiniMaxH3Config config = _owner._config;
            _historyRows = HistoryRows(rows);
            float[] reference = _owner.EncodeReference(_options.Portrait, _options.Width, _options.Height, _reference.VideoRows);
            _cache = new DuoStreamCache(_owner._backend, config.NumLayers, config.NumAttentionHeads * config.AttentionHeadDim, _historyRows);
            _video = _owner._codecs.Video(_owner._backend);
            _audio = _owner._codecs.Audio(_owner._backend);
            _stream = new DuoBlockStream(_owner._transformer, _owner._backend, config, _reference, rows, DuoRopePolicy.New, _cache, _video, _audio);
            try
            {
                _stream.Prefill(sharedRows, reference);
            }
            finally
            {
                EndPhase();
            }
            Logs.Info($"[DuoConversation] Realization {_options.Width}x{_options.Height}, {_options.Steps} steps, {_historyRows} history rows.");
        }

        public DuoStreamOutput Generate(float[] bodyRows, int rows, Action<int>? onStep, CancellationToken cancel)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            DuoBlockStream stream = _stream ?? throw new InvalidOperationException("Prefill the Realization before generating a block.");
            int block = stream.NextBlock;
            MiniMaxH3Config config = _owner._config;
            int videoValues = stream.BlockGrid.VideoRows * config.VideoPatchDim;
            int audioValues = 2 * DuoCodecSpec.Get("duo_5_17").AudioLatents * config.AudioLatentsDim;
            // One stream per block: a block that runs again (after a cancel) draws the same noise.
            TorchCompatibleNoise.Stream noise = new(unchecked((_options.Seed * 1_000_003L) + block));
            float[] video = Draw(noise, videoValues);
            float[] audio = Draw(noise, audioValues);
            DuoRenoise? renoise = null;
            if (_owner._distilled)
            {
                int draws = Math.Max(0, _options.Steps - 1);
                renoise = new DuoRenoise(Draw(noise, checked(draws * videoValues)), Draw(noise, checked(draws * audioValues)));
            }
            PlacePhase();
            try
            {
                return stream.Generate(bodyRows, rows, video, audio, _options.Steps, _options.Shift!.Value, renoise, onStep, cancel);
            }
            finally
            {
                EndPhase();
            }
        }

        public DuoStreamOutput End()
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            DuoBlockStream stream = _stream ?? throw new InvalidOperationException("Nothing was generated.");
            try
            {
                return stream.End();
            }
            finally
            {
                EndPhase();
            }
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            try
            {
                // What the conversation placed leaves with it, whatever the VRAM profile keeps: its plan counted on the Intent beside it.
                EndPhase(force: true);
            }
            finally
            {
                _audio?.Dispose();
                _video?.Dispose();
                _cache?.Dispose();
            }
        }

        /// <summary>The reference, the shared rows and the window's clean blocks; refuses a window whose history and one block of
        /// <see cref="DuoRealizationOptions.MaxBodyRows"/> pass the cached forward's row limit.</summary>
        private int HistoryRows(int sharedRows)
        {
            DuoCodecSpec codec = DuoCodecSpec.Get("duo_5_17");
            int blockRows = (_reference with { Frames = codec.Latents }).VideoRows + (2 * codec.AudioLatents);
            int historyBlocks = (_options.WindowFrames / codec.Frames) - 1;
            long rows = _reference.VideoRows + sharedRows + ((long)historyBlocks * blockRows);
            int multiple = DuoLayoutBuilder.Multiple;
            long current = ((long)_options.MaxBodyRows + blockRows + multiple - 1) / multiple * multiple;
            if (rows + current > MiniMaxH3Transformer.MaxDuoDenseBiasRows)
                throw new ArgumentException($"The history ({rows} rows) and one block ({current} rows) pass the cached forward's "
                    + $"{MiniMaxH3Transformer.MaxDuoDenseBiasRows} rows. Lower the history window or the resolution.");
            return (int)rows;
        }

        /// <summary>Places the DiT when it fits beside the history and preloads the codecs, as a run does.</summary>
        private void PlacePhase()
        {
            long history = (long)_historyRows * _owner._config.NumLayers * 2 * _owner._config.NumAttentionHeads * _owner._config.AttentionHeadDim
                * sizeof(float);
            if (_owner._dit.IsResident || _owner.DitFits(history))
                TryPreload(_owner._dit, "DiT");
            TryPreload(_owner._codecWeights, "codec");
        }

        /// <summary>Ends a Realization phase: the codecs and a streamed DiT leave the device, so the Intent's next phase has the room it had. A DiT
        /// placed because it fit beside the history stays, unless <paramref name="force"/>.</summary>
        private void EndPhase(bool force = false)
        {
            if (force)
            {
                _owner._dit.Release(force: true);
                _owner._codecWeights.Release(force: true);
            }
            _owner.EndRun(_owner._codecWeights, _owner._codecs.Weights);
            _owner.EndRun(_owner._dit, _owner._transformer.EnumerateWeights);
        }

        private static float[] Draw(TorchCompatibleNoise.Stream noise, int count)
        {
            if (count == 0) return [];
            using Tensor drawn = noise.Randn(new TensorShape(count));
            return drawn.AsSpan<float>().ToArray();
        }
    }
}

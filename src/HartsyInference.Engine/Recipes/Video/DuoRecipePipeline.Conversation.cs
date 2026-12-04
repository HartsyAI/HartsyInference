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
        DuoRunInput.RequireStageGrid(options.Steps, shift, _distilled);
        Realization realization = new(this, options with { Shift = shift });
        // The row limit with no shared rows yet: a window or size that cannot fit is refused before the Intent loads. Open checks the exact count.
        realization.CheckRows(0);
        if (_dit.IsResident)
        {
            // A DiT an earlier run left resident would count against the conversation's plan; it is placed again only if it fits.
            _backend.Sync();
            _dit.Release(force: true);
        }
        return realization;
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
            long history = DuoRunInput.HistoryBytes(HistoryRows(sharedRows), config);
            long need = history + MiniMaxH3Recipe.MinimumActivationReserveBytes(config, _owner._backend);
            Core.Backends.DeviceMemoryUsage memory = _owner._backend.GetDeviceMemoryUsage();
            long available = memory.TotalBytes <= 0 ? -1 : memory.FreeBytes + Math.Max(0, memory.PoolReservedBytes - memory.PoolUsedBytes);
            return new DuoDeviceNeed(_owner._backend.Capabilities.Name, available, 0, need, history) { Kind = _owner._backend.Device };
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

        /// <summary>Refuses a window whose history and one block of <see cref="DuoRealizationOptions.MaxBodyRows"/> pass the cached forward's row
        /// limit.</summary>
        public void CheckRows(int sharedRows) => HistoryRows(sharedRows);

        /// <summary>The reference, the shared rows and the window's clean blocks, through the run-folder route's own count and limit check.</summary>
        private int HistoryRows(int sharedRows)
        {
            DuoSampleInput sample = new()
            {
                SampleId = 0, SharedDescriptionRows = sharedRows, SharedCueRows = 0, Reference = _reference,
                Blocks = [DuoBlockStream.BlockInput(0, _options.MaxBodyRows, _reference with { Frames = DuoCodecSpec.Get("duo_5_17").Latents })],
                CleanBlocks = 0, NoisyBlocks = [],
            };
            return DuoRunInput.HistoryRows(sample, (_options.WindowFrames / DuoCodecSpec.Get("duo_5_17").Frames) - 1);
        }

        /// <summary>Places the DiT when it fits beside the history and preloads the codecs, as a run does.</summary>
        private void PlacePhase()
        {
            long history = DuoRunInput.HistoryBytes(_historyRows, _owner._config);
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

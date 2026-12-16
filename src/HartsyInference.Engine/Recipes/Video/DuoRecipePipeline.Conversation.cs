using System.Globalization;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Core.Numerics;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Engine.Recipes.Video;

public sealed partial class DuoRecipePipeline
{
    /// <summary><see cref="VideoRequest.Extra"/> key that marks a plan made for a conversation (<see cref="OpenConversation"/>): it names no run
    /// folder, so the recipe does not read one before the weights load.</summary>
    public const string ConversationKey = "DuoConversation";

    /// <summary>Opens a conversation's Realization over this pipeline (the caller holds the device slots: a DiT an earlier run left resident is
    /// released here): an open-ended block stream with its own history and decoders, seeded noise, and
    /// the portrait encoded at the prefill. The pipeline must outlive it (hold its lease); disposing it frees what it placed on the device.</summary>
    /// <exception cref="ArgumentException">The options are out of range or off the release's step grid, or one block passes the row
    /// limit.</exception>
    internal IDuoRealization OpenConversation(DuoRealizationOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (options.Width <= 0 || options.Height <= 0 || options.Width % 32 != 0 || options.Height % 32 != 0)
        {
            throw new ArgumentException($"Duo sizes are multiples of 32; got {options.Width}x{options.Height}.", nameof(options));
        }
        int smallest = 2 * DuoCodecSpec.Get("duo_5_17").Frames;
        if (options.WindowFrames < smallest)
        {
            throw new ArgumentException($"A conversation keeps a window of at least {smallest} frames; got {options.WindowFrames}.", nameof(options));
        }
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
        private DuoMemoryPlan? _plan;
        private DecoderRun? _decoders;

        /// <summary>A Realization places its video decoder per call: each phase runs one block and at most one video decode, and its end frees the
        /// decoders so the Intent's next phase has the room, so keeping the decoder would save no placement.</summary>
        private const string PerCallReason = "a Realization frees its decoders after each one-block phase for the Intent";
        private int _disposed;

        public Realization(DuoRecipePipeline owner, DuoRealizationOptions options)
        {
            _owner = owner;
            _options = options;
            _reference = new DuoGrid(1, options.Height / 16, options.Width / 16);
        }

        public int TextWidth => _owner._config.TextDim;

        public int NextBlock => _stream?.NextBlock ?? -1;

        /// <remarks>The need is the run's peak from <see cref="DuoMemoryPlan"/> (the denoise, or a decode with its decoder placed when that fits with
        /// <see cref="DuoMemoryPlan.PlacementMarginBytes"/> to spare, else with its weights uploaded per operation); the DiT's own weights
        /// stream.</remarks>
        public DuoDeviceNeed MemoryNeed(int sharedRows)
        {
            _owner._backend.TrimMemoryPool();
            DuoMemoryPlan plan = Plan(sharedRows);
            long? available = DuoMemoryPlan.Available(_owner._backend.GetDeviceMemoryUsage());
            long need = plan.PeakBytes(plan.PerCall(available, PerCallReason).Placement);
            return new DuoDeviceNeed(_owner._backend.Capabilities.Name, available ?? -1, 0, need, plan.HistoryBytes)
            {
                Kind = _owner._backend.Device,
            };
        }

        /// <remarks>Between phases: the decoders and a streamed DiT are off the device (<see cref="EndPhase"/>), the pool is trimmed, and the figure is
        /// the device's own, so whatever else the Realization left there is already outside it. The history is the cache's committed rows against the
        /// plan's capacity.</remarks>
        public DuoDeviceNeed? Residency()
        {
            DuoMemoryPlan plan = _plan ?? throw new InvalidOperationException("Prefill the Realization first.");
            DuoStreamCache cache = _cache ?? throw new InvalidOperationException("Prefill the Realization first.");
            _owner._backend.TrimMemoryPool();
            long? available = DuoMemoryPlan.Available(_owner._backend.GetDeviceMemoryUsage());
            return new DuoDeviceNeed(_owner._backend.Capabilities.Name, available ?? -1, 0, 0, plan.HistoryBytes)
            {
                Kind = _owner._backend.Device,
                HeldHistoryBytes = DuoRunInput.HistoryBytes(cache.Length, _owner._config),
            };
        }

        public void Prefill(float[] sharedRows, int rows)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_stream is not null)
            {
                throw new InvalidOperationException("The Realization is already prefilled.");
            }
            MiniMaxH3Config config = _owner._config;
            using IDisposable unpromoted = Unpromoted();
            _owner._backend.TrimMemoryPool();
            _historyRows = HistoryRows(rows);
            _plan = Plan(rows);
            long? available = DuoMemoryPlan.Available(_owner._backend.GetDeviceMemoryUsage());
            DuoDecoderDecision decoder = _plan.PerCall(available, PerCallReason);
            DecoderRun decoders = new(decoder.Placement);
            _decoders = decoders;
            Logs.Info($"[DuoConversation] Realization memory plan: {_plan.Describe(decoder)}.");
            float[] reference = _owner.EncodeReference(_options.Portrait, _options.Width, _options.Height, _reference.VideoRows);
            _cache = new DuoStreamCache(_owner._backend, config.NumLayers, config.NumAttentionHeads * config.AttentionHeadDim, _historyRows);
            _video = _owner._codecs.Video(_owner._backend);
            _audio = _owner._codecs.Audio(_owner._backend);
            _stream = new DuoBlockStream(_owner._transformer, _owner._backend, config, _reference, rows, DuoRopePolicy.New, _cache, _video, _audio,
                kind => _owner.DecodeScope(kind, decoders));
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
            using IDisposable unpromoted = Unpromoted();
            _owner._backend.TrimMemoryPool();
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
            using IDisposable unpromoted = Unpromoted();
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
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
            {
                return;
            }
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
            return DuoRunInput.WindowCacheRows(sample, _options.WindowFrames, int.MaxValue);
        }

        /// <summary>The memory plan with <paramref name="sharedRows"/> shared rows: the history at its capacity, one cached forward of a block with
        /// the most Intent rows, and the decoders.</summary>
        private DuoMemoryPlan Plan(int sharedRows)
        {
            DuoCodecSpec codec = DuoCodecSpec.Get("duo_5_17");
            return DuoMemoryPlan.For(HistoryRows(sharedRows), _options.MaxBodyRows, _reference with { Frames = codec.Latents }, codec.AudioLatents,
                _owner._config, _owner._codecs, _options.Width, _options.Height, _owner._backend);
        }

        /// <summary>Places the DiT when it fits beside the run's peak, as a run does. The history is already allocated, so it is not counted again;
        /// the codecs are placed only around their decodes (the decode scope).</summary>
        private void PlacePhase()
        {
            DuoMemoryPlan plan = _plan ?? throw new InvalidOperationException("Prefill the Realization first.");
            DuoDecoderPlacement placement = _decoders?.Placement ?? DuoDecoderPlacement.PerCall;
            if (_owner._dit.IsResident || _owner.DitFits(plan.PeakBytes(placement) - plan.HistoryBytes))
            {
                TryPreload(_owner._dit, "DiT");
            }
        }

        /// <summary>Ends a Realization phase: the codecs and a streamed DiT leave the device, so the Intent's next phase has the room it had. A DiT
        /// placed because it fit stays, unless <paramref name="force"/>.</summary>
        private void EndPhase(bool force = false)
        {
            if (force)
            {
                _owner._dit.Release(force: true);
                _owner._videoCodec.Release(force: true);
                _owner._audioCodec.Release(force: true);
            }
            _owner.EndRun(_owner._videoCodec, _owner._codecs.VideoWeights, force: true);
            _owner.EndRun(_owner._audioCodec, _owner._codecs.AudioWeights, force: true);
            _owner.EndRun(_owner._dit, _owner._transformer.EnumerateWeights);
        }

        /// <summary>A streamed DiT's weights promoted to resident copies would fill the room the plan counted for the history and the
        /// decodes.</summary>
        private static IDisposable Unpromoted() =>
            (KnobProfileScope.Current ?? KnobProfile.Create("duo")).With(EngineKnobs.NoAutopromote, true).Push();

        private static float[] Draw(TorchCompatibleNoise.Stream noise, int count)
        {
            if (count == 0)
            {
                return [];
            }
            using Tensor drawn = noise.Randn(new TensorShape(count));
            return drawn.AsSpan<float>().ToArray();
        }
    }
}

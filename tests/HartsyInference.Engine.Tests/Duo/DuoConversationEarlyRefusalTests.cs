using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Tests;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The conversation service refuses a memory plan the loaded Intent sinks as soon as its weights are placed, before its prefix forward, its
/// context and the still encode (on the first real-weight run the refusal came only after all of them, behind the Intent's two-minute load). The
/// Realization and the tiny Intent share one memory-tracking device, so the Intent's weights count against the same capacity the history needs;
/// the Intent's forwards are counted as Linear ops on its backend.</summary>
public sealed class DuoConversationEarlyRefusalTests : IDisposable
{
    private readonly DuoConversationRelease _release = new();

    public void Dispose() => _release.Dispose();

    /// <summary>One capacity past which the plan fits and one byte under it is refused at once: the refusal names the plan's figures, no Intent
    /// forward ran, and the device holds nothing afterwards. The just-fits run counts the forwards, so the count of the refused run is meaningful.</summary>
    [Fact]
    public async Task APlanTheLoadedIntentSinks_IsRefusedBeforeTheIntentsFirstForward()
    {
        // A probe on a card too small to place the decoders (so its peak is the unplaced one) gives what the Intent's weights take on the device.
        const long Probe = 1_500_000_000;
        long threshold;
        using (Attempt probe = await Attempt.OpenAsync(_release, Probe))
        {
            DuoDeviceNeed need = Assert.IsType<DuoConversationSession>(probe.Session).MemoryPlan.Realization;
            Assert.True(need.IntentBytes > 0, "the tiny Intent's weights are booked on the device");
            threshold = Math.Max(need.HistoryBytes + DuoConversationMemoryPlan.IntentActivationBytes, need.RealizationBytes) + (Probe - need.AvailableBytes);
        }

        long residentAfterClose;
        using (Attempt fits = await Attempt.OpenAsync(_release, threshold))
        {
            Assert.True(fits.Session is not null, fits.Refusal?.Message);
            Assert.True(fits.IntentLinears > 0, "a conversation that opens forwards the Intent's prefix, which the counter sees");
            fits.Session.Dispose();
            residentAfterClose = fits.Device.ResidentBytes;
        }

        using Attempt refused = await Attempt.OpenAsync(_release, threshold - 1);
        DuoMemoryPlanException error = Assert.IsType<DuoMemoryPlanException>(refused.Refusal);
        DuoDeviceNeed seen = Assert.IsType<DuoConversationMemoryPlan>(error.Plan).Realization;
        Assert.True(seen.IntentBytes > 0, "the refusal came after the Intent's load, with its weights in the plan");
        Assert.Equal(
            $"The Duo conversation does not fit {seen.Device}: a Realization block needs about {Gb(seen.RealizationBytes)} (history {Gb(seen.HistoryBytes)}, "
            + $"the rest one denoise step) and {Gb(seen.AvailableBytes)} is available with the Intent holding {Gb(seen.IntentBytes)} there. "
            + "Put more Intent layers on the other device, quantize the Intent further, or lower the history window or the resolution.", error.Message);
        Assert.Equal(0, refused.IntentLinears);
        // The refusal releases what the Intent placed as far as a conversation that closes normally does.
        Assert.Equal(residentAfterClose, refused.Device.ResidentBytes);
    }

    /// <summary>The text of the refusal the first real-weight run printed stays as it was, figures included, and the Realization's own refusal
    /// likewise.</summary>
    [Fact]
    public void TheRefusalTexts_AreStable()
    {
        DuoConversationMemoryPlan forward = new(new DuoDeviceNeed("NVIDIA GeForce RTX 4090", 2_100_000_000, 21_970_000_000, 6_470_000_000, 4_210_000_000), []);
        Assert.Equal("The Duo Intent's forward does not fit NVIDIA GeForce RTX 4090 beside the Realization's history: the history takes 4.21 GB, "
            + "the forward about 1.07 GB, and 2.10 GB is available. Lower the history window or the resolution, or put fewer Intent layers on this device.",
            forward.Refusal());

        DuoConversationMemoryPlan peak = new(new DuoDeviceNeed("NVIDIA GeForce RTX 4090", 5_000_000_000, 21_970_000_000, 6_470_000_000, 1_000_000_000), []);
        Assert.Equal("The Duo conversation does not fit NVIDIA GeForce RTX 4090: a Realization block needs about 6.47 GB (history 1.00 GB, the rest one "
            + "denoise step) and 5.00 GB is available with the Intent holding 21.97 GB there. Put more Intent layers on the other device, quantize the "
            + "Intent further, or lower the history window or the resolution.", peak.Refusal());
    }

    /// <summary>The recogniser's weights are placed at open, before the plan, so it counts them: on a device the conversation fits only without them
    /// the open is refused right after they are placed (no Intent forward runs and the refusal names them), and where it fits the plan reports them.
    /// Placed lazily at the first spoken decode instead, they would have landed after both checks.</summary>
    [Fact]
    public async Task TheRecognisersWeights_ArePlacedAtOpenAndCountedByThePlan()
    {
        const long Recogniser = 64L << 20;
        const long Probe = 1_500_000_000;
        long threshold;
        using (Attempt probe = await Attempt.OpenAsync(_release, Probe))
        {
            DuoDeviceNeed need = Assert.IsType<DuoConversationSession>(probe.Session).MemoryPlan.Realization;
            threshold = Math.Max(need.HistoryBytes + DuoConversationMemoryPlan.IntentActivationBytes, need.RealizationBytes) + (Probe - need.AvailableBytes);
        }

        using (Attempt heard = await Attempt.OpenAsync(_release, 1L << 40, Recogniser))
        {
            DuoConversationSession session = Assert.IsType<DuoConversationSession>(heard.Session);
            Assert.Equal(Recogniser, session.MemoryPlan.Realization.RecognizerBytes);
            Assert.Contains($"recogniser {Gb(Recogniser)}", session.MemoryPlan.Describe(), StringComparison.Ordinal);
            Assert.True(heard.Recogniser!.Placed);
        }

        using Attempt refused = await Attempt.OpenAsync(_release, threshold, Recogniser);
        DuoMemoryPlanException error = Assert.IsType<DuoMemoryPlanException>(refused.Refusal);
        Assert.Equal(Recogniser, Assert.IsType<DuoConversationMemoryPlan>(error.Plan).Realization.RecognizerBytes);
        Assert.Contains($"the speech recogniser holding {Gb(Recogniser)}", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, refused.IntentLinears);
        Assert.True(refused.Recogniser!.Disposed);
        Assert.False(refused.Device.Holds(refused.Recogniser.Weight), "a refused open releases the recogniser's weights");
    }

    private static string Gb(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e9:F2} GB");

    /// <summary>One open of the service over a device of <see cref="DuoTrackingDevice.Capacity"/> bytes, kept until disposed.</summary>
    private sealed class Attempt : IDisposable
    {
        private readonly InferenceEngine _engine;
        private readonly CpuBackend _engineCpu, _intentCpu;
        private int _linears;

        private Attempt(CpuBackend engineCpu, CpuBackend intentCpu, DuoTrackingDevice device, InferenceEngine engine)
        {
            _engineCpu = engineCpu;
            _intentCpu = intentCpu;
            Device = device;
            _engine = engine;
        }

        public DuoTrackingDevice Device { get; }

        public DuoConversationSession? Session { get; private set; }

        public Exception? Refusal { get; private set; }

        /// <summary>Linear ops the Intent's backend ran: every forward runs some, loading weights runs none.</summary>
        public int IntentLinears => Volatile.Read(ref _linears);

        /// <summary>The recogniser the open placed, when one was asked for.</summary>
        public PlacingTranscriber? Recogniser { get; private set; }

        public static async Task<Attempt> OpenAsync(DuoConversationRelease release, long capacity, long recognizerBytes = 0)
        {
            CpuBackend engineCpu = new(), intentCpu = new();
            DuoTrackingDevice device = new(engineCpu) { Capacity = capacity };
            Attempt attempt = new(engineCpu, intentCpu, device, new InferenceEngine(device.Backend, "cpu"));
            DuoConversationService service = new(attempt._engine)
            {
                IntentBackendFactory = _ => device.Attach(intentCpu, () => Interlocked.Increment(ref attempt._linears)),
                TranscriberFactory = (_, _) => Task.FromResult<IDuoUserSpeechTranscriber>(
                    attempt.Recogniser = new PlacingTranscriber(device.Backend, recognizerBytes)),
            };
            DuoConversationRequest request = Request(release);
            if (recognizerBytes > 0)
            {
                request = request with { SpeechModel = WhisperFolder(release) };
            }
            try
            {
                attempt.Session = await service.OpenAsync(request);
            }
            catch (DuoMemoryPlanException refused)
            {
                attempt.Refusal = refused;
            }
            return attempt;
        }

        public void Dispose()
        {
            Session?.Dispose();
            _engine.Dispose();
            _intentCpu.Dispose();
            _engineCpu.Dispose();
        }

        /// <summary>A folder the resolver takes as a Whisper checkpoint; the factory stands in for what it would open.</summary>
        private static string WhisperFolder(DuoConversationRelease release)
        {
            string folder = Path.Combine(release.Fixture.Root, "whisper-stand-in");
            Directory.CreateDirectory(folder);
            foreach (string name in (string[])["vocab.json", "merges.txt", "model.safetensors"])
            {
                File.WriteAllText(Path.Combine(folder, name), "");
            }
            File.WriteAllText(Path.Combine(folder, "config.json"), """{"model_type":"whisper"}""");
            return folder;
        }

        private static DuoConversationRequest Request(DuoConversationRelease release) => new()
        {
            Model = ModelResolver.Resolve(DuoConversationRelease.Family, release.Release, Modality.Video), Portrait = DuoConversationRelease.Portrait(),
            Description = "A tiny test assistant.", Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size, Steps = DuoReleaseFixture.Steps,
            MaxNewTokens = 3, MaxIntentTokens = 4096,
        };
    }

    /// <summary>A recogniser whose weights are one tensor of the given size, placed on the device when asked and freed on release.</summary>
    private sealed class PlacingTranscriber(IBackend backend, long bytes) : IDuoUserSpeechTranscriber
    {
        public Tensor Weight { get; } = new(new TensorShape(Math.Max(1, bytes / sizeof(float))), DType.F32);

        public bool Placed { get; private set; }

        public bool Disposed { get; private set; }

        public void PlaceWeights()
        {
            backend.PreloadWeights([Weight]);
            Placed = true;
        }

        public DuoUserSpeechChunk Step(ReadOnlySpan<float> chunkPcm) => throw new NotSupportedException();

        public IReadOnlyList<DuoUserSpeechWord> Flush() => [];

        public void Reset()
        {
        }

        public void Dispose()
        {
            backend.FreeWeights([Weight]);
            Weight.Dispose();
            Disposed = true;
        }
    }
}
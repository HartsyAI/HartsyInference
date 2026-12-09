using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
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
        // A probe on a roomy card gives what the Intent's weights take on the device; the plan's between-phases need dwarfs the tiny models, so
        // the threshold is that need (the history, the Realization's residual and the Intent's forward) past what the Intent holds.
        const long Probe = 16L << 30;
        long threshold;
        using (Attempt probe = await Attempt.OpenAsync(_release, Probe))
        {
            DuoDeviceNeed need = Assert.IsType<DuoConversationSession>(probe.Session).MemoryPlan.Realization;
            Assert.True(need.IntentBytes > 0, "the tiny Intent's weights are booked on the device");
            threshold = DuoConversationMemoryPlan.MinimumAvailableBytes(need) + (Probe - need.AvailableBytes);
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
            $"The Duo Intent's forward does not fit {seen.Device} beside the Realization between its phases: once the window is full the history takes "
            + $"{Gb(seen.HistoryBytes)}, the Realization leaves about {Gb(DuoConversationMemoryPlan.RealizationResidualBytes)}, the forward needs about "
            + $"{Gb(DuoConversationMemoryPlan.IntentForwardBytes)} ({Gb(DuoConversationMemoryPlan.IntentActivationBytes)} of activations and a "
            + $"{Gb(DuoConversationMemoryPlan.IntentWeightTransientBytes)} dequantized weight), and {Gb(seen.AvailableBytes)} is available. "
            + "Lower the history window or the resolution, or put fewer Intent layers on this device.", error.Message);
        Assert.Equal(0, refused.IntentLinears);
        // The refusal releases what the Intent placed as far as a conversation that closes normally does.
        Assert.Equal(residentAfterClose, refused.Device.ResidentBytes);
    }

    /// <summary>The host memory the Intent needs is checked once the Realization is built, before the Intent loads: a host with too little room
    /// (the process's memory cgroup, after a load-time merge's copies) is refused with the figures and the merged-on-disk route named, no Intent
    /// forward ran and nothing was placed on the device. A host with room, or a native Intent, opens.</summary>
    [Fact]
    public async Task TheIntentsHostMemory_IsCheckedBeforeItLoads()
    {
        const long Gb = 1_000_000_000;
        long need = DuoConversationHostPlan.IntentHostBytes(DType.Q4_K);
        Assert.InRange(need, 15 * Gb, 16 * Gb);

        using Attempt tight = await Attempt.OpenAsync(_release, 16L << 30, hostAvailable: need + DuoConversationHostPlan.ReserveBytes - 1,
            intentQuant: DType.Q4_K);
        DuoMemoryPlanException error = Assert.IsType<DuoMemoryPlanException>(tight.Refusal);
        Assert.Contains($"needs about {need / 1e9:F2} GB of host memory once loaded (Q4_K gate and up copies", error.Message, StringComparison.Ordinal);
        Assert.Contains($"the process has {(need + DuoConversationHostPlan.ReserveBytes - 1) / 1e9:F2} GB of anonymous memory left", error.Message, StringComparison.Ordinal);
        Assert.Contains("the merged-on-disk route (DuoRepack merge --drop-adaln, then DuoRepack tables)", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, tight.IntentLinears);
        Assert.Equal(0, tight.Device.ResidentBytes);

        // One byte more room and the check passes (the tiny CPU test device has no packed kernel to load the Intent with, so only the check is run).
        Assert.Null(DuoConversationHostPlan.Refusal(DType.Q4_K, need + DuoConversationHostPlan.ReserveBytes));
        Assert.NotNull(DuoConversationHostPlan.Refusal(DType.Q4_K, need + DuoConversationHostPlan.ReserveBytes - 1));
        // No quantized Intent, nothing counted: a host with no room at all still opens (a native Intent is mapped from its shards).
        using Attempt native = await Attempt.OpenAsync(_release, 16L << 30, hostAvailable: 0);
        Assert.NotNull(native.Session);
    }

    /// <summary>The room the host check reads is anonymous: the limit less <c>RssAnon</c>, so file pages (active or not) and off-Linux hosts do
    /// not enter it.</summary>
    [Fact]
    public void TheHostRoom_IsTheLimitLessAnonymousMemory()
    {
        Assert.Equal(40_000_000L * 1024, DuoConversationHostPlan.RssAnonBytes("Name:\tdotnet\nRssAnon:\t  40000000 kB\nRssFile:\t  19000000 kB\n"));
        Assert.Null(DuoConversationHostPlan.RssAnonBytes("Name:\tdotnet\n"));
        Assert.Equal(18L << 30, DuoConversationHostPlan.AnonymousRoom(58L << 30, 40L << 30));
        Assert.Equal(0, DuoConversationHostPlan.AnonymousRoom(58L << 30, 60L << 30));
        Assert.Null(DuoConversationHostPlan.AnonymousRoom(null, 1));
        Assert.Null(DuoConversationHostPlan.AnonymousRoom(1, null));
        if (!OperatingSystem.IsLinux())
        {
            Assert.Null(DuoConversationHostPlan.AnonymousRoomBytes());
        }
    }

    /// <summary>The Intent's host bytes follow the packed size of its gate and up copies: Q4_K, Q5_K, Q6_K and Q8_0 are the 8.8, 10.7, 12.8 and 16.6 GiB
    /// the plan's host column gives, beside the embedding, its cut copy and the vision tower (5.5 GiB).</summary>
    [Fact]
    public void TheIntentsHostBytes_FollowTheQuantType()
    {
        const double Gib = 1L << 30;
        double fixedBytes = DuoConversationHostPlan.IntentHostBytes(DType.Q8_0) - (16_777_216_000d * 34 / 32);
        Assert.Equal(5.5, fixedBytes / Gib, 1);
        Assert.Equal(8.8, (DuoConversationHostPlan.IntentHostBytes(DType.Q4_K) - fixedBytes) / Gib, 1);
        Assert.Equal(10.7, (DuoConversationHostPlan.IntentHostBytes(DType.Q5_K) - fixedBytes) / Gib, 1);
        Assert.Equal(12.8, (DuoConversationHostPlan.IntentHostBytes(DType.Q6_K) - fixedBytes) / Gib, 1);
        Assert.Equal(16.6, (DuoConversationHostPlan.IntentHostBytes(DType.Q8_0) - fixedBytes) / Gib, 1);
        // Every block type the quantizer accepts is counted at its own size: Q4_0 is 18 bytes per 32 weights, not F32 (about 75 GB).
        Assert.Equal(16_777_216_000d * 18 / 32 + fixedBytes, DuoConversationHostPlan.IntentHostBytes(DType.Q4_0), 1);
        Assert.InRange(DuoConversationHostPlan.IntentHostBytes(DType.Q4_0), 14e9, 16e9);
        Assert.Equal(0, DuoConversationHostPlan.IntentHostBytes(null));
        Assert.Null(DuoConversationHostPlan.Refusal(DType.Q4_K, null));
    }

    /// <summary>The text of the refusal the first real-weight run printed stays as it was, figures included, and the Realization's own refusal
    /// likewise.</summary>
    [Fact]
    public void TheRefusalTexts_AreStable()
    {
        DuoConversationMemoryPlan forward = new(new DuoDeviceNeed("NVIDIA GeForce RTX 4090", 2_100_000_000, 21_970_000_000, 6_470_000_000, 4_210_000_000), []);
        Assert.Equal("The Duo Intent's forward does not fit NVIDIA GeForce RTX 4090 beside the Realization between its phases: once the window is "
            + "full the history takes 4.21 GB, the Realization leaves about 3.00 GB, the forward needs about 1.60 GB (1.07 GB of activations and a "
            + "0.52 GB dequantized weight), and 2.10 GB is available. Lower the history window or the resolution, or put fewer Intent layers on this "
            + "device.", forward.Refusal());

        DuoConversationMemoryPlan peak = new(new DuoDeviceNeed("NVIDIA GeForce RTX 4090", 7_000_000_000, 21_970_000_000, 8_000_000_000, 1_000_000_000), []);
        Assert.Equal("The Duo conversation does not fit NVIDIA GeForce RTX 4090: a Realization block needs about 8.00 GB (history 1.00 GB, the rest one "
            + "denoise step) and 7.00 GB is available with the Intent holding 21.97 GB there. Put more Intent layers on the other device, quantize the "
            + "Intent further, or lower the history window or the resolution.", peak.Refusal());
    }

    /// <summary>The recogniser's weights are placed at open, before the plan, so it counts them: on a device the conversation fits only without them
    /// the open is refused right after they are placed (no Intent forward runs and the refusal names them), and where it fits the plan reports them.
    /// Placed lazily at the first spoken decode instead, they would have landed after both checks.</summary>
    [Fact]
    public async Task TheRecognisersWeights_ArePlacedAtOpenAndCountedByThePlan()
    {
        const long Recogniser = 64L << 20;
        const long Probe = 16L << 30;
        long threshold;
        using (Attempt probe = await Attempt.OpenAsync(_release, Probe))
        {
            DuoDeviceNeed need = Assert.IsType<DuoConversationSession>(probe.Session).MemoryPlan.Realization;
            threshold = DuoConversationMemoryPlan.MinimumAvailableBytes(need) + (Probe - need.AvailableBytes);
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

    /// <summary>The recogniser is counted on the device it sits on: on a Realization device the conversation fits only without it, the open is
    /// refused with it there and opens with it on a second device (<c>cuda:1</c>, built through the service's seam), where the plan reports it and
    /// the Realization's figure carries none of it. With the aligner apart the two models are measured on their own devices.</summary>
    [Fact]
    public async Task TheRecogniser_IsCountedOnTheDeviceItSits()
    {
        const long Recogniser = 64L << 20, Aligner = 16L << 20;
        const long Probe = 16L << 30;
        long threshold;
        using (Attempt probe = await Attempt.OpenAsync(_release, Probe))
        {
            DuoDeviceNeed need = Assert.IsType<DuoConversationSession>(probe.Session).MemoryPlan.Realization;
            threshold = DuoConversationMemoryPlan.MinimumAvailableBytes(need) + (Probe - need.AvailableBytes);
        }

        using (Attempt here = await Attempt.OpenAsync(_release, threshold, Recogniser, speechDevice: null, qwen3Asr: true))
        {
            DuoMemoryPlanException error = Assert.IsType<DuoMemoryPlanException>(here.Refusal);
            Assert.Equal(Recogniser, error.Plan!.Realization.RecognizerBytes);
            Assert.Same(here.EngineBackend, here.Recogniser!.Placement!.Recognizer);
        }

        using (Attempt apart = await Attempt.OpenAsync(_release, threshold, Recogniser, speechDevice: "cuda:1", qwen3Asr: true))
        {
            DuoConversationSession session = Assert.IsType<DuoConversationSession>(apart.Session);
            DuoConversationMemoryPlan plan = session.MemoryPlan;
            Assert.Equal(0, plan.Realization.RecognizerBytes);
            Assert.Equal(Recogniser, apart.Second.ResidentBytes);
            DuoRecognizerShare share = Assert.Single(plan.RecognizerDevices);
            Assert.Equal((DeviceKind.Cuda(1), Recogniser), (share.Kind, share.Bytes));
            Assert.EndsWith($"; recogniser {Gb(Recogniser)} on {share.Device}", plan.Describe(), StringComparison.Ordinal);
            Assert.Equal(["cuda:1"], apart.Built);
            session.Dispose();
            Assert.Equal(0, apart.Second.ResidentBytes);
        }

        using Attempt split = await Attempt.OpenAsync(_release, 1L << 40, Recogniser, speechDevice: "cuda:1,cuda:2", qwen3Asr: true, alignerBytes: Aligner);
        DuoConversationMemoryPlan both = Assert.IsType<DuoConversationSession>(split.Session).MemoryPlan;
        Assert.Equal([(DeviceKind.Cuda(1), Recogniser), (DeviceKind.Cuda(2), Aligner)], both.RecognizerDevices.Select(s => (s.Kind, s.Bytes)));
        Assert.Equal(["cuda:1", "cuda:2"], split.Built);
    }

    /// <summary>A device the machine lacks is refused with its own message before anything loads, and an ordinal on an engine that runs on the CPU
    /// names the forms that work.</summary>
    [Fact]
    public async Task ASpeechDeviceThatCannotBeBuilt_IsRefusedBeforeAnythingLoads()
    {
        using (Attempt missing = await Attempt.OpenAsync(_release, 1L << 40, 1, speechDevice: "cuda:7", qwen3Asr: true, expectArgument: true))
        {
            Assert.Equal("Speech device 'cuda:7': no such device in this test.", missing.Refusal!.Message);
            Assert.Null(missing.Recogniser);
            Assert.Equal(0, missing.IntentLinears);
        }
        using (Attempt ordinal = await Attempt.OpenAsync(_release, 1L << 40, 1, speechDevice: "1", qwen3Asr: true, expectArgument: true))
        {
            Assert.Equal("Speech device '1' is an ordinal, but the engine runs on cpu; name the device (cuda:N or vulkan:N) or cpu.",
                ordinal.Refusal!.Message);
        }

        // A device that holds only the recogniser has no plan check of its own: running out of memory placing it is a plan refusal (a 422).
        using Attempt full = await Attempt.OpenAsync(_release, 1L << 40, 1, speechDevice: "cuda:1", qwen3Asr: true, outOfVram: true);
        DuoMemoryPlanException refused = Assert.IsType<DuoMemoryPlanException>(full.Refusal);
        Assert.StartsWith("The speech recogniser (qwen3-asr) does not fit ", refused.Message, StringComparison.Ordinal);
        Assert.Contains("(cuda:1): placing its weights ran out of device memory", refused.Message, StringComparison.Ordinal);
        Assert.True(full.Recogniser!.Disposed);
    }

    /// <summary>An Intent device that also holds the recogniser names it in its refusal and offers to move it.</summary>
    [Fact]
    public void AnIntentDeviceHoldingTheRecogniser_NamesItInTheRefusal()
    {
        DuoDeviceNeed realization = new("NVIDIA GeForce RTX 4090", 9_000_000_000, 12_000_000_000, 6_470_000_000, 4_210_000_000) { Kind = DeviceKind.Cuda(0) };
        DuoDeviceNeed second = new("NVIDIA GeForce RTX 3060", 600_000_000, 8_000_000_000, 0, 0) { Kind = DeviceKind.Cuda(1), RecognizerBytes = 4_080_000_000 };
        Assert.Equal("The Duo Intent does not fit NVIDIA GeForce RTX 3060: it holds 8.00 GB there with its KV cache beside the speech recogniser's "
            + "4.08 GB and leaves 0.60 GB, under the 1.07 GB a chunk's forward needs. Put fewer Intent layers on it, move the speech recogniser off it, "
            + "quantize the Intent further, or lower MaxIntentTokens.", new DuoConversationMemoryPlan(realization, [second]).Refusal());
        Assert.Equal(4_080_000_000, DuoConversationMemoryPlan.RecognizerOn([new DuoRecognizerShare(DeviceKind.Cuda(1), "3060", 4_080_000_000),
            new DuoRecognizerShare(DeviceKind.Cpu, "CPU", 1)], second with { RecognizerBytes = 0 }));
    }

    private static string Gb(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e9:F2} GB");

    /// <summary>One open of the service over a device of <see cref="DuoTrackingDevice.Capacity"/> bytes, kept until disposed. A speech device
    /// <c>cuda:N</c> is built through the service's seam as a second tracking device of that kind; <c>cuda:7</c> is one the machine lacks.</summary>
    private sealed class Attempt : IDisposable
    {
        private readonly InferenceEngine _engine;
        private readonly CpuBackend _engineCpu, _intentCpu;
        private readonly List<CpuBackend> _speechCpus = [];
        private int _linears;

        private Attempt(CpuBackend engineCpu, CpuBackend intentCpu, DuoTrackingDevice device, InferenceEngine engine)
        {
            _engineCpu = engineCpu;
            _intentCpu = intentCpu;
            Device = device;
            _engine = engine;
        }

        public DuoTrackingDevice Device { get; }

        /// <summary>The engine's own backend.</summary>
        public IBackend EngineBackend => Device.Backend;

        /// <summary>The device <c>cuda:1</c> stands for.</summary>
        public DuoTrackingDevice Second => Speech(DeviceKind.Cuda(1));

        /// <summary>The selectors the service asked its seam to build.</summary>
        public List<string> Built { get; } = [];

        public DuoConversationSession? Session { get; private set; }

        public Exception? Refusal { get; private set; }

        /// <summary>Linear ops the Intent's backend ran: every forward runs some, loading weights runs none.</summary>
        public int IntentLinears => Volatile.Read(ref _linears);

        /// <summary>The recogniser the open placed, when one was asked for.</summary>
        public PlacingTranscriber? Recogniser { get; private set; }

        private Dictionary<DeviceKind, DuoTrackingDevice> SpeechDevices { get; } = [];

        /// <summary>Opens with a recogniser when <paramref name="recognizerBytes"/> is positive: a Whisper stand-in, or Qwen3-ASR when
        /// <paramref name="qwen3Asr"/> (which takes <paramref name="speechDevice"/>). <paramref name="expectArgument"/> keeps an argument refusal.</summary>
        public static async Task<Attempt> OpenAsync(DuoConversationRelease release, long capacity, long recognizerBytes = 0, string? speechDevice = null,
            bool qwen3Asr = false, long alignerBytes = 0, bool expectArgument = false, bool outOfVram = false, long? hostAvailable = null,
            DType? intentQuant = null)
        {
            CpuBackend engineCpu = new(), intentCpu = new();
            DuoTrackingDevice device = new(engineCpu) { Capacity = capacity };
            Attempt attempt = new(engineCpu, intentCpu, device, new InferenceEngine(device.Backend, "cpu"));
            DuoConversationService service = new(attempt._engine)
            {
                IntentBackendFactory = _ => device.Attach(intentCpu, () => Interlocked.Increment(ref attempt._linears)),
                HostAvailableBytes = hostAvailable is { } host ? () => host : null,
                TranscriberFactory = (_, placement, _) => Task.FromResult<IDuoUserSpeechTranscriber>(
                    attempt.Recogniser = new PlacingTranscriber(placement, recognizerBytes, alignerBytes) { OutOfVram = outOfVram }),
                SpeechBackendFactory = selector =>
                {
                    if (selector == "cuda:7")
                    {
                        throw new ArgumentException("no such device in this test.");
                    }
                    attempt.Built.Add(selector);
                    CpuBackend inner = new();
                    return attempt.Speech(DeviceKind.Cuda(BackendFactory.ParseOrdinal(selector))).Attach(inner);
                },
            };
            DuoConversationRequest request = Request(release);
            if (intentQuant is { } quant)
            {
                request = request with { IntentQuant = quant, IntentQuantCache = Path.Combine(release.Fixture.Root, "intent-quant.gguf") };
            }
            if (recognizerBytes > 0)
            {
                request = qwen3Asr
                    ? request with { SpeechEngine = "qwen3-asr", SpeechModel = DuoSpeechFolders.Speech(Path.Combine(release.Fixture.Root, "speech")),
                        SpeechDevice = speechDevice }
                    : request with { SpeechModel = WhisperFolder(release) };
            }
            try
            {
                attempt.Session = await service.OpenAsync(request);
            }
            catch (DuoMemoryPlanException refused)
            {
                attempt.Refusal = refused;
            }
            catch (ArgumentException refused) when (expectArgument)
            {
                attempt.Refusal = refused;
            }
            return attempt;
        }

        /// <summary>The tracking device standing for <paramref name="kind"/>, made on first use.</summary>
        public DuoTrackingDevice Speech(DeviceKind kind)
        {
            if (!SpeechDevices.TryGetValue(kind, out DuoTrackingDevice? device))
            {
                CpuBackend inner = new();
                _speechCpus.Add(inner);
                SpeechDevices[kind] = device = new DuoTrackingDevice(inner, kind);
            }
            return device;
        }

        public void Dispose()
        {
            Session?.Dispose();
            _engine.Dispose();
            _intentCpu.Dispose();
            _engineCpu.Dispose();
            foreach (CpuBackend cpu in _speechCpus)
            {
                cpu.Dispose();
            }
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

    /// <summary>A recogniser whose weights are one tensor of the given size on its placement's recogniser device (and, with
    /// <paramref name="alignerBytes"/>, one on the aligner's), placed when asked and freed on release.</summary>
    private sealed class PlacingTranscriber(DuoSpeechPlacement placement, long bytes, long alignerBytes) : IDuoUserSpeechTranscriber
    {
        public Tensor Weight { get; } = new(new TensorShape(Math.Max(1, bytes / sizeof(float))), DType.F32);

        public Tensor? AlignerWeight { get; } = alignerBytes > 0 ? new(new TensorShape(alignerBytes / sizeof(float)), DType.F32) : null;

        public DuoSpeechPlacement? Placement => placement;

        public bool Placed { get; private set; }

        public bool Disposed { get; private set; }

        /// <summary>Placing runs out of device memory, as a card too full for the weights would.</summary>
        public bool OutOfVram { get; init; }

        public void PlaceWeights()
        {
            if (OutOfVram)
            {
                throw new HartsyInference.Core.Exceptions.OutOfVramException(Weight.ElementCount * sizeof(float), 0);
            }
            placement.Recognizer.PreloadWeights([Weight]);
            if (AlignerWeight is not null)
            {
                placement.Aligner.PreloadWeights([AlignerWeight]);
            }
            Placed = true;
        }

        public DuoUserSpeechChunk Step(ReadOnlySpan<float> chunkPcm) => throw new NotSupportedException();

        public IReadOnlyList<DuoUserSpeechWord> Flush() => [];

        public void Reset()
        {
        }

        public void Dispose()
        {
            placement.Recognizer.FreeWeights([Weight]);
            Weight.Dispose();
            if (AlignerWeight is not null)
            {
                placement.Aligner.FreeWeights([AlignerWeight]);
                AlignerWeight.Dispose();
            }
            Disposed = true;
        }
    }
}
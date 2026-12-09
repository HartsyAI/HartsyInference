using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The device memory one Duo run needs beside a streamed DiT at its peaks, worked out from the code path, not measured. The denoise holds
/// the F32 history at its capacity and one cached forward's scratch. A decode holds the history, its scratch and either the decoder's weights
/// (placed for the call, see <see cref="DuoRecipePipeline"/>) or, when those do not fit, only the weight each operation uploads. A commit slices
/// each block's rows as the block finishes, so it holds no more history than the capacity.</summary>
/// <param name="HistoryBytes">The history at its capacity (<see cref="DuoRunInput.HistoryBytes"/>).</param>
/// <param name="ForwardBytes">One cached forward's scratch beside the history, with the DiT's activation reserve.</param>
/// <param name="CodecBytes">The larger decoder's weights, which one placement holds.</param>
/// <param name="LargestCodecWeightBytes">The largest single codec weight, which a decode with unplaced weights uploads at once.</param>
/// <param name="DecodeBytes">The largest decode's scratch beside its weights.</param>
internal sealed record DuoMemoryPlan(long HistoryBytes, long ForwardBytes, long CodecBytes, long LargestCodecWeightBytes, long DecodeBytes)
{
    /// <summary>Room a decode keeps beyond its estimate, for library workspaces the estimate does not count.</summary>
    public const long DecodeHeadroomBytes = 256L << 20;

    /// <summary>Spare memory a placed decode must leave, or the decoders upload their weights per operation instead: the estimate under-counts a
    /// placed decode, and a placement that fails costs a full read of the weights first (RTX 4090 runs in PR #1620).</summary>
    public const long PlacementMarginBytes = 1536L << 20;

    /// <summary>The smaller decoder's weights, which an audio decode places beside a resident video decoder.</summary>
    public long OtherCodecBytes { get; init; }

    /// <summary>The history and a cached forward.</summary>
    public long DenoisePeakBytes => HistoryBytes + ForwardBytes;

    /// <summary>A run that keeps the video decoder resident: a denoise beside it, or a decode with the other decoder placed beside it.</summary>
    public long ResidentPeakBytes => Math.Max(DenoisePeakBytes + CodecBytes, PlacedDecodePeakBytes + OtherCodecBytes);

    /// <summary>A decode with its decoder's weights placed.</summary>
    public long PlacedDecodePeakBytes => HistoryBytes + CodecBytes + DecodeBytes + DecodeHeadroomBytes;

    /// <summary>A decode whose weights are uploaded per operation.</summary>
    public long StreamedDecodePeakBytes => HistoryBytes + LargestCodecWeightBytes + DecodeBytes + DecodeHeadroomBytes;

    /// <summary>The plan of <paramref name="input"/>. A cached forward over <c>past</c> history rows and <c>seq</c> current rows holds, in one block's
    /// attention, the joined history (2 · past rows of the attention width), history and current rows joined again (2 · (past + seq)), and q, k, v,
    /// the fused qkv, the attention output and its merge (8 · seq); its feed-forward holds three rows of the FFN width per row. Three hidden-width
    /// copies of the stream and <see cref="MiniMaxH3Recipe.MinimumActivationReserveBytes"/> (one chunk's scratch and the workspace tail) come on top.</summary>
    public static DuoMemoryPlan For(DuoRunInput input, MiniMaxH3Config config, DuoCodecs codecs, int width, int height, IBackend? backend) =>
        For(input, config, codecs.PlacedBytes(), codecs.LargestWeightBytes(), codecs.DecodeBytes?.Invoke(width, height) ?? 0, backend)
            with { OtherCodecBytes = codecs.OtherBytes() };

    /// <summary><see cref="For(DuoRunInput, MiniMaxH3Config, DuoCodecs, int, int, IBackend?)"/> with the codec figures given.</summary>
    public static DuoMemoryPlan For(DuoRunInput input, MiniMaxH3Config config, long codecBytes, long largestCodecWeightBytes, long decodeBytes,
        IBackend? backend)
    {
        ArgumentNullException.ThrowIfNull(input);
        DuoBlockInput first = input.Sample.Blocks[0];
        return For(input.CacheRows, input.Sample.Blocks.Max(b => b.BodyTextRows), first.Video, first.AudioSteps, config, codecBytes,
            largestCodecWeightBytes, decodeBytes, backend);
    }

    /// <summary>The plan of a run whose history holds <paramref name="cacheRows"/> rows and whose blocks are <paramref name="blockGrid"/> with
    /// <paramref name="audioSteps"/> audio steps per channel and at most <paramref name="maxBodyRows"/> Intent rows (a conversation, whose blocks are
    /// not known up front).</summary>
    public static DuoMemoryPlan For(int cacheRows, int maxBodyRows, DuoGrid blockGrid, int audioSteps, MiniMaxH3Config config, DuoCodecs codecs,
        int width, int height, IBackend? backend) =>
        For(cacheRows, maxBodyRows, blockGrid, audioSteps, config, codecs.PlacedBytes(), codecs.LargestWeightBytes(),
            codecs.DecodeBytes?.Invoke(width, height) ?? 0, backend) with { OtherCodecBytes = codecs.OtherBytes() };

    private static DuoMemoryPlan For(int cacheRows, int maxBodyRows, DuoGrid blockGrid, int audioSteps, MiniMaxH3Config config, long codecBytes,
        long largestCodecWeightBytes, long decodeBytes, IBackend? backend)
    {
        ArgumentNullException.ThrowIfNull(config);
        int multiple = DuoLayoutBuilder.Multiple;
        long seq = ((long)maxBodyRows + blockGrid.VideoRows + (2L * audioSteps) + multiple - 1) / multiple * multiple;
        // A forward reads only the window's older blocks; the last block of capacity is the commit's room.
        long past = Math.Max(0, cacheRows - (blockGrid.VideoRows + (2L * audioSteps)));
        long width = (long)config.NumAttentionHeads * config.AttentionHeadDim * sizeof(float);
        long attention = ((2 * past) + (2 * (past + seq)) + (8 * seq)) * width;
        long feedForward = 3L * seq * config.FfnHiddenSize * sizeof(float);
        long stream = 3L * seq * config.HiddenSize * sizeof(float);
        long forward = Math.Max(attention, feedForward) + stream + MiniMaxH3Recipe.MinimumActivationReserveBytes(config, backend);
        return new DuoMemoryPlan(DuoRunInput.HistoryBytes(cacheRows, config), forward, codecBytes, largestCodecWeightBytes, decodeBytes);
    }

    /// <summary>The memory the backend can still hand out (free plus its pool's unused reserve), or null when it reports none.</summary>
    public static long? Available(DeviceMemoryUsage memory) =>
        memory.TotalBytes <= 0 ? null : memory.FreeBytes + Math.Max(0, memory.PoolReservedBytes - memory.PoolUsedBytes);

    /// <summary>Whether the decoders' weights are placed for their calls: when the placed decode fits <paramref name="available"/> with
    /// <see cref="PlacementMarginBytes"/> to spare (null fits).</summary>
    public bool PlacesCodecs(long? available) => available is not long free || PlacedDecodePeakBytes + PlacementMarginBytes <= free;

    /// <summary>Where the run keeps the video decoder: resident when <see cref="ResidentPeakBytes"/> fits <paramref name="available"/> with
    /// <see cref="PlacementMarginBytes"/> to spare and <paramref name="perCall"/> does not force per-call placement; otherwise as
    /// <see cref="PlacesCodecs"/> says. A backend that reports no memory figure keeps it resident.</summary>
    public DuoDecoderPlacement Placement(long? available, bool perCall)
    {
        if (!perCall && (available is not long free || ResidentPeakBytes + PlacementMarginBytes <= free))
        {
            return DuoDecoderPlacement.Resident;
        }
        return PlacesCodecs(available) ? DuoDecoderPlacement.PerCall : DuoDecoderPlacement.Streamed;
    }

    /// <summary>The run's peak with the decoders kept as <paramref name="placement"/> says.</summary>
    public long PeakBytes(DuoDecoderPlacement placement) => placement switch
    {
        DuoDecoderPlacement.Resident => ResidentPeakBytes,
        DuoDecoderPlacement.PerCall => Math.Max(DenoisePeakBytes, PlacedDecodePeakBytes),
        _ => Math.Max(DenoisePeakBytes, StreamedDecodePeakBytes),
    };

    /// <summary>Refuses a run whose denoise, or whose decode even with its weights unplaced, passes the memory the backend can still hand out, before
    /// any work. Returns where the video decoder is kept (<see cref="Placement"/>). A backend that reports no memory figure is not checked.</summary>
    /// <exception cref="ArgumentException">The run does not fit.</exception>
    public DuoDecoderPlacement RequireFits(DeviceMemoryUsage memory, int width, int height, bool perCall)
    {
        long? available = Available(memory);
        if (available is not long free || (DenoisePeakBytes <= free && StreamedDecodePeakBytes <= free))
        {
            return Placement(available, perCall);
        }
        bool decode = StreamedDecodePeakBytes - free >= DenoisePeakBytes - free;
        throw new ArgumentException(
            $"Duo at {width}x{height} needs about {Gb(decode ? StreamedDecodePeakBytes : DenoisePeakBytes)} on the device at its "
            + (decode ? "decode" : "denoise") + $" peak and {Gb(free)} is available: the history takes {Gb(HistoryBytes)}, a denoise step "
            + $"{Gb(ForwardBytes)} beside it, a decode {Gb(DecodeBytes + DecodeHeadroomBytes)} beside it with its weights unplaced "
            + $"({Gb(CodecBytes)} more with them placed). Lower Extra[\"{DuoRecipePipeline.WindowFramesKey}\"] or the resolution.");
    }

    /// <summary>A one-line summary for the log, in decimal GB like the rest of Duo's memory lines, ending with where the video decoder is kept and
    /// why, against <paramref name="available"/> (null: the backend reports no figure). <paramref name="perCallReason"/> names what forced
    /// per-call placement (default: the knob).</summary>
    public string Describe(DuoDecoderPlacement placement, long? available, bool perCall, string? perCallReason = null) =>
        $"history {Gb(HistoryBytes)}, denoise peak {Gb(DenoisePeakBytes)}, decode peak {Gb(PlacedDecodePeakBytes)} with the decoder weights placed "
        + $"({Gb(CodecBytes)}) or {Gb(StreamedDecodePeakBytes)} uploading them per operation (decode scratch {Gb(DecodeBytes)}, headroom "
        + $"{Gb(DecodeHeadroomBytes)}); video decoder " + Reason(placement, available, perCall, perCallReason);

    private string Reason(DuoDecoderPlacement placement, long? available, bool perCall, string? perCallReason)
    {
        string against = available is long free
            ? $" {Gb(ResidentPeakBytes)} with it resident (+{Gb(PlacementMarginBytes)} margin) against {Gb(free)} available"
            : " (the backend reports no memory figure)";
        return placement switch
        {
            DuoDecoderPlacement.Resident => "resident for the run:" + against,
            DuoDecoderPlacement.PerCall when perCall => $"placed per call ({perCallReason ?? "vram.duoDecoderPerCall"})",
            DuoDecoderPlacement.PerCall => "placed per call: resident does not fit," + against,
            _ => "uploaded per operation (slower): a placed decode does not fit",
        };
    }

    private static string Gb(long bytes) => string.Create(CultureInfo.InvariantCulture, $"{bytes / 1e9:F2} GB");
}

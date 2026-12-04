using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>The device memory one Duo run needs beside a streamed DiT at its two peaks, worked out from the code path, not measured. The denoise
/// holds the F32 history at its capacity and one cached forward's scratch. Each decode holds the history, the codec weights (placed for the decode
/// only, see <see cref="DuoRecipePipeline"/>) and the decode's own scratch. A commit slices each block's rows as the block finishes, so it holds no
/// more history than the capacity.</summary>
/// <param name="HistoryBytes">The history at its capacity (<see cref="DuoRunInput.HistoryBytes"/>).</param>
/// <param name="ForwardBytes">One cached forward's scratch beside the history, with the DiT's activation reserve.</param>
/// <param name="CodecBytes">The video and audio decoders' weights.</param>
/// <param name="DecodeBytes">The largest decode's scratch beside its weights.</param>
internal sealed record DuoMemoryPlan(long HistoryBytes, long ForwardBytes, long CodecBytes, long DecodeBytes)
{
    /// <summary>The history and a cached forward.</summary>
    public long DenoisePeakBytes => HistoryBytes + ForwardBytes;

    /// <summary>The history, the codec weights and a decode.</summary>
    public long DecodePeakBytes => HistoryBytes + CodecBytes + DecodeBytes;

    /// <summary>The larger of the two peaks.</summary>
    public long PeakBytes => Math.Max(DenoisePeakBytes, DecodePeakBytes);

    /// <summary>The plan of <paramref name="input"/>. A cached forward over <c>past</c> history rows and <c>seq</c> current rows holds, in one block's
    /// attention, the joined history (2 · past rows of the attention width), history and current rows joined again (2 · (past + seq)), and q, k, v,
    /// the fused qkv, the attention output and its merge (8 · seq); its feed-forward holds three rows of the FFN width per row. Three hidden-width
    /// copies of the stream and <see cref="MiniMaxH3Recipe.MinimumActivationReserveBytes"/> (one chunk's scratch and the workspace tail) come on top.</summary>
    public static DuoMemoryPlan For(DuoRunInput input, MiniMaxH3Config config, long codecBytes, long decodeBytes, IBackend? backend)
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(config);
        DuoBlockInput first = input.Sample.Blocks[0];
        int multiple = DuoLayoutBuilder.Multiple;
        long seq = (input.Sample.Blocks.Max(b => b.BodyTextRows) + first.Video.VideoRows + (2L * first.AudioSteps) + multiple - 1) / multiple * multiple;
        long past = input.CacheRows;
        long width = (long)config.NumAttentionHeads * config.AttentionHeadDim * sizeof(float);
        long attention = ((2 * past) + (2 * (past + seq)) + (8 * seq)) * width;
        long feedForward = 3L * seq * config.FfnHiddenSize * sizeof(float);
        long stream = 3L * seq * config.HiddenSize * sizeof(float);
        long forward = Math.Max(attention, feedForward) + stream + MiniMaxH3Recipe.MinimumActivationReserveBytes(config, backend);
        return new DuoMemoryPlan(input.HistoryBytes(config), forward, codecBytes, decodeBytes);
    }

    /// <summary>Refuses a run whose peak passes the memory the backend can still hand out (free plus its pool's unused reserve), before any work.
    /// A backend that reports no memory figure is not checked.</summary>
    /// <exception cref="ArgumentException">The peak is larger than that.</exception>
    public void RequireFits(DeviceMemoryUsage memory, int width, int height)
    {
        if (memory.TotalBytes <= 0)
        {
            return;
        }
        long available = memory.FreeBytes + Math.Max(0, memory.PoolReservedBytes - memory.PoolUsedBytes);
        if (PeakBytes <= available)
        {
            return;
        }
        throw new ArgumentException($"Duo at {width}x{height} needs about {ByteFormat.GbF1(PeakBytes)} on the device at its "
            + (DecodePeakBytes >= DenoisePeakBytes ? "decode" : "denoise") + $" peak and {ByteFormat.GbF1(available)} is available: the history takes "
            + $"{ByteFormat.GbF1(HistoryBytes)}, a decode {ByteFormat.GbF1(CodecBytes)} of codec weights and {ByteFormat.GbF1(DecodeBytes)} of scratch beside "
            + $"it, a denoise step {ByteFormat.GbF1(ForwardBytes)} beside it. Lower Extra[\"{DuoRecipePipeline.WindowFramesKey}\"] or the resolution.");
    }

    /// <summary>A one-line summary for the log.</summary>
    public string Describe() =>
        $"history {ByteFormat.GbF1(HistoryBytes)}, denoise peak {ByteFormat.GbF1(DenoisePeakBytes)}, decode peak {ByteFormat.GbF1(DecodePeakBytes)} "
        + $"(codec weights {ByteFormat.GbF1(CodecBytes)}, decode scratch {ByteFormat.GbF1(DecodeBytes)})";
}

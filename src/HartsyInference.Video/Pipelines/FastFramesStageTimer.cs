using System.Diagnostics;
using System.Globalization;
using System.Text;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

namespace HartsyInference.Video.Pipelines;

/// <summary>Per-stage timing of a FastFrames rollout under <c>diagnostics.stageProfile</c>: one line per latent frame and one totals
/// line. Each span is wall time between two device syncs; the split inside a denoising step comes from the
/// <see cref="StageProfiler"/> scopes of the Wan block and the frame cache. Created only when the profiler is on, so a rollout with it
/// off holds no timer and runs no sync.</summary>
/// <remarks>The syncs serialize host and device, so the profiled times are a split of where the time goes, not the unprofiled wall.
/// The profiler's stats are process-global and the split is a difference of two snapshots, so turn the profiler on for a clip with a scoped
/// <c>KnobProfile</c> rather than a global setting (a global one also records every concurrent generation, whose stages would land in
/// this clip's deltas), and do not call
/// <see cref="StageProfiler.Reset"/> during a clip: a reset between two snapshots gives negative deltas.</remarks>
internal sealed class FastFramesStageTimer
{
    private static readonly string SelfAttentionLabel = WanStageLabels.Label(WanStageLabels.Block, WanStageLabels.SelfAttention);
    private static readonly string CrossAttentionLabel = WanStageLabels.Label(WanStageLabels.Block, WanStageLabels.CrossAttention);
    private static readonly string FfnLabel = WanStageLabels.Label(WanStageLabels.Block, WanStageLabels.Ffn);
    private static readonly string KvAppendLabel = WanStageLabels.Label(WanStageLabels.FrameWise, WanStageLabels.KvAppend);
    private static readonly string TextLabel = WanStageLabels.Label(WanStageLabels.FrameWise, WanStageLabels.TextContext);
    private static readonly string KvUploadLabel = WanStageLabels.Label(WanStageLabels.FrameWise, WanStageLabels.KvUpload);
    private static readonly string BlockStreamLabel = WanStageLabels.Label(WanStageLabels.FrameWise, WanStageLabels.BlockStream);

    private readonly IBackend _backend;
    private readonly List<StepSplit> _steps = [];
    private readonly List<FrameTiming> _frames = [];
    private Mark _frameStart;
    private double _decodeMs, _cacheMs;

    private FastFramesStageTimer(IBackend backend) => _backend = backend;

    /// <summary>A timer when <see cref="StageProfiler.Enabled"/> is on, else null.</summary>
    public static FastFramesStageTimer? StartIfEnabled(IBackend backend) => StageProfiler.Enabled ? new FastFramesStageTimer(backend) : null;

    /// <summary>The lines logged so far: one per frame, then the totals line.</summary>
    public List<string> Lines { get; } = [];

    /// <summary>Syncs the device and records the start of a span.</summary>
    public Mark Begin()
    {
        _backend.Sync();
        return new Mark(Stopwatch.GetTimestamp(), ReadStages());
    }

    /// <summary>Starts a latent frame.</summary>
    public void BeginFrame()
    {
        _steps.Clear();
        _decodeMs = _cacheMs = 0;
        _frameStart = Begin();
    }

    /// <summary>Ends a denoising step begun at <paramref name="start"/>.</summary>
    public void EndStep(Mark start) => _steps.Add(Split(start));

    /// <summary>Ends the decode of the frame.</summary>
    public void EndDecode(Mark start) => _decodeMs += ElapsedMs(start);

    /// <summary>Ends the frame's cache work: the clean pass of frame 0 or the refinement of a later frame.</summary>
    public void EndCacheWork(Mark start) => _cacheMs += ElapsedMs(start);

    /// <summary>Ends frame <paramref name="frame"/> and logs its line.</summary>
    public void EndFrame(int frame)
    {
        FrameTiming timing = new(frame, [.. _steps], _decodeMs, _cacheMs, ElapsedMs(_frameStart));
        _frames.Add(timing);
        Log(FormatFrame(timing));
    }

    /// <summary>Logs the totals line; <paramref name="path"/> names the cache and branch path the clip ran.</summary>
    public void Finish(string path) => Log(FormatTotals(_frames, path));

    /// <summary>One frame's line: each step's wall and its split, the decode, the cache work and the frame's wall; "other" is the
    /// frame's wall less those (the host latent update, the pixel readback and the consumer).</summary>
    public static string FormatFrame(FrameTiming t)
    {
        StringBuilder text = new();
        text.Append(CultureInfo.InvariantCulture, $"[FastFrames] stages frame {t.Frame}:");
        double accounted = t.DecodeMs + t.CacheMs;
        for (int i = 0; i < t.Steps.Length; i++)
        {
            text.Append(CultureInfo.InvariantCulture, $" step{i} ");
            AppendSplit(text, t.Steps[i]);
            text.Append(" |");
            accounted += t.Steps[i].WallMs;
        }
        string cacheKind = t.Frame == 0 ? "clean pass" : "refine";
        text.Append(CultureInfo.InvariantCulture,
            $" decode {t.DecodeMs:F1} ms | {cacheKind} {t.CacheMs:F1} ms | other {t.WallMs - accounted:F1} ms | frame {t.WallMs:F1} ms");
        return text.ToString();
    }

    /// <summary>The totals line: the generator's steps of frame 0 and of the later frames (the figure a DiT-only upstream timing compares
    /// with), the decodes, the clean pass, the refinements and the frames' wall.</summary>
    public static string FormatTotals(IReadOnlyList<FrameTiming> frames, string path)
    {
        StepSplit first = default, later = default;
        double decode = 0, clean = 0, refine = 0, wall = 0;
        int laterSteps = 0;
        foreach (FrameTiming f in frames)
        {
            foreach (StepSplit s in f.Steps)
            {
                if (f.Frame == 0)
                {
                    first += s;
                }
                else
                {
                    later += s;
                    laterSteps++;
                }
            }
            decode += f.DecodeMs;
            if (f.Frame == 0) clean += f.CacheMs;
            else refine += f.CacheMs;
            wall += f.WallMs;
        }
        StringBuilder text = new();
        text.Append(CultureInfo.InvariantCulture, $"[FastFrames] stage totals, {frames.Count} frames ({path}): frame 0 steps ");
        AppendSplit(text, first);
        text.Append(CultureInfo.InvariantCulture, $" | frames 1+ steps ({laterSteps}) ");
        AppendSplit(text, later);
        text.Append(CultureInfo.InvariantCulture,
            $" | decode {decode:F1} ms | clean pass {clean:F1} ms | refine {refine:F1} ms | frames {wall:F1} ms");
        return text.ToString();
    }

    private static void AppendSplit(StringBuilder text, StepSplit s)
    {
        text.Append(CultureInfo.InvariantCulture,
            $"{s.WallMs:F1} ms (self-attn {s.SelfAttentionMs:F1} [kv-append {s.KvAppendMs:F1}, cache upload {s.KvUploadMs:F1}], ");
        text.Append(CultureInfo.InvariantCulture,
            $"cross-attn {s.CrossAttentionMs:F1}, ffn {s.FfnMs:F1}, text {s.TextMs:F1}, block stream {s.BlockStreamMs:F1}, rest {s.RestMs:F1}; ");
        text.Append(CultureInfo.InvariantCulture, $"sdpa token-major {s.SdpaTokenMajorMs:F1}, head-major {s.SdpaHeadMajorMs:F1})");
    }

    private void Log(string line)
    {
        Lines.Add(line);
        Logs.Info(line);
    }

    private StepSplit Split(Mark start)
    {
        double wall = ElapsedMs(start);
        Dictionary<string, double> now = ReadStages();
        return new StepSplit(wall, Delta(now, start.Stages, SelfAttentionLabel), Delta(now, start.Stages, KvAppendLabel),
            Delta(now, start.Stages, CrossAttentionLabel), Delta(now, start.Stages, FfnLabel), Delta(now, start.Stages, TextLabel),
            Delta(now, start.Stages, WanStageLabels.SdpaTokenMajor), Delta(now, start.Stages, WanStageLabels.SdpaHeadMajor),
            Delta(now, start.Stages, KvUploadLabel), Delta(now, start.Stages, BlockStreamLabel));
    }

    private double ElapsedMs(Mark start)
    {
        _backend.Sync();
        return (Stopwatch.GetTimestamp() - start.Timestamp) * 1000.0 / Stopwatch.Frequency;
    }

    private static double Delta(Dictionary<string, double> now, Dictionary<string, double> before, string label) =>
        now.GetValueOrDefault(label) - before.GetValueOrDefault(label);

    private static Dictionary<string, double> ReadStages()
    {
        Dictionary<string, double> totals = new(StringComparer.Ordinal);
        foreach ((string label, _, double totalMs) in StageProfiler.Snapshot())
            totals[label] = totalMs;
        return totals;
    }

    /// <summary>The start of a span: its timestamp and the profiler's totals then.</summary>
    internal readonly record struct Mark(long Timestamp, Dictionary<string, double> Stages);

    /// <summary>One denoising step: its wall and the profiler's stages inside it. Self-attention includes the K/V append, and the append an
    /// offloaded cache's uploads; the attention calls (token-major and head-major) sit inside the self- and cross-attention they belong to. Block
    /// streaming runs between blocks, outside every block stage.</summary>
    internal readonly record struct StepSplit(double WallMs, double SelfAttentionMs, double KvAppendMs, double CrossAttentionMs, double FfnMs,
        double TextMs, double SdpaTokenMajorMs = 0, double SdpaHeadMajorMs = 0, double KvUploadMs = 0, double BlockStreamMs = 0)
    {
        /// <summary>The step's wall less the timed stages: norms, modulation, residuals, patch embed, time embedding, final layer.</summary>
        public double RestMs => WallMs - SelfAttentionMs - CrossAttentionMs - FfnMs - TextMs - BlockStreamMs;

        public static StepSplit operator +(StepSplit a, StepSplit b) => new(a.WallMs + b.WallMs, a.SelfAttentionMs + b.SelfAttentionMs,
            a.KvAppendMs + b.KvAppendMs, a.CrossAttentionMs + b.CrossAttentionMs, a.FfnMs + b.FfnMs, a.TextMs + b.TextMs,
            a.SdpaTokenMajorMs + b.SdpaTokenMajorMs, a.SdpaHeadMajorMs + b.SdpaHeadMajorMs, a.KvUploadMs + b.KvUploadMs,
            a.BlockStreamMs + b.BlockStreamMs);
    }

    /// <summary>One latent frame's timings.</summary>
    internal sealed record FrameTiming(int Frame, StepSplit[] Steps, double DecodeMs, double CacheMs, double WallMs);
}

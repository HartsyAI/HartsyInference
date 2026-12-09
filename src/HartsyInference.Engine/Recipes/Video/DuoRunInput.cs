using System.Globalization;
using HartsyInference.Core.Backends;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>One Duo generation's input, checked against the request before anything is computed: the packed sample, the run read from its
/// folder, and the history rows the cache must hold. The reference comes one of three ways: pre-encoded rows in the folder
/// (<c>referenceVideo</c>, the expert and parity input), a portrait the folder names (<c>referenceImage</c>), or the request's one reference image.
/// For a portrait, <see cref="Portrait"/> holds it decoded upright and <see cref="DuoRun.ReferenceVideo"/> is empty until the pipeline encodes it.</summary>
internal sealed record DuoRunInput(DuoSampleInput Sample, DuoRun Run, int CacheRows)
{
    private const int PixelsPerLatent = 16;
    private const int SizeMultiple = 32;

    /// <summary>The portrait to encode into the reference rows, or null when the folder holds them.</summary>
    public ImageData? Portrait { get; init; }

    /// <summary>Reads the run folder named by the request. The geometry comes from the settings and the Intent row counts from the folder's
    /// file lengths; <see cref="DuoRunFiles.Read"/> then checks every file.</summary>
    /// <exception cref="ArgumentException">The request asks for something Duo does not do, or disagrees with the run folder.</exception>
    /// <exception cref="InvalidDataException">The run folder is malformed.</exception>
    public static DuoRunInput Read(VideoRequest request, VideoEffectiveSettings settings, MiniMaxH3Config config, bool distilled = false)
    {
        if (Unsupported(request, settings, distilled) is { } why)
        {
            throw new ArgumentException(why, nameof(request));
        }
        string folder = Option(request, DuoRecipePipeline.RunFolderKey)
            ?? throw new ArgumentException(
                $"Duo needs a run folder: set Extra[\"{DuoRecipePipeline.RunFolderKey}\"] to a folder with manifest.json.", nameof(request));
        int window = WindowFrames(request);
        DuoCodecSpec codec = DuoCodecSpec.Get("duo_5_17");
        int blocks = settings.Frames / codec.Frames;

        DuoRunShape shape = DuoRunFiles.ReadShape(folder, config.TextDim);
        if (shape.BodyRows.Count != blocks)
        {
            int held = shape.BodyRows.Count;
            throw new ArgumentException(
                $"The run folder holds {held} blocks ({held * codec.Frames} frames); the request asks for {settings.Frames} frames.",
                nameof(settings));
        }
        if (shape.SharedRows == 0)
        {
            throw new InvalidDataException("sharedText holds no rows; a Duo run needs the shared Intent rows.");
        }
        DuoGrid reference = new(1, settings.Height / PixelsPerLatent, settings.Width / PixelsPerLatent);
        DuoBlockInput[] inputs = new DuoBlockInput[blocks];
        for (int block = 0; block < blocks; block++)
        {
            inputs[block] = DuoBlockStream.BlockInput(block, shape.BodyRows[block], reference with { Frames = codec.Latents });
        }
        // The two shared spans take the same positions and see the same rows as one, so the whole span is passed as the description.
        DuoSampleInput sample = new()
        {
            SampleId = 0, SharedDescriptionRows = shape.SharedRows, SharedCueRows = 0, Reference = reference, Blocks = inputs,
            CleanBlocks = 0, NoisyBlocks = [],
        };

        int cacheRows = WindowCacheRows(sample, window, blocks);
        ImageData? portrait = ResolvePortrait(request, shape);
        DuoRun run = DuoRunFiles.Read(folder, sample, config.TextDim, config.VideoPatchDim, config.AudioLatentsDim, encodedReference: portrait is null);
        if (distilled != (run.Renoise is not null))
        {
            throw new ArgumentException(distilled
                ? "The distilled release re-noises between steps; the run folder needs renoiseVideo and renoiseAudio for every block."
                : "A causal release takes Euler steps; its run folder must not name renoiseVideo or renoiseAudio.", nameof(request));
        }
        float shift = settings.FlowShift ?? (float)(distilled ? DuoSchedule.DistillShift : DuoSchedule.CausalShift);
        if (run.Steps != settings.Steps || (float)run.Shift != shift)
        {
            throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
                $"The run folder was made for {run.Steps} steps at shift {run.Shift}; the request asks for {settings.Steps} at {shift}."),
                nameof(settings));
        }
        RequireStageGrid(run.Steps, run.Shift, distilled);
        return new DuoRunInput(sample, run, cacheRows) { Portrait = portrait };
    }

    /// <summary>The portrait to encode, from the request or the folder; null when the folder holds encoded rows. Exactly one source is accepted.</summary>
    /// <exception cref="ArgumentException">No reference, or more than one.</exception>
    /// <exception cref="InvalidDataException">The folder's portrait is not a PNG or JPEG the engine decodes.</exception>
    private static ImageData? ResolvePortrait(VideoRequest request, DuoRunShape shape)
    {
        ImageData? requested = request.ReferenceImages is { Count: > 0 } images ? images[0] : null;
        int sources = (requested is null ? 0 : 1) + (shape.ReferenceImage is null ? 0 : 1) + (shape.ReferenceLatent ? 1 : 0);
        if (sources != 1)
        {
            throw new ArgumentException(sources == 0
                ? "Duo needs a reference: a reference image on the request, or referenceImage or referenceVideo in the run folder's manifest."
                : "Duo takes one reference; the request's reference image, the folder's referenceImage and its referenceVideo are alternatives. Give one.",
                nameof(request));
        }
        if (requested is not null)
        {
            return requested;
        }
        if (shape.ReferenceImage is not { } path)
        {
            return null;
        }
        try
        {
            return ImageDataCodec.DecodeUpright(File.ReadAllBytes(path));
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or InvalidDataException)
        {
            throw new InvalidDataException($"referenceImage: '{Path.GetFileName(path)}' is not an image this engine can decode (8-bit RGB or RGBA PNG, or baseline JPEG). {ex.Message}", ex);
        }
    }

    /// <summary>The flow times of the release's own sampler, which the AdaLN tables hold: <c>grid(51, shift 1)</c> for the causal releases,
    /// <c>grid(5, shift 5)</c> for the distilled one.</summary>
    public static float[] StageTimes(bool distilled) => distilled
        ? DuoSchedule.Grid(DuoSchedule.DistillSteps, DuoSchedule.DistillShift)
        : DuoSchedule.Grid(DuoSchedule.CausalSteps, DuoSchedule.CausalShift);

    /// <summary>The first of <paramref name="needed"/> that <paramref name="held"/> lacks, compared by bits, or null.</summary>
    public static float? MissingTime(IEnumerable<float> needed, IEnumerable<float> held)
    {
        HashSet<int> bits = [.. held.Select(BitConverter.SingleToInt32Bits)];
        foreach (float time in needed)
        {
            if (!bits.Contains(BitConverter.SingleToInt32Bits(time)))
            {
                return time;
            }
        }
        return null;
    }

    /// <summary>The step counts up to the release's own whose F32 grid at <paramref name="shift"/> lies on the stage grid bit for bit. Rounding
    /// decides, not divisibility: at shift 1 the causal stage takes 1, 2, 5, 25 and 50, and the distilled stage at shift 5 takes 1, 2 and 4.</summary>
    public static IReadOnlyList<int> StepsOnStageGrid(double shift, bool distilled)
    {
        float[] stage = StageTimes(distilled);
        List<int> steps = [];
        for (int n = 1; n < stage.Length; n++)
        {
            if (MissingTime(DuoSchedule.Grid(n, shift), stage) is null)
            {
                steps.Add(n);
            }
        }
        return steps;
    }

    /// <summary>Refuses a run whose flow times the AdaLN tables cannot hold. The service checks a planned request before the weights load.</summary>
    /// <exception cref="ArgumentException">A time of the run's grid is not on the stage grid.</exception>
    internal static void RequireStageGrid(int steps, double shift, bool distilled)
    {
        if (MissingTime(DuoSchedule.Grid(steps, shift), StageTimes(distilled)) is not float missing)
        {
            return;
        }
        IReadOnlyList<int> fitting = StepsOnStageGrid(shift, distilled);
        throw new ArgumentException(string.Create(CultureInfo.InvariantCulture,
            $"{steps} steps at shift {shift} reach time {missing:R}, which is not on this release's {StageTimes(distilled).Length - 1}-step grid that the AdaLN tables hold. At shift {shift} the steps that fit are: {(fitting.Count == 0 ? "none" : string.Join(", ", fitting))}."),
            nameof(steps));
    }

    /// <summary>Bytes of the history this run keeps on the backend: F32 keys and values for every row of every block.</summary>
    public long HistoryBytes(MiniMaxH3Config config) => HistoryBytes(CacheRows, config);

    /// <summary>Bytes of <paramref name="rows"/> history rows on the backend: F32 keys and values in every block.</summary>
    public static long HistoryBytes(int rows, MiniMaxH3Config config) =>
        (long)rows * config.NumLayers * 2 * config.NumAttentionHeads * config.AttentionHeadDim * sizeof(float);

    /// <summary>Refuses a run whose memory plan (<see cref="DuoMemoryPlan"/>) cannot fit what the backend can still hand out, and returns the plan
    /// with whether the decoders' weights are placed for their calls. <paramref name="memory"/> is the caller's reading, so its log line and the
    /// decision read the same figures (null reads the backend).</summary>
    /// <exception cref="ArgumentException">The run does not fit.</exception>
    public (DuoMemoryPlan Plan, bool PlacesCodecs) RequireMemory(MiniMaxH3Config config, DuoCodecs codecs, int width, int height, IBackend backend,
        DeviceMemoryUsage? memory = null)
    {
        ArgumentNullException.ThrowIfNull(codecs);
        ArgumentNullException.ThrowIfNull(backend);
        DuoMemoryPlan plan = DuoMemoryPlan.For(this, config, codecs, width, height, backend);
        return (plan, plan.RequireFits(memory ?? backend.GetDeviceMemoryUsage(), width, height));
    }


    /// <summary>The history capacity, in rows, of a window of <paramref name="windowFrames"/> frames counting the current block (-1 keeps all
    /// <paramref name="runBlocks"/> blocks of the run). Every route sizes its <see cref="DuoStreamCache"/> here. The capacity holds every block of
    /// the window, the current one included: upstream (<c>MediaSession.current</c> @068e357) evicts to <c>window_start</c> before the denoise and
    /// commits the block beside the clean blocks it was denoised with, so the cache holds the whole window right after a commit.</summary>
    internal static int WindowCacheRows(DuoSampleInput sample, int windowFrames, int runBlocks)
    {
        DuoCodecSpec codec = DuoCodecSpec.Get("duo_5_17");
        int window = windowFrames == -1 ? runBlocks : Math.Min(windowFrames / codec.Frames, runBlocks);
        // A forward reads at most window - 1 clean blocks; the capacity adds room for the current block's commit.
        return HistoryRows(sample, Math.Max(0, window - 1)) + BlockRows(sample);
    }

    /// <summary>The rows one committed block takes in the history: its video rows and both audio channels.</summary>
    internal static int BlockRows(DuoSampleInput sample) => sample.Blocks[0].Video.VideoRows + (2 * sample.Blocks[0].AudioSteps);

    /// <summary>The reference, the shared rows and <paramref name="historyBlocks"/> clean blocks. Refuses a run whose history plus current
    /// block passes the cached forward's row limit, before any work.</summary>
    internal static int HistoryRows(DuoSampleInput sample, int historyBlocks)
    {
        DuoBlockInput first = sample.Blocks[0];
        int blockRows = first.Video.VideoRows + (2 * first.AudioSteps);
        long rows = sample.Reference.VideoRows + sample.SharedDescriptionRows + ((long)historyBlocks * blockRows);
        int bodyRows = sample.Blocks.Max(b => b.BodyTextRows);
        int multiple = DuoLayoutBuilder.Multiple;
        long current = ((long)bodyRows + blockRows + multiple - 1) / multiple * multiple;
        if (rows + current > MiniMaxH3Transformer.MaxDuoDenseBiasRows)
        {
            throw new ArgumentException(
                $"The history ({rows} rows) and one block ({current} rows) pass the cached forward's {MiniMaxH3Transformer.MaxDuoDenseBiasRows} "
                + $"rows. Lower Extra[\"{DuoRecipePipeline.WindowFramesKey}\"] or the resolution.", nameof(sample));
        }
        return (int)rows;
    }

    /// <summary>Why Duo cannot run the request, from the request and its settings alone; null when it can.</summary>
    public static string? Unsupported(VideoRequest request, VideoEffectiveSettings settings, bool distilled)
    {
        if (!string.IsNullOrWhiteSpace(request.Prompt) || !string.IsNullOrWhiteSpace(request.NegativePrompt))
        {
            return "Duo reads no prompt or negative prompt: the Intent rows come from the run folder. Leave both empty.";
        }
        if (settings.CfgScale != 1f)
        {
            return "Duo samples without guidance; the guidance scale must be 1.";
        }
        if ((settings.Sampler is not null && (distilled || !settings.Sampler.Equals("euler", StringComparison.OrdinalIgnoreCase)))
            || settings.Scheduler is not null || settings.AudioFlowShift is not null)
        {
            return "Duo runs its release's own solver with one flow shift; leave the sampler, scheduler and audio flow shift unset.";
        }
        if (settings.Fps != DuoCodecSpec.Fps || (request.Fps is int fps && fps != DuoCodecSpec.Fps))
        {
            return $"Duo runs at {DuoCodecSpec.Fps} fps; its audio is cut to that clock.";
        }
        if (request.TrimVideoStartFrames != 0 || request.TrimVideoEndFrames != 0 || request.VideoBoomerang)
        {
            return "Duo returns audio on the video clock; trim and boomerang would break the sync.";
        }
        if (request.ReferenceImages is { Count: > 1 })
        {
            return $"Duo takes one reference image, the assistant's portrait; got {request.ReferenceImages.Count}.";
        }
        // A relative folder is resolved later (under the models root over HTTP), so only an absolute one is read here.
        if (request.ReferenceImages is { Count: 1 } && Option(request, DuoRecipePipeline.RunFolderKey) is { } folder && Path.IsPathRooted(folder)
            && DuoRunFiles.NamesReference(folder) == true)
        {
            return "Duo takes one reference; the run folder already names referenceVideo or referenceImage, so leave the request's reference image out.";
        }
        if (settings.Width <= 0 || settings.Height <= 0 || settings.Width % SizeMultiple != 0 || settings.Height % SizeMultiple != 0)
        {
            return $"Duo sizes are multiples of {SizeMultiple}; got {settings.Width}x{settings.Height}.";
        }
        if (settings.Frames <= 0 || settings.Frames % DuoCodecSpec.Get("duo_5_17").Frames != 0)
        {
            return $"Duo generates whole 17-frame blocks; got {settings.Frames} frames.";
        }
        return null;
    }

    private static int WindowFrames(VideoRequest request)
    {
        string? text = Option(request, DuoRecipePipeline.WindowFramesKey);
        if (text is null)
        {
            return DuoRecipePipeline.DefaultWindowFrames;
        }
        // Two blocks, so at least one clean block of history; upstream also accepts one (no history at all), which the engine does not offer.
        int smallest = 2 * DuoCodecSpec.Get("duo_5_17").Frames;
        return int.TryParse(text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out int frames)
            && (frames == -1 || frames >= smallest)
            ? frames
            : throw new ArgumentException(
                $"Extra[\"{DuoRecipePipeline.WindowFramesKey}\"] must be -1 (all history) or at least {smallest} frames; got '{text}'.",
                nameof(request));
    }

    private static string? Option(VideoRequest request, string key)
    {
        string? text = request.Extra.TryGetValue(key, out object? value) ? Convert.ToString(value, CultureInfo.InvariantCulture) : null;
        return string.IsNullOrWhiteSpace(text) ? null : text;
    }
}

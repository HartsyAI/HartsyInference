using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Transformer;

/// <summary>Per-stage headroom-guarded weight preload for a layer-split <see cref="LlmPlacement"/> — shared by every staged generation driver (<see cref="Generation.TextGenerationPipeline"/>, the VLM generators) so the budget/logging loop isn't copy-pasted per driver; without it, auto-promotion's size floor leaves every small weight (norms, gates) host-side forever on a stage, and each eager step re-uploads them.</summary>
internal static class StagedWeightPreload
{
    private const long BaseHeadroomBytes = 2L << 30;

    /// <summary>Sees the file ranges each <see cref="ReleaseResidentFilePages"/> call gives back, on every platform (the drop itself is Linux only).</summary>
    // Test seam: the staged tests subscribe to verify which file ranges a preload advised away.
    internal static Action<IReadOnlyList<MappedFileRange>>? ReleaseObserver;

    /// <summary>Uploads each stage's weight slice up to its own free-VRAM headroom (base 2 GB per stage, plus <paramref name="lastStageExtraHeadroom"/> reserved on the LAST stage only — e.g. the F32 embed table graph decode later materializes there; 0 for drivers that never enter graph decode). The lazy per-op upload path covers anything skipped, landing on the right device by construction since each layer's ops run on its own stage backend.</summary>
    /// <param name="dropFilePages">Whether the stage's resident weights give their mapped file pages back when <see cref="EngineKnobs.DropResidentFilePages"/> is unset.</param>
    public static void Preload(GenericTransformer model, LlmPlacement placement, long lastStageExtraHeadroom = 0, bool dropFilePages = false)
    {
        for (int s = 0; s < placement.Stages.Count; s++)
        {
            LlmStage stage = placement.Stages[s];
            bool last = s == placement.Stages.Count - 1;
            long stageHeadroom = BaseHeadroomBytes + (last ? lastStageExtraHeadroom : 0);
            long stageFree = stage.Backend.FreeMemoryBytes();
            if (stageFree <= stageHeadroom) continue;
            long stageBudget = stageFree - stageHeadroom;
            List<Tensor> stageLoad = [];
            foreach (Tensor t in model.EnumerateStageWeights(stage.StartLayer, stage.EndLayer,
                isFirstStage: s == 0, isLastStage: last, includeRedundantSplits: false))
            {
                long bytes = Tensor.ComputeByteSize(t.Shape, t.DType);
                if (stageBudget - bytes < 0) continue;
                stageBudget -= bytes;
                stageLoad.Add(t);
            }
            HartsyInference.Core.Logging.Logs.Info(
                $"[preload] stage {s} [{stage.StartLayer},{stage.EndLayer}) kept={stageLoad.Count} on its device.");
            stage.Backend.PreloadWeights(stageLoad);
            if (EngineKnobs.DropResidentFilePages.Value ?? dropFilePages)
                TryReleaseResidentFilePages(model, stage.Backend, stage.StartLayer, stage.EndLayer, s == 0, last, $"stage {s}");
        }
    }

    /// <summary><see cref="ReleaseResidentFilePages"/> as a best-effort step: a failure is logged and the load goes on with the pages kept.</summary>
    public static long TryReleaseResidentFilePages(GenericTransformer model, IBackend backend, int start, int end, bool isFirstStage, bool isLastStage,
        string label)
    {
        try
        {
            return ReleaseResidentFilePages(model, backend, start, end, isFirstStage, isLastStage, label);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            HartsyInference.Core.Logging.Logs.Warning($"[preload] {label}: advising the resident weights' file pages away failed; they stay cached. {ex.Message}");
            return 0;
        }
    }

    /// <summary>Advises away the mapped file pages of the weights in layers <c>[start, end)</c> (and the stage's non-layer weights) that are resident on
    /// <paramref name="backend"/>, plus the split gate/up and q/k/v originals of every fused layer: their bytes reach the device only through the fused
    /// copy, resident or streamed. Nothing else is touched, so a weight that streams per use keeps its pages, and so does the embedding (a tied head
    /// that is resident is still gathered on the host).</summary>
    /// <returns>The bytes advised (0 off Linux).</returns>
    public static long ReleaseResidentFilePages(GenericTransformer model, IBackend backend, int start, int end, bool isFirstStage, bool isLastStage,
        string label)
    {
        Tensor? embedding = model.EmbeddingTable;
        List<Tensor> release = [];
        foreach (Tensor t in model.EnumerateStageWeights(start, end, isFirstStage, isLastStage, includeRedundantSplits: false))
            if (!ReferenceEquals(t, embedding) && backend.IsWeightResident(t)) release.Add(t);
        for (int layer = start; layer < end; layer++)
        {
            HashSet<Tensor> primary = new(model.EnumerateStageWeights(layer, layer + 1, false, false, includeRedundantSplits: false),
                ReferenceEqualityComparer.Instance);
            foreach (Tensor t in model.EnumerateStageWeights(layer, layer + 1, false, false, includeRedundantSplits: true))
                if (!primary.Contains(t)) release.Add(t);
        }
        IReadOnlyList<MappedFileRange> ranges = MappedFilePages.Of(release);
        if (ranges.Count == 0) return 0;
        ReleaseObserver?.Invoke(ranges);
        long requested = ranges.Sum(static r => r.Length);
        long dropped = MappedFilePages.Drop(ranges);
        HartsyInference.Core.Logging.Logs.Info(OperatingSystem.IsLinux()
            ? $"[preload] {label}: advised away {dropped / (1024.0 * 1024.0):F1} MiB of host file pages (of {requested / (1024.0 * 1024.0):F1} MiB "
                + "mapped) under weights resident on the device and split originals of fused layers."
            : $"[preload] {label}: {requested / (1024.0 * 1024.0):F1} MiB of mapped weights are resident on the device or superseded by fused copies; "
                + "their file pages are left to the OS (advising them away is Linux only).");
        return dropped;
    }
}

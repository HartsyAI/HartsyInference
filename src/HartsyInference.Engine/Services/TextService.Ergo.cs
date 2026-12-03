using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Models.Ergo;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>Kept free on every Ergo stage for workspace, activations and the collectives' buffers, on top of the KV the plan charges per layer.</summary>
    internal const long ErgoStageReserveBytes = 3L << 30;

    /// <summary>An Ergo load decided before anything is unloaded: the stage devices with their layer ranges, the checkpoint's bytes, and the admission the deployment enforces.</summary>
    private sealed record ErgoLoadPlan(SplitPlan Split, ErgoLayerBytes Bytes, ErgoAdmission Admission, bool Cpu);

    /// <summary>Refuses an Ergo placement the model cannot run, by name: tensor parallelism (not implemented), a layer split over anything but CUDA devices, and a single device that is not CPU or CUDA.</summary>
    /// <exception cref="NotSupportedException">The placement is not one Ergo runs.</exception>
    internal static void RequireRunnableErgoPlacement(IReadOnlyList<string> devices, int tensorParallelDegree)
    {
        if (tensorParallelDegree > 1)
            throw new NotSupportedException($"Ergo has no tensor-parallel path; the engine's tensor-parallel degree is {tensorParallelDegree}. Name several CUDA devices without tensor parallelism to split its layers over them.");
        foreach (string device in devices)
        {
            string kind = BackendFactory.Kind(device);
            bool cuda = string.Equals(kind, "cuda", StringComparison.OrdinalIgnoreCase);
            bool cpu = string.Equals(kind, "cpu", StringComparison.OrdinalIgnoreCase);
            if (devices.Count >= 2 && !cuda)
                throw new NotSupportedException($"An Ergo layer split runs on CUDA devices only; '{device}' is not one ({string.Join(" + ", devices)}).");
            if (!cuda && !cpu)
                throw new NotSupportedException($"Ergo runs on CPU or CUDA; '{device}' has not been run. Name a CUDA device.");
        }
    }

    /// <summary>Plans an Ergo load from the checkpoint's own byte counts and each device's free memory. A plan that does not fit is refused by name, and explicit split ratios are checked the same way,
    /// so no request can place a stage on a device that cannot hold it. Callers whose slot holds a model unload it first (see <see cref="LoadHfDirectory"/>): the free figures must not count memory
    /// the model being replaced still holds.</summary>
    private ErgoLoadPlan PlanErgo(string deviceKey, HfCheckpointInfo checkpoint)
    {
        string[] split = ResolveShardDevices(deviceKey);
        string[] devices = split.Length >= 2 ? split : [deviceKey];
        RequireRunnableErgoPlacement(devices, _engine.Placement.TensorParallelDegree);
        try
        {
            ErgoHfConfig config = ErgoHfConfig.Load(checkpoint.ConfigPath);
            bool cpu = string.Equals(BackendFactory.Kind(devices[0]), "cpu", StringComparison.OrdinalIgnoreCase);
            ErgoLayerBytes bytes = ErgoLayerBytes.Read(checkpoint.Root, config, widenToF32: cpu);
            ErgoAdmission admission = ErgoAdmission.For(config);
            long[] free;
            if (cpu)
            {
                long availableKb = ReadAvailableMemoryKb();
                if (availableKb < 0) Logs.Warning("[TextService] Free host memory is unknown, so the Ergo memory guard is off; a load larger than RAM will not be refused.");
                free = [availableKb < 0 ? long.MaxValue : availableKb * 1024];
            }
            else
            {
                IReadOnlyList<GpuTopologyInfo> topology = CudaTopology.Probe();
                free = [.. devices.Select(d => FreeCudaBytes(topology, d))];
            }
            IReadOnlyList<float>? ratios = devices.Length >= 2 && !deviceKey.Contains('+') ? _engine.Placement.ShardRatios : null;
            // On the CPU the mapped embedding is resident too, so it counts with the head.
            SplitPlan plan = PlanErgoFit(devices, free, bytes, admission, ratios, cpu);
            if (!plan.Feasible)
                throw new HartsyInferenceException($"Cannot load Ergo '{Path.GetFileName(checkpoint.Root.TrimEnd(Path.DirectorySeparatorChar))}': {plan.Reason}.");
            Logs.Info($"[TextService] Ergo placement: {plan.Reason}");
            return new ErgoLoadPlan(plan, bytes, admission, cpu);
        }
        catch (Exception ex) when (ex is InvalidDataException or ArgumentException or InvalidOperationException)
        {
            throw new HartsyInferenceException($"Cannot plan the Ergo load of '{checkpoint.Root}': {ex.Message}", ex);
        }
    }

    /// <summary>The fit check of an Ergo load: <paramref name="bytes"/> over <paramref name="devices"/> with <paramref name="free"/> bytes each, the admitted context's KV charged to every layer. Pure, so the
    /// planner's refusals are testable without a device.</summary>
    internal static SplitPlan PlanErgoFit(IReadOnlyList<string> devices, IReadOnlyList<long> free, ErgoLayerBytes bytes, ErgoAdmission admission, IReadOnlyList<float>? ratios, bool cpu) =>
        ByteWeightedSplitPlanner.Plan(devices, free, bytes.Layers, bytes.HeadBytes + (cpu ? bytes.HostBytes : 0), cpu ? 0 : ErgoStageReserveBytes, admission.KvBytesPerLayerAtMaxContext, ratios);

    private static long FreeCudaBytes(IReadOnlyList<GpuTopologyInfo> topology, string device)
    {
        int ordinal = BackendFactory.ParseOrdinal(device);
        foreach (GpuTopologyInfo gpu in topology)
            if (gpu.Ordinal == ordinal) return gpu.FreeMemoryBytes;
        throw new HartsyInferenceException($"CUDA device '{device}' was not found, so an Ergo layer split cannot be planned onto it.");
    }

    /// <summary>Loads an Ergo directory over the stages of <paramref name="plan"/>: the model (MXFP4 experts as views of the mapped stacks), one backend per stage, each stage's weights preloaded in groups, and the
    /// admission on the pipeline. A failure disposes everything it built; the slot is already unloaded.</summary>
    private void LoadErgoDirectory(TextDeviceSlot slot, ErgoLoadPlan plan, HfCheckpointInfo checkpoint, string path)
    {
        DisposeStageBackends(slot);
        GgufLanguageModel? model = null;
        List<IBackend> backends = [];
        try
        {
            model = HfTextDirectoryLoader.LoadErgo(checkpoint, widenToF32: plan.Cpu);
            List<LlmStage> stages = [];
            foreach (SplitStage stage in plan.Split.Stages)
            {
                IBackend backend = CreateBackendFor(stage.Device);
                backends.Add(backend);
                stages.Add(new LlmStage(backend, stage.StartLayer, stage.EndLayer));
            }
            LlmPlacement placement = new([.. stages]);
            if (!plan.Cpu)
            {
                for (int s = 0; s < stages.Count; s++)
                    stages[s].Backend.PreloadWeightGroups(model.Transformer.EnumerateStageWeightGroups(stages[s].StartLayer, stages[s].EndLayer, isFirstStage: s == 0, isLastStage: s == stages.Count - 1));
            }
            TextGenerationPipeline pipeline = new(model.Transformer, model.Tokenizer, placement.LastBackend, model.Template, placement)
            {
                Admission = plan.Admission.Check,
            };
            slot.Model = model;
            slot.Placement = placement;
            slot.Backend = placement.LastBackend;
            slot.ExtraStageBackends = [.. backends.Where(b => !ReferenceEquals(b, placement.LastBackend))];
            slot.Pipeline = pipeline;
            slot.Scheduler = null;
            slot.PlannedPlacement = null;
            slot.PlacementRequested = null;
            slot.CacheWeightCastsApplied = null;
            slot.PreloadRedundantWeightSplitsApplied = false;
            slot.LoadedPath = path;
        }
        catch
        {
            // Backends first (they free device memory that may hold copies of the mapped weights), then the model that owns the mapping: UnloadSlot's order.
            foreach (IBackend backend in backends)
            {
                try { backend.Dispose(); }
                catch (Exception ex) { Logs.Debug($"[TextService] Disposing an Ergo stage backend failed: {ex.Message}"); }
            }
            model?.Dispose();
            throw;
        }
        Logs.Info($"[TextService] Loaded Ergo '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}': "
            + string.Join(" + ", plan.Split.Stages.Select(s => $"{s.Device}[{s.StartLayer},{s.EndLayer})")) + $", admitting {plan.Admission.MaxContextTokens} tokens of context.");
    }
}

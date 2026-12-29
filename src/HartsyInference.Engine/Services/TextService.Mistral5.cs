using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Models.Mistral5;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    private void LoadMistral5(TextDeviceSlot slot, string deviceKey, string path, MemoryPolicy policy, TextRequest request, CancellationToken cancel)
    {
        if (deviceKey != "cpu" || ResolveShardDevices(deviceKey).Length > 1 || _engine.Placement.TensorParallelDegree > 1
            || TextPlacementModes.Parse(request.Placement) is not (TextPlacementMode.Auto or TextPlacementMode.Cpu))
        {
            throw new NotSupportedException("Mistral 5 preview requires a single CPU placement. Select the CPU device explicitly.");
        }
        if (!policy.AllowsCpuCompute || !policy.AllowsStorage)
            throw new NotSupportedException("Mistral 5 preview requires CPU computation and local storage reads.");

        RequireNoVideo(request);
        if (request.Tools is { Count: > 0 } || request.Messages.Any(static message =>
            message.Images is { Count: > 0 } || message.Role == TextRole.Tool || message.ToolCalls is { Count: > 0 }))
        {
            throw new NotSupportedException("Mistral 5 preview accepts text turns without images or tools.");
        }

        if (KeepsLoadedModel(slot, path, hfDirectory: Directory.Exists(path)) && slot.HostReference is Mistral5TextModel loaded)
        {
            int needed = Mistral5Positions(request, loaded.Tokenizer, loaded.Template);
            if (needed <= loaded.MaxTokens)
            {
                ValidateMistral5Budget(loaded.WorkingBytes, policy);
                return;
            }
        }

        IBackend backend = CreateBackendFor("cpu");
        Mistral5TextModel? model = null;
        Mistral5Checkpoint? checkpoint = null;
        ResidencyPlan plan;
        try
        {
            cancel.ThrowIfCancellationRequested();
            checkpoint = Mistral5Checkpoint.Open(path);
            ILlmTokenizer tokenizer = Mistral5TextModel.LoadTokenizer(path, checkpoint.Config.VocabularySize);
            Mistral5ChatTemplate template = new();
            int window = checkpoint.Config.ContextLength;
            int positions = Mistral5Positions(request, tokenizer, template);
            if (positions > window && !request.IsLoadOnly)
                throw new NotSupportedException($"Mistral 5 needs {positions} positions. The checkpoint supports {window}.");
            int capacity = Math.Min(window, Math.Max(positions, TextRequest.DefaultMaxTokens + 1));
            int maxChunk = Math.Min(32, capacity);
            long required = checkpoint.EstimateHostBytes(capacity, maxChunk);
            long free = MemoryReservation.SampleHost(_engine.HostMemoryProbe, cancel).Available.LoadRoom(allowStorage: true)
                ?? throw new NotSupportedException("Mistral 5 preview needs a physical RAM reading for CPU admission.");
            long limit = Math.Min(policy.RamLimitBytes ?? long.MaxValue, free);
            if (checked(required + (policy.RamReserveBytes ?? 0)) > limit)
            {
                checkpoint.MapDenseProjections = true;
                required = checkpoint.EstimateHostBytes(capacity, maxChunk);
                Logs.Info($"[TextService] Mistral 5 preview will read mapped CPU projections with {required} working bytes.");
            }
            ValidateMistral5Budget(required, policy);
            long scratch = checkpoint.EstimateScratchBytes(capacity, maxChunk);
            using MemoryReservation claim = ReserveMistral5Host(required, policy, cancel);
            (long dense, long experts) = checkpoint.EstimateMappedBytes();
            long sequence = checkpoint.EstimateSequenceBytes(capacity);
            plan = ResidencyPlanner.Plan(new ResidencyDemand
            {
                DenseBytes = dense,
                ExpertBytes = experts,
                EngramBytes = 0,
                HeadroomBytes = policy.RamReserveBytes ?? 0,
                WorkingSet = new Dictionary<ResidencyAccount, long>
                {
                    [ResidencyAccount.DenseWeights] = required - scratch - sequence,
                    [ResidencyAccount.KvCache] = sequence,
                    [ResidencyAccount.Activations] = scratch,
                },
            }, Math.Min(policy.RamLimitBytes ?? long.MaxValue, free));
            model = new Mistral5TextModel(backend, checkpoint, tokenizer, capacity, maxChunk, required, cancel);
            checkpoint = null;
            cancel.ThrowIfCancellationRequested();
            UnloadSlot(slot, reclaim: true);
            DisposeSlotBackends(slot);
        }
        catch
        {
            model?.Dispose();
            checkpoint?.Dispose();
            backend.Dispose();
            throw;
        }
        slot.HostReference = model;
        BindHostReference(slot, path, backend, [], plan);
        Logs.Info($"[TextService] Mistral 5 preview loaded on CPU with {model.MaxTokens} positions.");
    }

    private static int Mistral5Positions(TextRequest request, ILlmTokenizer tokenizer, IChatTemplate template)
    {
        if (request.IsLoadOnly)
            return TextRequest.DefaultMaxTokens + 1;

        bool raw = NeedsRawCompletion(template, tokenizer);
        GenerationRequest generation = BuildRequest(request, raw, tokenizer);
        int prompt = PromptBuilder.BuildPromptIds(generation, tokenizer, template).Length;
        int output = generation.ForcedTokenIds?.Count ?? generation.MaxTokens;
        return Math.Max(checked(prompt + output), generation.PrefixCacheCapacityHint ?? 0);
    }

    private static void ValidateMistral5Budget(long workingBytes, MemoryPolicy policy)
    {
        long headroom = policy.RamReserveBytes ?? 0;
        if (policy.RamLimitBytes is long cap && checked(workingBytes + headroom) > cap)
        {
            string reason = MemoryReservation.LimitReason("Mistral 5 CPU working set and reserve", workingBytes + headroom, cap);
            throw new HartsyInferenceException(reason);
        }
    }

    private MemoryReservation ReserveMistral5Host(long bytes, MemoryPolicy policy, CancellationToken cancel) =>
        MemoryReservation.AcquireHost(() =>
        {
            HostMemoryReading room = _engine.HostMemoryProbe();
            long available = room.LoadRoom(allowStorage: true)
                ?? throw new NotSupportedException("Mistral 5 preview needs a physical RAM reading for CPU admission.");
            return room with { AnonymousRoomBytes = Math.Max(0, available - (policy.RamReserveBytes ?? 0)) };
        }, bytes, cancel);
}

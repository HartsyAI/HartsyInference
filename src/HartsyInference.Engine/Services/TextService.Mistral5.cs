using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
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
    private static bool FitsMistral5Budget(long workingBytes, MemoryPolicy policy) =>
        policy.RamLimitBytes is not long cap || checked(workingBytes + (policy.RamReserveBytes ?? 0)) <= cap;

    // Adding an image can require mapped projections even when the cached decoder has enough context.
    internal static bool CanReuseMistral5(int needed, int capacity, long workingBytes, long mediaBytes, MemoryPolicy policy)
    {
        if (needed > capacity) return false;
        if (mediaBytes > 0) return FitsMistral5Budget(checked(workingBytes + mediaBytes), policy);
        // Preserve the text-only refusal when a caller tightens the cap on a warm decoder.
        ValidateMistral5Budget(workingBytes, policy);
        return true;
    }

    // Reuse charges only the incremental run allocation against live RAM. The full working set counts against the policy.
    internal static bool FitsMistral5Host(HostMemoryReading room, long bytes, MemoryPolicy policy) =>
        room.LoadRoom(allowStorage: true) is long free && checked(bytes + (policy.RamReserveBytes ?? 0)) <= free
        && (room.AvailableCommitBytes is not long commit || bytes <= commit);

    private static bool AllowsMistral5Fallback(TextDeviceSlot slot, MemoryPolicy policy) =>
        slot.Lock.CurrentCount == 0 && !slot.HasLeases && !slot.KeepUntilUnload && slot.RetainedKvBytes == 0
        && slot.Scheduler is null && slot.SchedulerPool is null && policy.Retention != "keep" && policy.AllowFallback != false;

    /// <summary>Try mapped projections when widening fails admission or a longer image turn must keep the warm decoder during load.</summary>
    internal static bool ShouldMapMistral5(TextDeviceSlot slot, TextRequest request, MemoryPolicy policy,
        HostMemoryReading room, long required, long retained, bool growingImage, bool deployed)
    {
        if (!FitsMistral5Host(room, required, policy) || !FitsMistral5Budget(required, policy)) return true;
        return growingImage && retained > 0 && !deployed && request.AlwaysFreeMemory == false
            && AllowsMistral5Fallback(slot, policy) && !FitsMistral5Budget(checked(required + retained), policy);
    }

    // Only reclaim a replaceable cache when both decoders cannot coexist. Never count expected savings as free RAM.
    internal static bool CanReleaseMistral5(TextDeviceSlot slot, TextRequest request, MemoryPolicy policy,
        HostMemoryReading room, long required, long retained = 0) =>
        AllowsMistral5Fallback(slot, policy) && request.AlwaysFreeMemory != false && FitsMistral5Budget(required, policy)
        && room.LoadRoom(allowStorage: true).HasValue
        && (!FitsMistral5Host(room, required, policy) || !FitsMistral5Budget(checked(required + retained), policy))
        && (room.TotalBytes is not long total || checked(required + (policy.RamReserveBytes ?? 0)) <= total);

    // A longer image prompt can require more context in either projection mode.
    internal static bool ReleaseBeforeMistral5Load(TextDeviceSlot slot, TextRequest request, MemoryPolicy policy,
        HostMemoryReading room, long required, long retained, bool deployed)
    {
        ValidateMistral5Budget(required, policy);
        if (retained == 0) return false;
        if (!deployed && CanReleaseMistral5(slot, request, policy, room, required, retained)) return true;
        ValidateMistral5Budget(checked(required + retained), policy);
        return false;
    }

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
            message.Role == TextRole.Tool || message.ToolCalls is { Count: > 0 }))
        {
            throw new NotSupportedException("Mistral 5 preview accepts chat turns without tools.");
        }
        ImageData? image = Mistral5Image(request);

        long retained = 0;
        bool growingImage = false;
        if (KeepsLoadedModel(slot, path, hfDirectory: Directory.Exists(path)) && slot.HostReference is Mistral5TextModel loaded)
        {
            Mistral5VisionTower? vision = image is null ? null : loaded.VisionTower();
            int needed = Mistral5Positions(request, loaded.Tokenizer, loaded.Template, image, vision);
            long media = image is null ? 0 : loaded.EstimateVisionBytes(image.Width, image.Height);
            if (CanReuseMistral5(needed, loaded.MaxTokens, loaded.WorkingBytes, media, policy)
                && (image is null || FitsMistral5Host(MemoryReservation.SampleHost(_engine.HostMemoryProbe, cancel).Available,
                    checked(loaded.ScratchBytes + media), policy)))
            {
                return;
            }
            // Live free memory already excludes the resident decoder. The request's RAM limit does not.
            retained = checked(loaded.WorkingBytes - loaded.ScratchBytes);
            growingImage = image is not null && needed > loaded.MaxTokens;
        }

        IBackend backend = CreateBackendFor("cpu");
        Mistral5TextModel? model = null;
        Mistral5Checkpoint? checkpoint = null;
        ResidencyPlan plan;
        try
        {
            cancel.ThrowIfCancellationRequested();
            checkpoint = Mistral5Checkpoint.Open(path);
            Mistral5VisionTower? vision = image is null ? null : checkpoint.VisionTower();
            ILlmTokenizer tokenizer = Mistral5TextModel.LoadTokenizer(path, checkpoint.Config.VocabularySize);
            Mistral5ChatTemplate template = new();
            int window = checkpoint.Config.ContextLength;
            int positions = Mistral5Positions(request, tokenizer, template, image, vision);
            if (positions > window && !request.IsLoadOnly)
                throw new NotSupportedException($"Mistral 5 needs {positions} positions. The checkpoint supports {window}.");
            int capacity = Math.Min(window, Math.Max(positions, TextRequest.DefaultMaxTokens + 1));
            int maxChunk = Math.Min(32, capacity);
            long media = image is null ? 0 : checkpoint.EstimateVisionBytes(image.Width, image.Height);
            long required = checked(checkpoint.EstimateHostBytes(capacity, maxChunk) + media);
            HostMemoryReading room = MemoryReservation.SampleHost(_engine.HostMemoryProbe, cancel).Available;
            if (ShouldMapMistral5(slot, request, policy, room, required, retained, growingImage,
                deployed: growingImage && DeploymentUses(deviceKey)))
            {
                checkpoint.MapDenseProjections = true;
                required = checked(checkpoint.EstimateHostBytes(capacity, maxChunk) + media);
                Logs.Info($"[TextService] Mistral 5 preview will read mapped CPU projections with {required} working bytes.");
            }
            bool releaseFirst = ReleaseBeforeMistral5Load(slot, request, policy, room, required, retained,
                deployed: retained > 0 && DeploymentUses(deviceKey));
            if (releaseFirst)
            {
                cancel.ThrowIfCancellationRequested();
                UnloadSlot(slot, reclaim: true);
                DisposeSlotBackends(slot);
                room = MemoryReservation.SampleHost(_engine.HostMemoryProbe, cancel).Available;
            }
            long free = room.LoadRoom(allowStorage: true)
                ?? throw new NotSupportedException("Mistral 5 preview needs a physical RAM reading for CPU admission.");
            long scratch = checked(checkpoint.EstimateScratchBytes(capacity, maxChunk) + media);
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
            if (!releaseFirst)
            {
                UnloadSlot(slot, reclaim: true);
                DisposeSlotBackends(slot);
            }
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

    private static int Mistral5Positions(TextRequest request, ILlmTokenizer tokenizer, IChatTemplate template,
        ImageData? image, Mistral5VisionTower? vision)
    {
        if (request.IsLoadOnly)
            return TextRequest.DefaultMaxTokens + 1;

        bool raw = NeedsRawCompletion(template, tokenizer);
        GenerationRequest generation = BuildRequest(request, raw, tokenizer);
        int prompt = image is null ? PromptBuilder.BuildPromptIds(generation, tokenizer, template).Length
            : Mistral5ImageTokens(generation, tokenizer, (Mistral5ChatTemplate)template, vision!, image).Tokens.Length;
        int output = generation.ForcedTokenIds?.Count ?? generation.MaxTokens;
        return Math.Max(checked(prompt + output), generation.PrefixCacheCapacityHint ?? 0);
    }

    private static ImageData? Mistral5Image(TextRequest request)
    {
        int count = request.Messages.Sum(static message => message.Images?.Count ?? 0);
        if (count == 0) return null;
        TextMessage? last = request.Messages.LastOrDefault(static message => message.Role == TextRole.User);
        if (count != 1 || last?.Images is not { Count: 1 } || request.RawTokenIds is not null)
            throw new NotSupportedException("Mistral 5 image input requires one image on the last user turn and a chat prompt.");
        if (last.Images[0] is not ImageData image || image.Width <= 0 || image.Height <= 0)
            throw new ArgumentException("Mistral 5 requires an RGB24 image with positive dimensions.", nameof(request));

        long pixels = (long)image.Width * image.Height;
        if (pixels > int.MaxValue / 3 || image.Rgb is null || image.Rgb.Length != pixels * 3)
            throw new ArgumentException("Mistral 5 requires an RGB24 buffer that matches the image dimensions.", nameof(request));
        if (request.ForcedTokenIds is not null || request.ReturnTokenScores)
            throw new HartsyInferenceException("Teacher forcing and token scores are served for text-only transformer models.");
        return image;
    }

    private static (int[] Tokens, int[] Positions) Mistral5ImageTokens(GenerationRequest request, ILlmTokenizer tokenizer,
        Mistral5ChatTemplate template, Mistral5VisionTower vision, ImageData image)
    {
        (int rows, int columns) = vision.ImageGrid(image.Width, image.Height);
        return template.EncodeImage(tokenizer, request.EffectiveMessages()!, request.EnableThinking, request.ReasoningEffort, rows, columns);
    }

    private GenOutcome RunMistral5Image(TextDeviceSlot slot, Mistral5TextModel model, TextRequest request, ImageData image,
        Action<TextChunk>? sink, long diagnosticId, CancellationToken cancel)
    {
        Mistral5VisionTower vision = model.VisionTower();
        GenerationRequest generation = BuildRequest(request, false, model.Tokenizer);
        (int[] tokens, int[] positions) = Mistral5ImageTokens(generation, model.Tokenizer,
            (Mistral5ChatTemplate)model.Template, vision, image);
        long started = Stopwatch.GetTimestamp();
        using Tensor pixels = vision.PreprocessRgb(image.Rgb, image.Width, image.Height);
        using Tensor features = vision.Encode(slot.Backend!, pixels, cancel);
        double encodeMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        GenOutcome result = model.WithImage(new Mistral5ImageRows(positions, features),
            () => RunText(slot, request, sink, diagnosticId, cancel, tokens));
        return result with { PrefillMilliseconds = encodeMs + result.PrefillMilliseconds };
    }

    private static void ValidateMistral5Budget(long workingBytes, MemoryPolicy policy)
    {
        long headroom = policy.RamReserveBytes ?? 0;
        if (!FitsMistral5Budget(workingBytes, policy) && policy.RamLimitBytes is long cap)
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

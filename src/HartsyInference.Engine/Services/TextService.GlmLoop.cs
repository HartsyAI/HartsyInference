using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    private void LoadGlmLoop(TextDeviceSlot slot, HfCheckpointInfo checkpoint, string path, MemoryPolicy limits,
        TextRequest request, CancellationToken cancel)
    {
        long budget = GlmLoopHostPlanner.RequireBudget(_engine.Options.Glm54StreamingBudgetBytes);
        if (KeepsLoadedModel(slot, path, hfDirectory: true))
        {
            if (slot.HostReference is not GlmLoopTextModel loaded)
                throw new NotSupportedException("The model type at this path changed. Unload it before loading GLM-5.4.");
            StreamedTextMemory.Admission warm = GlmLoopHostPlanner.Memory(loaded.FoldedBytes)
                .Assess(budget, limits, _engine.HostMemoryProbe, cancel, cached: true);
            warm.RequireFit();
            GlmLoopHostPlanner.Context.CheckPrompt(request, loaded.Tokenizer, loaded.Template);
            slot.ResidencyPlan = warm.Plan;
            return;
        }
        StreamedTextMemory.Admission admission = GlmLoopHostPlanner.Memory().Assess(budget, limits, _engine.HostMemoryProbe, cancel, cached: false);
        using MemoryReservation claim = admission.Acquire(_engine.HostMemoryProbe, cancel);
        using VerifiedTextCheckpoint release = GlmLoopHostPlanner.RequireRelease(checkpoint.Root, cancel);

        // Leave the old model in place on a failed preflight, bad header or tokenizer error.
        cancel.ThrowIfCancellationRequested();
        (ILlmTokenizer tokenizer, IChatTemplate template) = GlmLoopTextModel.ReadPromptAssets(checkpoint.Root, release.Template);
        GlmLoopHostPlanner.Context.CheckPrompt(request, tokenizer, template);
        cancel.ThrowIfCancellationRequested();
        IBackend backend = CreateBackendFor("cpu");
        GlmLoopTextModel? model = null;
        try
        {
            model = GlmLoopTextModel.Load(backend, checkpoint.Root, GlmLoopHostPlanner.CacheRows, tokenizer, template, cancel,
                () => new GlmLoopCheckpoint(release.TakeWeights()));
            cancel.ThrowIfCancellationRequested();
            UnloadSlot(slot, reclaim: true);
            DisposeSlotBackends(slot);
        }
        catch
        {
            model?.Dispose();
            backend.Dispose();
            throw;
        }
        slot.HostReference = model;
        BindHostReference(slot, path, backend, [], admission.Plan);
        Logs.Info($"[TextService] GLM-5.4 text loaded on CPU. {admission.Plan.Reason}");
    }

    /// <summary>GLM reads mapped experts through the shared feed-forward path. Disable its optional
    /// read-ahead on this request only, preserving the rest of the active profile.</summary>
    internal static IDisposable? GlmLoopPrefetchScope(MemoryPolicy? limits) => limits?.Prefetch == "off"
        ? (KnobProfileScope.Current ?? KnobProfile.Create("GLM-5.4")).With(EngineKnobs.MoeExpertPrefetchThreads, 0).Push()
        : null;

    internal static void RequireGlmLoopRequest(TextRequest request)
    {
        RequireNoVideo(request);
        if (request.Tools is { Count: > 0 } || request.Messages.Any(static message =>
            message.Images is { Count: > 0 } || message.Role == TextRole.Tool || message.ToolCalls is { Count: > 0 }))
            throw new NotSupportedException("GLM-5.4 accepts text only. Images and tool calls are unsupported.");
    }
}

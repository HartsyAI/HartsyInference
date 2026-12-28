using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    private void LoadGlmLoop(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path, TextRequest request)
    {
        RequireGlmLoopRequest(request);
        if (ResolveShardDevices(deviceKey).Length >= 2 || _engine.Placement.TensorParallelDegree > 1)
            throw new NotSupportedException("The GLM-5.4 CPU reference does not support split placement.");
        long? budget = _engine.Options.Glm54StreamingBudgetBytes;
        if (budget > 0 && KeepsLoadedModel(slot, path, hfDirectory: true)) return;
        ResidencyPlan plan = GlmLoopHostPlanner.Plan(budget, HostMemoryInfo.LoadRoomBytes());
        GlmLoopHostPlanner.RequireRelease(checkpoint.Root);

        // Leave the old model in place on a failed preflight, bad header or tokenizer error.
        IBackend backend = CreateBackendFor("cpu");
        GlmLoopTextModel? model = null;
        try
        {
            model = GlmLoopTextModel.Load(backend, checkpoint.Root, GlmLoopHostPlanner.CacheRows);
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
        BindHostReference(slot, path, backend, [], plan);
        Logs.Info($"[TextService] GLM-5.4 text loaded on CPU. {plan.Reason}");
    }

    internal static void RequireGlmLoopRequest(TextRequest request)
    {
        RequireNoVideo(request);
        if (request.Tools is { Count: > 0 } || request.Messages.Any(static message =>
            message.Images is { Count: > 0 } || message.Role == TextRole.Tool || message.ToolCalls is { Count: > 0 }))
            throw new NotSupportedException("GLM-5.4 accepts text only. Images and tool calls are unsupported.");
    }
}

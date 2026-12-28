using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    internal static (ILlmTokenizer Tokenizer, IChatTemplate Template) LingPromptAssets(string directory, string template) =>
        HfChatAssets.Load(directory, [156892, 156895], "<|startoftext|>", "<|role_end|>", hfWhitespace: true, template);

    private void LoadLing33Flash(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path,
        MemoryPolicy limits, TextRequest request, CancellationToken cancel)
    {
        if (ResolveShardDevices(deviceKey).Length >= 2 || _engine.Placement.TensorParallelDegree > 1)
            throw new NotSupportedException("The Ling-3.3-flash host reference does not support split placement.");
        long budget = Ling33FlashHostPlanner.RequireBudget(_engine.Options.Ling33FlashStreamingBudgetBytes);
        bool cached = KeepsLoadedModel(slot, path, hfDirectory: true);
        StreamedTextMemory.Admission admission = Ling33FlashHostPlanner.Memory.Assess(budget, limits, _engine.HostMemoryProbe, cancel, cached);
        if (cached)
        {
            if (slot.HostReference is not Ling33FlashTextModel)
                throw new NotSupportedException("The model type at this path changed. Unload it before loading Ling-3.3-flash.");
            slot.ResidencyPlan = admission.RequireFit();
            Ling33FlashHostPlanner.Context.CheckPrompt(request, slot.HostReference.Tokenizer, slot.HostReference.Template);
            return;
        }
        using MemoryReservation claim = admission.Acquire(_engine.HostMemoryProbe, cancel);
        using VerifiedTextCheckpoint release = Ling33FlashHostPlanner.RequireRelease(checkpoint.Root, cancel);

        // A missing shard, a malformed header or a broken tokenizer must not eject the currently loaded model.
        cancel.ThrowIfCancellationRequested();
        using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(checkpoint.ConfigPath));
        (ILlmTokenizer tokenizer, IChatTemplate template) = LingPromptAssets(checkpoint.Root, release.Template);
        Ling33FlashHostPlanner.Context.CheckPrompt(request, tokenizer, template);
        cancel.ThrowIfCancellationRequested();
        IBackend backend = CreateBackendFor("cpu");
        HfQuantCheckpoint? source = null;
        Ling33FlashTextModel? model = null;
        try
        {
            source = HfQuantCheckpoint.FromShards(release.TakeWeights());
            model = new Ling33FlashTextModel(backend, source, config.RootElement, tokenizer, template, Ling33FlashHostPlanner.ContextTokens);
            source = null; // The model owns the mapping.
            cancel.ThrowIfCancellationRequested();
            UnloadSlot(slot, reclaim: true);
            DisposeSlotBackends(slot);
        }
        catch
        {
            model?.Dispose();
            source?.Dispose();
            backend.Dispose();
            throw;
        }
        slot.HostReference = model;
        BindHostReference(slot, path, backend, [], admission.Plan);
        Logs.Info("[TextService] Ling-3.3-flash is running on the CPU. Decoder layers are streamed again at every token.");
    }
}

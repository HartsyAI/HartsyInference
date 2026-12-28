using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    private void LoadLing33Flash(TextDeviceSlot slot, string deviceKey, HfCheckpointInfo checkpoint, string path)
    {
        if (ResolveShardDevices(deviceKey).Length >= 2 || _engine.Placement.TensorParallelDegree > 1)
            throw new NotSupportedException("The Ling-3.3-flash host reference does not support split placement.");
        long? budget = _engine.Options.Ling33FlashStreamingBudgetBytes;
        if (budget > 0 && KeepsLoadedModel(slot, path, hfDirectory: true)) return;
        ResidencyPlan plan = Ling33FlashHostPlanner.Plan(budget, HostMemoryInfo.LoadRoomBytes());
        Ling33FlashHostPlanner.RequireRelease(checkpoint.Root);

        // A missing shard, a malformed header or a broken tokenizer must not eject the currently loaded model.
        using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(checkpoint.ConfigPath));
        (ILlmTokenizer tokenizer, IChatTemplate template) = HfChatAssets.Load(checkpoint.Root, [156892, 156895],
            "<|startoftext|>", "<|role_end|>", hfWhitespace: true);
        IBackend backend = CreateBackendFor("cpu");
        HfQuantCheckpoint? source = null;
        Ling33FlashTextModel? model = null;
        try
        {
            source = HfQuantCheckpoint.Open(checkpoint.Root);
            model = new Ling33FlashTextModel(backend, source, config.RootElement, tokenizer, template, Ling33FlashHostPlanner.ContextTokens);
            source = null; // The model owns the mapping.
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
        BindHostReference(slot, path, backend, [], plan);
        Logs.Info("[TextService] Ling-3.3-flash is running on the CPU. Decoder layers are streamed again at every token.");
    }
}

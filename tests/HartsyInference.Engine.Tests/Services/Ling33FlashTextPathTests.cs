using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Tests.Services;

public sealed class Ling33FlashTextPathTests
{
    [Fact]
    public void StreamingRequiresBothPhysicalRoomAndAnOperatorBudget()
    {
        const long room = 16L << 30, small = 1L << 30;
        Assert.Throws<HartsyInferenceException>(() => Ling33FlashHostPlanner.Plan(small, room));
        Assert.Throws<HartsyInferenceException>(() => Ling33FlashHostPlanner.Plan(room, small));
        Assert.Throws<HartsyInferenceException>(() => Ling33FlashHostPlanner.Plan(room, null));
        Assert.Equal(MemoryFitVerdict.Streamed, Ling33FlashHostPlanner.Plan(room, room).Verdict);
    }

    [Theory]
    [InlineData(null, "disabled")]
    [InlineData(1L, "memory")]
    public async Task RefusedLoadLeavesTheExistingSlotIntact(long? budget, string reason)
    {
        DirectoryInfo root = Directory.CreateTempSubdirectory();
        string config = Path.Combine(root.FullName, "config.json");
        string index = Path.Combine(root.FullName, "model.safetensors.index.json");
        try
        {
            File.WriteAllText(config, """{"model_type":"bailing_moe_v3_vl"}""");
            File.WriteAllText(index, "{}");
            using InferenceEngine engine = new("cpu", new EngineOptions { Ling33FlashStreamingBudgetBytes = budget });
            TextDeviceSlot slot = ((TextService)engine.Text).EnsureSlot("cpu");
            CpuBackend previous = new();
            slot.Backend = previous;
            slot.LoadedPath = "previous";
            ModelSpec model = new() { Requested = root.FullName, Modality = Modality.Text, LocalPath = root.FullName };
            TextRequest request = new()
            {
                Messages = [new TextMessage { Role = TextRole.User, Content = "Hello" }],
                Device = "cpu", MaxTokens = 1, Temperature = 0,
            };
            HartsyInferenceException ex = await Assert.ThrowsAsync<HartsyInferenceException>(() => engine.Text.GenerateAsync(model, request));
            Assert.Contains(reason, ex.Message, StringComparison.OrdinalIgnoreCase);
            Assert.Same(previous, slot.Backend);
            Assert.Equal("previous", slot.LoadedPath);
            Assert.Throws<HartsyInferenceException>(() => Ling33FlashHostPlanner.RequireRelease(root.FullName));
        }
        finally
        {
            File.Delete(config);
            File.Delete(index);
            root.Delete();
        }
    }
}

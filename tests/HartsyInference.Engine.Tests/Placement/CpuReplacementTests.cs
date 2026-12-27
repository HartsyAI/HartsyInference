using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Tests.Placement;

public sealed class CpuReplacementTests
{
    [Theory]
    [InlineData(".gguf")]
    [InlineData(".bin")]
    public async Task ModelSwitchUsesConditionalCreditOnlyUntilThePreviousLoadIsReleased(string extension)
    {
        using IDisposable knobs = KnobProfile.Create("cpu-switch").With(EngineKnobs.ContinuousBatching, false)
            .With(EngineKnobs.AllowDownloads, false).Push();
        using Fixture first = new(false, false, extension);
        using Fixture second = new(true, true);
        using InferenceEngine engine = new("cpu");
        TextRequest work = new()
        {
            Messages = [], RawTokenIds = [1], ForcedTokenIds = [2], MaxTokens = 1,
            Memory = new MemoryPolicy { Retention = "keep", RamReserve = "0", RamLimit = "32MiB" },
        };
        ModelSpec Spec(string path) => new() { Requested = path, LocalPath = path, Modality = Modality.Text };
        await engine.Text.GenerateAsync(Spec(first.Path), work);
        TextDeviceSlot slot = ((TextService)engine.Text).SlotFor("cpu")!;
        Tensor original = slot.Model!.Transformer.EmbeddingTable!;
        Read(original);
        ModelSpec target = Spec(second.Path);
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(target, new(1, 1) { Text = work });
        Assert.True(preview.Placement!.ReplaceableHostBytes >= original.ElementCount * sizeof(float));
        Assert.Equal(0, preview.Placement.ReplaceableDeviceBytes);
        TextRequest capped = work with { Memory = work.Memory! with { RamLimit = "1" } };
        MemoryFit blocked = await engine.MemoryEstimation.AssessAsync(target, new(1, 1) { Text = capped });
        Assert.Equal(MemoryFitVerdict.Infeasible, blocked.Verdict);
        await Assert.ThrowsAsync<HartsyInference.Core.Exceptions.HartsyInferenceException>(() =>
            engine.Text.GenerateAsync(target, capped));
        Assert.Equal(first.Path, slot.LoadedPath);
        Read(original);
        await engine.Text.GenerateAsync(target, work);
        Assert.Throws<ObjectDisposedException>(() => Read(original));
        LoadedModelPlacement loaded = Assert.Single(engine.Text.LoadedPlacements);
        Assert.Equal(second.Path, loaded.ModelPath);
        Assert.Equal(0, loaded.Placement.ReplaceableHostBytes);
        Assert.Equal(preview.Placement.HostRequiredBytes, loaded.Placement.HostRequiredBytes);
        Assert.True(engine.Text.Unload());
        Assert.Empty(engine.Text.LoadedPlacements);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void OnlyCreditedOwnersAreExplicitlyReleased(bool separateHead, bool allFloat)
    {
        using Fixture fixture = new(separateHead, allFloat);
        TextDeviceSlot slot = fixture.Slot;
        GgufLanguageModel model = slot.Model!;
        Tensor table = model.Transformer.EmbeddingTable!;
        Tensor[] weights = [.. model.Transformer.EnumerateWeights()];
        const long fusion = (32 + 16 + 16 + 2 * 64) * 32 * sizeof(float);
        const long originals = fusion + (32 + 64 + 257) * 32 * sizeof(float);
        long expected = allFloat ? fusion : fusion + originals;
        Assert.Equal(expected + (separateHead && !allFloat ? table.ElementCount * sizeof(float) : 0),
            slot.PlannedPlacement!.CpuTransformer!.Value.Execution);
        Assert.Equal(expected, TextService.ReplaceableCpuWeights(slot, "other.gguf"));
        Assert.Equal(0, TextService.ReplaceableCpuWeights(slot, fixture.Path));
        Assert.Equal(0, TextService.ReplaceableCpuWeights(slot, ""));

        // Nothing is released while the pipeline can still run. Final release must work even
        // though this test keeps strong references to the model, tokenizer and every weight.
        TextService.ReleaseCpuWeights(slot);
        Assert.Equal(expected, TextService.ReplaceableCpuWeights(slot, "other.gguf"));
        slot.Pipeline = null;
        TextService.ReleaseCpuWeights(slot);
        foreach (Tensor tensor in weights)
        {
            if (tensor.OwnsMemory) Assert.Throws<ObjectDisposedException>(() => Read(tensor));
            else Read(tensor);
        }
        if (separateHead) Read(table);
        else Assert.Throws<ObjectDisposedException>(() => Read(table));
        Assert.Equal(257, model.Config.VocabSize);
        Assert.NotEmpty(model.Tokenizer.EncodeOrdinary("hi"));
    }

    [Fact]
    public void RequiresExclusiveIdleCpuSlotWithSupportedLoad()
    {
        using Fixture fixture = new(separateHead: false, allFloat: false);
        TextDeviceSlot slot = fixture.Slot;
        long Credit() => TextService.ReplaceableCpuWeights(slot, "other.gguf");
        Assert.True(Credit() > 0);
        slot.Lock.Release();
        Assert.Equal(0, Credit());
        slot.Lock.Wait();
        TextPlacement load = slot.PlannedPlacement!;
        slot.PlannedPlacement = load with { CpuTransformer = null };
        Assert.Equal(0, Credit());
        slot.PlannedPlacement = load;
        slot.ExtraStageBackends = [];
        Assert.Equal(0, Credit());
        slot.ExtraStageBackends = null;
        using PagedKvPool pool = new(1, 2, 8, 16, 1);
        slot.SchedulerPool = pool;
        Assert.Equal(0, Credit());
        slot.SchedulerPool = null;
        slot.EnterLease();
        try
        {
            Assert.Equal(0, Credit());
            TextGenerationPipeline pipeline = slot.Pipeline!;
            slot.Pipeline = null;
            TextService.ReleaseCpuWeights(slot);
            slot.Pipeline = pipeline;
        }
        finally
        {
            slot.ExitLease();
        }
        Assert.True(Credit() > 0);
    }

    private static float Read(Tensor tensor) => tensor.AsReadOnlySpan<float>()[0];

    /// <summary>One real CPU GGUF load, including tokenizer, optional output and both layer fusions.</summary>
    private sealed class Fixture : IDisposable
    {
        public string Path { get; }
        public TextDeviceSlot Slot { get; } = new();

        public Fixture(bool separateHead, bool allFloat, string extension = ".gguf")
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"hartsy-{Guid.NewGuid():N}{extension}");
            Slot.Lock.Wait();
            try
            {
                using (GgufWriter writer = new(Path))
                {
                    writer.SetMetadata("general.architecture", "llama");
                    writer.SetMetadata("llama.block_count", 1u);
                    writer.SetMetadata("llama.embedding_length", 32u);
                    writer.SetMetadata("llama.attention.head_count", 4u);
                    writer.SetMetadata("llama.attention.head_count_kv", 2u);
                    writer.SetMetadata("llama.feed_forward_length", 64u);
                    writer.SetMetadata("llama.vocab_size", 257u);
                    string[] tokens = new string[257];
                    for (int i = 0; i < 256; i++) tokens[i] = ByteLevelCodec.EncodeBytes([(byte)i]);
                    tokens[256] = "hi";
                    writer.SetMetadata("tokenizer.ggml.model", "gpt2");
                    writer.SetMetadata("tokenizer.ggml.tokens", tokens);
                    writer.SetMetadata("tokenizer.ggml.merges", new[] { "h i" });
                    void Add(string key, DType type, params long[] shape)
                    {
                        TensorShape dims = new(shape);
                        DType stored = allFloat ? DType.F32 : type;
                        writer.AddTensor(key, dims, stored, () => new Tensor(dims, stored));
                    }
                    Add("token_embd.weight", DType.Q8_0, 257, 32);
                    if (separateHead) Add("output.weight", DType.F16, 257, 32);
                    Add("output_norm.weight", DType.F32, 32);
                    Add("blk.0.attn_norm.weight", DType.F32, 32);
                    Add("blk.0.ffn_norm.weight", DType.F32, 32);
                    Add("blk.0.attn_q.weight", DType.Q8_0, 32, 32);
                    Add("blk.0.attn_k.weight", DType.F16, 16, 32);
                    Add("blk.0.attn_v.weight", DType.BF16, 16, 32);
                    Add("blk.0.attn_output.weight", DType.Q8_0, 32, 32);
                    Add("blk.0.ffn_gate.weight", DType.Q8_0, 64, 32);
                    Add("blk.0.ffn_up.weight", DType.F16, 64, 32);
                    Add("blk.0.ffn_down.weight", DType.Q8_0, 32, 64);
                    writer.Flush();
                }
                using GgufLoader probe = new();
                probe.Load(Path);
                Slot.PlannedPlacement = new TextPlacement(TextPlacementMode.Cpu, true, ["cpu"], 0, 0, 0, "")
                {
                    CpuTransformer = CpuTransformerProfile.Read(probe),
                };
                Slot.Backend = new CpuBackend();
                Slot.Model = GgufLanguageModel.Load(Path, dequantizeToF32: true);
                Slot.Pipeline = new TextGenerationPipeline(Slot.Model.Transformer, Slot.Model.Tokenizer, Slot.Backend, Slot.Model.Template);
                Slot.LoadedPath = Path;
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            if (Slot.Model is { } model)
            {
                Slot.Pipeline = null;
                TextService.ReleaseCpuWeights(Slot);
                if (!model.Config.TieWordEmbeddings) model.Transformer.EmbeddingTable?.Dispose();
                model.Dispose();
            }
            Slot.Backend?.Dispose();
            Slot.Lock.Dispose();
            File.Delete(Path);
        }
    }
}

using System.Collections.Concurrent;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The qwen4exp (Qwen4-35B-A3B) GGUF on the Text path: the layer split the engine plans from the header and each device's budget, the refusals
/// by name, the PLE width in the memory estimate, and a chat reply through <see cref="TextService"/> on the CPU.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class Qwen4TextPathTests : IDisposable
{
    private const long Gib = 1L << 30;
    private const long Mib = 1L << 20;

    /// <summary>Vocabulary of the test GGUF. The chat encoder's control tokens sit at 248,044 to 248,069, so the table must reach past them; the real
    /// checkpoint has 248,320 entries.</summary>
    private const int Vocab = 248_070;

    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-qwen4-text-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true);
    }

    [Fact]
    public void Split_TwoDevices_TilesTheLayersInPipelineOrderByBudget()
    {
        long[] perLayer = [.. Enumerable.Repeat(300 * Mib, 40)];

        IReadOnlyList<LlmStagePlan> plan = TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [24 * Gib, 12 * Gib], perLayer, headBytes: Gib);

        Assert.Equal(2, plan.Count);
        Assert.Equal("cuda:0", plan[0].Device);
        Assert.Equal("cuda:1", plan[1].Device);
        Assert.Equal(0, plan[0].StartLayer);
        Assert.Equal(plan[0].EndLayer, plan[1].StartLayer);
        Assert.Equal(40, plan[1].EndLayer);
        Assert.True(plan[0].EndLayer - plan[0].StartLayer > plan[1].EndLayer - plan[1].StartLayer, "the bigger budget takes more layers");
    }

    [Fact]
    public void Split_AStageThatDoesNotFitItsBudget_IsRefusedNamingTheStageAndLmHead()
    {
        // 40 layers of 300 MB split evenly: 6000 MB each, and the last stage also holds the 1 GB lm_head, so cuda:1 needs 7024 MB against 6 GB.
        long[] perLayer = [.. Enumerable.Repeat(300 * Mib, 40)];

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [6 * Gib, 6 * Gib], perLayer, headBytes: Gib));

        Assert.Contains("cuda:1", ex.Message);
        Assert.Contains("and lm_head", ex.Message);
    }

    [Fact]
    public void Split_ADeviceThatReportsNoFreeMemory_IsRefused()
    {
        long[] perLayer = [.. Enumerable.Repeat(300 * Mib, 40)];

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() =>
            TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [24 * Gib, 0], perLayer, headBytes: Gib));

        Assert.Contains("no memory budget on cuda:1", ex.Message);
    }

    [Fact]
    public void Split_TheLastStageBudgetIsChargedForLmHead_BeforeLayersAreDivided()
    {
        // 20 GiB and 4 GiB with 20000 MB of layers and a 1 GiB head: the whole model fits only because the last stage's
        // layer share is computed after lm_head comes out of its 4 GiB. A split that ignored the head would refuse it.
        long[] perLayer = [.. Enumerable.Repeat(500 * Mib, 40)];

        IReadOnlyList<LlmStagePlan> plan = TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [20 * Gib, 4 * Gib], perLayer, headBytes: Gib);

        Assert.Equal(2, plan.Count);
        Assert.Equal(0, plan[0].StartLayer);
        Assert.Equal(40, plan[1].EndLayer);
        long lastNeed = Gib;
        for (int l = plan[1].StartLayer; l < plan[1].EndLayer; l++) lastNeed += perLayer[l];
        Assert.True(lastNeed <= 4 * Gib, $"last stage needs {lastNeed >> 20} MB against its 4 GiB budget");
    }

    [Fact]
    public void Split_UnevenLayers_AFeasibleBoundaryIsNotRefusedForAProunderOne()
    {
        // Layers of 279/21/80 MiB on budgets of 300/110 MiB with a 10 MiB head: boundary 1 (279 MiB) sits closer to the
        // proportional target but strands the 21 MiB layer on the small card (101 MiB of layers + head > 110 MiB budget).
        // Boundary 2 fits — the search must take it.
        IReadOnlyList<LlmStagePlan> plan = TextService.PlanQwen4Split(["cuda:0", "cuda:1"], [300 * Mib, 110 * Mib],
            [279 * Mib, 21 * Mib, 80 * Mib], headBytes: 10 * Mib);

        Assert.Equal(2, plan.Count);
        Assert.Equal(0, plan[0].StartLayer);
        Assert.Equal(2, plan[0].EndLayer);
        Assert.Equal(2, plan[1].StartLayer);
        Assert.Equal(3, plan[1].EndLayer);
    }

    [Fact]
    public void ExpertOffload_OnlyTheStageWhoseExpertsExceedItsRoom_IsFlagged_WithThatRoomAsBudget()
    {
        // Two stages of two layers: 100 MiB dense and 500 MiB of experts per layer, 1 GiB lm_head on the last stage.
        // cuda:0's 2 GiB leaves 1848 MiB after its dense share — the 1000 MiB of experts fit, no offload. cuda:1's 2 GiB
        // leaves 824 MiB after lm_head and its dense share — the experts do not, so it offloads with that room as budget.
        LlmStagePlan[] plan = [new("cuda:0", 0, 2), new("cuda:1", 2, 4)];
        long[] dense = [.. Enumerable.Repeat(100 * Mib, 4)];
        long[] expert = [.. Enumerable.Repeat(500 * Mib, 4)];

        (bool[] offloaded, long[] budgets) = TextService.PlanQwen4ExpertOffload(plan, [2 * Gib, 2 * Gib], dense, expert, Gib);

        Assert.Equal([false, true], offloaded);
        Assert.Equal(0, budgets[0]);
        Assert.Equal(Gib - 200 * Mib, budgets[1]);
    }

    [Fact]
    public void ExpertOffload_NoStageOffloads_WhenEveryExpertFitsItsRoom()
    {
        LlmStagePlan[] plan = [new("cuda:0", 0, 2), new("cuda:1", 2, 4)];
        long[] dense = [.. Enumerable.Repeat(100 * Mib, 4)];
        long[] expert = [.. Enumerable.Repeat(100 * Mib, 4)];

        (bool[] offloaded, long[] budgets) = TextService.PlanQwen4ExpertOffload(plan, [Gib, 2 * Gib], dense, expert, Gib);

        Assert.Equal([false, false], offloaded);
        Assert.Equal([0L, 0L], budgets);
    }

    [Fact]
    public void ExpertOffload_AStageWithNoRoomLeft_OffloadsWithAZeroBudget()
    {
        // cuda:1's dense share plus lm_head exceeds its budget (room < 0): it still offloads — the clamp keeps the
        // budget at zero and the loader's host-only floor applies — rather than crashing the arithmetic.
        LlmStagePlan[] plan = [new("cuda:0", 0, 2), new("cuda:1", 2, 4)];
        long[] dense = [.. Enumerable.Repeat(100 * Mib, 4)];
        long[] expert = [.. Enumerable.Repeat(100 * Mib, 4)];

        (bool[] offloaded, long[] budgets) = TextService.PlanQwen4ExpertOffload(plan, [Gib, Gib], dense, expert, 2 * Gib);

        Assert.Equal([false, true], offloaded);
        Assert.Equal(0, budgets[1]);
    }

    [Fact]
    public void Placement_SplitOffload_AllResident_WhenTheWeightsFit()
    {
        // 40 GB of weights on two 24 GB cards: every expert stays resident, so the plain split is the plan.
        TextPlacement placement = TextPlacementPlanner.Plan(Qwen4Demand(denseGb: 10, expertGb: 30),
            [new TextPlacementDevice("cuda:0", 24 * Gib), new TextPlacementDevice("cuda:1", 24 * Gib)], hostFreeBytes: 64 * Gib,
            TextPlacementMode.Auto);

        Assert.Equal(TextPlacementMode.Split, placement.Mode);
        Assert.True(placement.Feasible);
        Assert.DoesNotContain("offload", placement.Reason);
    }

    [Fact]
    public void Placement_SplitOffload_UnevenCards_CacheWhatFitsAndNameTheRest()
    {
        // 60 GB of weights (20 dense + 40 expert) on 24 + 12 GB cards: the dense split leaves each card room for part of
        // the experts; the reason names every device's cache and the host share.
        TextPlacement placement = TextPlacementPlanner.Plan(Qwen4Demand(denseGb: 20, expertGb: 40),
            [new TextPlacementDevice("cuda:0", 24 * Gib), new TextPlacementDevice("cuda:1", 12 * Gib)], hostFreeBytes: 64 * Gib,
            TextPlacementMode.Auto);

        Assert.Equal(TextPlacementMode.Split, placement.Mode);
        Assert.True(placement.Feasible, placement.Reason);
        Assert.Contains("expert offload", placement.Reason);
        Assert.Contains("cuda:0", placement.Reason);
        Assert.Contains("cuda:1", placement.Reason);
        Assert.Contains("host", placement.Reason);
    }

    [Fact]
    public void Placement_SplitOffload_HostRamShort_StillPlans_AndSaysItStreams()
    {
        // The experts past every cache exceed free RAM: the plan does not refuse — the memory map streams them from storage.
        TextPlacement placement = TextPlacementPlanner.Plan(Qwen4Demand(denseGb: 20, expertGb: 40),
            [new TextPlacementDevice("cuda:0", 24 * Gib), new TextPlacementDevice("cuda:1", 12 * Gib)], hostFreeBytes: 1 * Gib,
            TextPlacementMode.Auto);

        Assert.Equal(TextPlacementMode.Split, placement.Mode);
        Assert.True(placement.Feasible, placement.Reason);
        Assert.Contains("streamed from storage", placement.Reason);
    }

    [Fact]
    public void Placement_SplitOffload_BelowTheCacheFloor_IsRefusedByName()
    {
        // Two cards whose dense split leaves under 512 MiB of expert cache between them: the offload would route
        // nearly every expert to the CPU, so the plan refuses by name.
        TextPlacement placement = TextPlacementPlanner.Plan(Qwen4Demand(denseGb: 26.5, expertGb: 40),
            [new TextPlacementDevice("cuda:0", 15 * Gib), new TextPlacementDevice("cuda:1", 15 * Gib)], hostFreeBytes: 64 * Gib,
            TextPlacementMode.Split);

        Assert.False(placement.Feasible);
        Assert.Contains("expert cache", placement.Reason);
    }

    [Fact]
    public void DemandReader_Qwen4_KeepsStateOnTheHost_AndOffersSplitOffload()
    {
        // The qwen4exp header keys: hyper_connection.count marks the gated residual, whose width the prefill charge must see.
        long? Qwen4Keys(string key) => key switch
        {
            "block_count" => 4,
            "embedding_length" => 256,
            "attention.head_count" => 8,
            "attention.head_count_kv" => 2,
            "attention.key_length" => 32,
            "attention.value_length" => 32,
            "feed_forward_length" => 0,
            "expert_count" => 8,
            "expert_used_count" => 2,
            "expert_feed_forward_length" => 64,
            "expert_shared_feed_forward_length" => 32,
            "hyper_connection.count" => 4,
            _ => null,
        };
        TextTensorInfo expert = new("blk.0.ffn_gate_exps.weight", DType.Q4_K, 8 * 64 * 256);
        TextTensorInfo dense = new("blk.0.attn_q.weight", DType.F32, 256 * 256);

        TextPlacementDemand demand = TextPlacementDemandReader.FromHeader([expert, dense], Qwen4Keys,
            contextTokens: 1024, includeRedundantSplits: false, kvF16: false);

        Assert.True(demand.SplitExpertOffload);
        Assert.Equal(0, demand.KvBytesPerToken);
        Assert.True(demand.PrefillBytesPerToken > 0);
    }

    /// <summary>A qwen4exp-shaped demand: dense and routed-expert bytes, a layer count, and the split-offload capability the reader sets.</summary>
    private static TextPlacementDemand Qwen4Demand(double denseGb = 20, double expertGb = 40) => new(
        (long)(denseGb * Gib), (long)(expertGb * Gib), LayerCount: 40, KvBytesPerToken: 0, ContextTokens: 1024, PrefillBytesPerToken: 1 << 16)
    {
        SplitExpertOffload = true,
    };

    [Fact]
    public void MemoryEstimate_PrefillScalesWithThePleTableWidthTimesTheHeads()
    {
        // ngram_size 3 and 8 heads per ngram give 16 heads, so one row of table width costs 16 total PLE columns per layer, held
        // three times over during prefill, at 4 bytes each.
        const long layers = 4;
        long Prefill(long width) => TextPlacementDemandReader.FromHeader(
            [new TextTensorInfo("per_layer_token_embd.weight", DType.F32, width * 1000, Width: width)], PleKeys, contextTokens: 64,
            includeRedundantSplits: false, kvF16: false).PrefillBytesPerToken;

        Assert.Equal(3 * layers * 128 * 16 * 4, Prefill(256) - Prefill(128));
    }

    [Fact]
    public void HostRam_PerLayerTableStaysPacked_AndEveryShardCounts()
    {
        // The 35B's PLE table is 128 x 160M quantized: counted as F32 it would be ~82 GB, the refusal seen on the 3060 box.
        GgufTensorDescriptor embedding = Descriptor("token_embd.weight", DType.Q8_0, 2048, 248_320);
        GgufTensorDescriptor ple = Descriptor("per_layer_token_embd.weight", DType.Q8_0, 128, 160_003_584);
        GgufTensorDescriptor shardTwo = Descriptor("blk.0.ffn_down_exps.weight", DType.Q8_0, 2048, 4096);

        double required = TextService.Qwen4HostRamBytes([embedding, ple, shardTwo], out double packed, out double expanded);

        Assert.Equal(Tensor.ComputeByteSize(embedding.Shape, embedding.DType) + Tensor.ComputeByteSize(ple.Shape, ple.DType)
            + Tensor.ComputeByteSize(shardTwo.Shape, shardTwo.DType), (long)packed);
        Assert.Equal(2048L * 248_320 * 4, (long)expanded);
        Assert.True(required > packed, "the headroom multiplier applies to the packed size");
        Assert.True(required < 2 * packed + expanded, "the PLE table is not counted as F32");
    }

    private static GgufTensorDescriptor Descriptor(string name, DType dtype, long rows, long cols) => new()
    {
        Name = name, DType = dtype, Shape = new TensorShape(rows, cols), GgufTypeId = 0, RelativeOffset = 0,
    };

    /// <summary>Reads the header keys the demand reader asks for, without the qwen4exp prefix (the reader strips it).</summary>
    private static long? PleKeys(string key) => key switch
    {
        "block_count" => 4,
        "embedding_length" => 64,
        "attention.head_count" => 4,
        "attention.head_count_kv" => 2,
        "attention.key_length" => 16,
        "attention.value_length" => 16,
        "feed_forward_length" => 32,
        "ple.ngram_size" => 3,
        "ple.heads_per_ngram" => 8,
        _ => null,
    };

    [Qwen4TinyFact]
    public async Task ChatReply_RunsThroughTextServiceOnTheCpu()
    {
        string path = WriteTokenizedTiny();
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "hi" }],
            Device = "cpu",
            Temperature = 0,
            MaxTokens = 2,
        };

        TextResult result = await engine.Text.GenerateAsync(spec, request);

        Assert.True(result.PromptTokens > 0, "the chat template produced no prompt tokens");
        Assert.True(result.CompletionTokens >= 1, "the trunk produced no reply token");
        Assert.True(result.PrefillMilliseconds > 0, "the SSM route reported no prefill time, so the CLI and the API cannot report a speed");
    }

    /// <summary>Without its mmproj sidecar the model has no tower, so an image is refused by name rather than dropped.</summary>
    [Qwen4TinyFact]
    public async Task ImageInput_WithoutASidecar_IsRefusedByName()
    {
        string path = WriteTokenizedTiny(withMrope: true);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };

        Exception ex = await Assert.ThrowsAnyAsync<Exception>(() => engine.Text.GenerateAsync(spec, ImageRequest("cpu")));

        Assert.False(TextService.InputCapabilities(path).Images);
        Assert.Contains("needs its Qwen3-VL mmproj sidecar", ex.Message);
    }

    /// <summary>The tiny trunk with a synthetic Qwen3-VL mmproj beside it: the sidecar loads, the capability reports images, and an image
    /// request runs through the text service's Qwen4 image path on the CPU.</summary>
    [Qwen4TinyFact]
    public async Task ImageInput_WithItsSidecar_RunsThroughTextServiceOnTheCpu()
    {
        string path = WriteTokenizedTiny(withMrope: true);
        WriteTinyMmproj(Path.Combine(_root, "mmproj-tiny-qwen4exp-f32.gguf"), TinyHidden);
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
        ConcurrentQueue<string> log = new();
        Logs.SetLogger((_, message) => log.Enqueue(message));
        try
        {
            await engine.Text.GenerateAsync(spec, ImageRequest("cpu"));
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }

        // The random tiny trunk's reply ids may decode to no text, so the check is that the image went through the tower and the prefill:
        // an 8x8 picture resizes to the 256x256 lower bound, a merged 8x8 grid of 64 placeholders.
        Assert.True(TextService.InputCapabilities(path).Images);
        Assert.Contains(log, m => m.Contains("vision 'mmproj-tiny-qwen4exp-f32.gguf'", StringComparison.Ordinal));
        Assert.Contains(log, m => m.Contains("[Qwen4VlGenerator] image grid 8x8 (64 tokens)", StringComparison.Ordinal));
    }

    /// <summary>A second image is refused by name: the Qwen4 image path takes one per request.</summary>
    [Fact]
    public void VisionMessages_TwoImages_AreRefusedByName()
    {
        TextRequest request = ImageRequest("cpu") with
        {
            Messages = [.. ImageRequest("cpu").Messages, new TextMessage { Role = TextRole.User, Content = "and this?", Images = [BlankImage()] }],
        };

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => TextService.Qwen4VisionMessages(request));

        Assert.Contains("one image per request", ex.Message);
    }

    /// <summary>The image becomes block 0 ahead of its turn's text, and the system prompt leads the conversation.</summary>
    [Fact]
    public void VisionMessages_PutTheImageAheadOfItsText()
    {
        TextRequest request = ImageRequest("cpu") with { SystemPrompt = "be brief" };

        IReadOnlyList<LLM.ChatTemplates.ChatMessage> messages = TextService.Qwen4VisionMessages(request);

        Assert.Equal(["system", "user"], messages.Select(m => m.Role));
        Assert.Equal("be brief", messages[0].Content);
        LLM.ChatTemplates.ContentBlock[] blocks = [.. messages[1].Blocks!];
        Assert.Equal(new LLM.ChatTemplates.ImageBlock(0), blocks[0]);
        Assert.Equal(new LLM.ChatTemplates.TextBlock("what is this?"), blocks[1]);
    }

    private static TextRequest ImageRequest(string device) => new()
    {
        Messages = [new TextMessage { Role = TextRole.User, Content = "what is this?", Images = [BlankImage()] }],
        Device = device,
        Temperature = 0,
        MaxTokens = 2,
    };

    private static ImageData BlankImage()
    {
        byte[] rgb = new byte[8 * 8 * 3];
        for (int i = 0; i < rgb.Length; i++) rgb[i] = (byte)(i * 37);
        return new ImageData { Rgb = rgb, Width = 8, Height = 8 };
    }

    /// <summary>Runs only when the tiny qwen4exp fixture is in the repository; otherwise the test reports a skip with the reason.</summary>
    private sealed class Qwen4TinyFactAttribute : FactAttribute
    {
        public Qwen4TinyFactAttribute()
        {
            if (!File.Exists(TinyGgufPath()))
                Skip = "SKIPPED: tests/HartsyInference.LLM.Tests/Fixtures/Qwen4/tiny_gguf/tiny_qwen4exp_f32.gguf is not in the repository.";
        }
    }

    /// <summary>The tiny F32 qwen4exp GGUF the LLM tests use. It has no tokenizer, so the test writes a copy with one (<see cref="WriteTokenizedTiny"/>).</summary>
    private static string TinyGgufPath()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir is not null)
        {
            string candidate = Path.Combine(dir, "tests", "HartsyInference.LLM.Tests", "Fixtures", "Qwen4", "tiny_gguf", "tiny_qwen4exp_f32.gguf");
            if (File.Exists(candidate)) return candidate;
            dir = Path.GetDirectoryName(dir);
        }
        return Path.Combine(AppContext.BaseDirectory, "missing", "tiny_qwen4exp_f32.gguf");
    }

    /// <summary>Writes a copy of the tiny fixture with an embedded byte-level tokenizer: every byte is a token, "hi" merges, and the chat encoder's control ids
    /// are the real Qwen4 ones. The token embedding and lm_head are widened to <see cref="Vocab"/> rows with small deterministic values, so the chat
    /// template's ids index real rows. The reply is not checked for content, only that the path runs.</summary>
    /// <param name="withMrope">Adds <c>rope.dimension_sections</c> over the tiny trunk's two rotary pairs, which an image prompt needs.</param>
    private string WriteTokenizedTiny(bool withMrope = false)
    {
        Directory.CreateDirectory(_root);
        string path = Path.Combine(_root, "tiny_qwen4exp_tokenized_f32.gguf");
        // The raw loader, not GgufModelLoader: that one relabels every matrix's shape to [out, in], and writing the relabelled shape back would
        // break the file's own layout.
        using GgufLoader source = new();
        source.Load(TinyGgufPath());
        List<Tensor> widened = [];
        using (GgufWriter writer = new(path))
        {
            CopyMetadata(writer, source.Metadata);
            if (withMrope) writer.SetMetadata("qwen4exp.rope.dimension_sections", new[] { 1, 1, 0, 0 });
            writer.SetMetadata("tokenizer.ggml.model", "gpt2");
            writer.SetMetadata("tokenizer.ggml.tokens", Vocabulary());
            writer.SetMetadata("tokenizer.ggml.merges", new[] { "h i" });
            foreach (GgufTensorDescriptor desc in source.Descriptors.Values)
            {
                // Each tensor goes back in the header's own (ggml) order: GetTensor hands out row-major [out, in], which would swap the file's shape.
                if (desc.Name is "token_embd.weight" or "output.weight")
                {
                    Tensor wide = Widen(desc.Shape, Vocab);
                    widened.Add(wide);
                    writer.AddTensor(desc.Name, wide);
                }
                else
                {
                    writer.AddTensor(desc.Name, source.GetTensor(desc.Name).Reshape(Reversed(desc.Shape)));
                }
            }
            writer.Flush();
        }
        foreach (Tensor t in widened) t.Dispose();
        VerifyHeader(path, source);
        return path;
    }

    /// <summary>Reads the written header back and fails by tensor name when a shape or dtype differs from the source, except the two widened vocabulary tensors.</summary>
    private static void VerifyHeader(string written, GgufLoader source)
    {
        using GgufLoader check = new();
        check.Load(written);
        foreach (GgufTensorDescriptor want in source.Descriptors.Values)
        {
            GgufTensorDescriptor got = check.Descriptors[want.Name];
            bool widened = want.Name is "token_embd.weight" or "output.weight";
            if (got.DType != want.DType || (!widened && !got.Shape.Equals(want.Shape)))
                throw new InvalidOperationException($"Header round trip changed '{want.Name}': source {Dims(want.Shape)} {want.DType.Name}, written {Dims(got.Shape)} {got.DType.Name}.");
        }
    }

    private static string Dims(TensorShape shape) => string.Join("x", Enumerable.Range(0, shape.Rank).Select(i => shape[i]));

    /// <summary>The same dims in the opposite order: <see cref="GgufWriter"/> writes a tensor's shape reversed, so a header shape goes through this first.</summary>
    private static TensorShape Reversed(TensorShape shape) => new(Enumerable.Range(0, shape.Rank).Reverse().Select(i => shape[i]).ToArray());

    /// <summary>Copies the source's metadata as it is stored, so every value keeps its GGUF type. <see cref="GgufMetadata"/> keeps its values privately.</summary>
    private static void CopyMetadata(GgufWriter writer, GgufMetadata metadata)
    {
        System.Reflection.FieldInfo field = typeof(GgufMetadata).GetField("_values", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException("GgufMetadata no longer keeps its values in _values.");
        Dictionary<string, object> values = (Dictionary<string, object>)field.GetValue(metadata)!;
        foreach (KeyValuePair<string, object> kv in values) writer.SetMetadata(kv.Key, kv.Value);
    }

    /// <summary>The vocabulary: the 256 byte-level tokens, "hi" for the merge, the chat control tokens at their Qwen4 ids, and filler above them.</summary>
    private static string[] Vocabulary()
    {
        string[] tokens = new string[Vocab];
        for (int b = 0; b < 256; b++) tokens[b] = ByteLevelCodec.EncodeBytes([(byte)b]);
        tokens[256] = "hi";
        for (int i = 257; i < Vocab; i++) tokens[i] = $"<unused{i}>";
        foreach ((string token, int id) in Qwen4ChatEncoder.Specials) tokens[id] = token;
        tokens[248053] = "<|vision_start|>";
        tokens[248054] = "<|vision_end|>";
        tokens[248056] = "<|image_pad|>";
        return tokens;
    }

    /// <summary>The tiny trunk's hidden width, which the synthetic tower projects to.</summary>
    private const int TinyHidden = 64;

    /// <summary>Writes a one-block Qwen3-VL mmproj (<c>qwen3vl_merger</c>, hidden 32, patch 16, merge 2) projecting to <paramref name="projection"/>,
    /// with small deterministic weights. Shapes are the real mmproj's in row-major order (the writer reverses them into the ggml header).</summary>
    internal static void WriteTinyMmproj(string path, int projection)
    {
        const int H = 32, Inter = 64, Patch = 16, Merge = 2, Grid = 8;
        int mergeDim = H * Merge * Merge;
        Random rng = new(11);
        using GgufWriter writer = new(path);
        writer.SetMetadata("general.architecture", "clip");
        writer.SetMetadata("clip.projector_type", "qwen3vl_merger");
        writer.SetMetadata("clip.has_vision_encoder", true);
        writer.SetMetadata("clip.vision.embedding_length", (uint)H);
        writer.SetMetadata("clip.vision.block_count", 1u);
        writer.SetMetadata("clip.vision.attention.head_count", 2u);
        writer.SetMetadata("clip.vision.feed_forward_length", (uint)Inter);
        writer.SetMetadata("clip.vision.patch_size", (uint)Patch);
        writer.SetMetadata("clip.vision.image_size", (uint)(Grid * Patch));
        writer.SetMetadata("clip.vision.projection_dim", (uint)projection);
        writer.SetMetadata("clip.vision.spatial_merge_size", (uint)Merge);
        writer.SetMetadata("clip.vision.attention.layer_norm_epsilon", 1e-6f);
        writer.SetMetadata("clip.vision.image_mean", new[] { 0.5f, 0.5f, 0.5f });
        writer.SetMetadata("clip.vision.image_std", new[] { 0.5f, 0.5f, 0.5f });
        List<Tensor> owned = [];
        void Add(string name, float scale, float offset, params long[] dims)
        {
            Tensor t = new(new TensorShape(dims), DType.F32);
            Span<float> v = t.AsSpan<float>();
            for (int i = 0; i < v.Length; i++) v[i] = offset + (float)(rng.NextDouble() * 2 - 1) * scale;
            owned.Add(t);
            writer.AddTensor(name, t);
        }
        Add("v.patch_embd.weight", 0.05f, 0, H, 3, Patch, Patch);
        Add("v.patch_embd.weight.1", 0.05f, 0, H, 3, Patch, Patch);
        Add("v.patch_embd.bias", 0.05f, 0, H);
        Add("v.position_embd.weight", 0.05f, 0, Grid * Grid, H);
        Add("v.blk.0.ln1.weight", 0.05f, 1, H);
        Add("v.blk.0.ln1.bias", 0.05f, 0, H);
        Add("v.blk.0.attn_qkv.weight", 0.1f, 0, 3 * H, H);
        Add("v.blk.0.attn_qkv.bias", 0.05f, 0, 3 * H);
        Add("v.blk.0.attn_out.weight", 0.1f, 0, H, H);
        Add("v.blk.0.attn_out.bias", 0.05f, 0, H);
        Add("v.blk.0.ln2.weight", 0.05f, 1, H);
        Add("v.blk.0.ln2.bias", 0.05f, 0, H);
        Add("v.blk.0.ffn_up.weight", 0.1f, 0, Inter, H);
        Add("v.blk.0.ffn_up.bias", 0.05f, 0, Inter);
        Add("v.blk.0.ffn_down.weight", 0.1f, 0, H, Inter);
        Add("v.blk.0.ffn_down.bias", 0.05f, 0, H);
        Add("v.post_ln.weight", 0.05f, 1, H);
        Add("v.post_ln.bias", 0.05f, 0, H);
        Add("mm.0.weight", 0.05f, 0, mergeDim, mergeDim);
        Add("mm.0.bias", 0.05f, 0, mergeDim);
        Add("mm.2.weight", 0.05f, 0, projection, mergeDim);
        Add("mm.2.bias", 0.05f, 0, projection);
        writer.Flush();
        foreach (Tensor t in owned) t.Dispose();
    }

    /// <summary>A new F32 tensor of the header shape <paramref name="headerShape"/>, with its vocabulary dimension (the largest) set to <paramref name="vocab"/> rows and small values.</summary>
    private static Tensor Widen(TensorShape headerShape, long vocab)
    {
        long[] dims = [.. Enumerable.Range(0, headerShape.Rank).Select(i => headerShape[i])];
        dims[Array.IndexOf(dims, dims.Max())] = vocab;
        Tensor wide = new(Reversed(new TensorShape(dims)), DType.F32);
        Span<float> values = wide.AsSpan<float>();
        Random rng = new(7);
        for (int i = 0; i < values.Length; i++) values[i] = (float)(rng.NextDouble() * 0.04 - 0.02);
        return wide;
    }
}

using System.Runtime.CompilerServices;
using System.Text.Json.Nodes;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Kimi;
using HartsyInference.LLM.Kimi.Vision;
using HartsyInference.LLM.Tests.Kimi.Vision;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>What a host can learn about a local text model's inputs from its path alone, and how a MOSS-VL slot is reported as loaded.
/// No weights are read.</summary>
public sealed class TextInputCapabilitiesTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-caps-" + Guid.NewGuid().ToString("N"));

    public TextInputCapabilitiesTests() => Directory.CreateDirectory(_root);

    public void Dispose() => Directory.Delete(_root, recursive: true);

    private string WriteGguf(string name, string architecture)
    {
        string path = Path.Combine(_root, name);
        using GgufWriter writer = new(path);
        writer.SetMetadata("general.architecture", architecture);
        if (architecture == "inkling2_loop") writer.SetMetadata("inkling2_loop.embedding_length", 16u);
        writer.AddTensor("t", new TensorShape(2, 2), DType.F32, () => new Tensor(new TensorShape(2, 2), DType.F32));
        writer.Flush();
        return path;
    }

    private string WriteFolder(string name, string modelType)
    {
        string dir = Path.Combine(_root, name);
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "config.json"), $$"""{"model_type":"{{modelType}}"}""");
        File.WriteAllBytes(Path.Combine(dir, "model-00001-of-00001.safetensors"), [0]);
        return dir;
    }

    [Fact]
    public void AMossVlGgufTakesImagesVideoAndLiveSessionsWithNoSidecar()
    {
        TextInputCapabilities caps = TextService.InputCapabilities(WriteGguf("moss.gguf", "moss_vl"));
        Assert.Equal(new TextInputCapabilities(Images: true, Video: true, RealtimeSession: true), caps);
    }

    [Fact]
    public void AMossVlCheckpointFolderTakesImagesVideoAndLiveSessions()
    {
        Assert.Equal(new TextInputCapabilities(true, true, true), TextService.InputCapabilities(WriteFolder("moss-nf4", "moss_vl")));
    }

    // A Kimi K3.1 folder: the decoder's config with the vision keys, the processor config, and the tower's tensors in its index. The index holds
    // indexLayers blocks and the config asks for configLayers, so the two differ when a tensor is missing. No decoder weights are written.
    private string WriteKimiFolder(string name, int indexLayers = 1, int configLayers = 1)
    {
        string dir = Path.Combine(_root, name);
        Directory.CreateDirectory(dir);
        KimiVisionConfig stored = KimiVisionSyntheticCheckpoint.Tiny(indexLayers) with { TextHidden = KimiSyntheticCheckpoint.Hidden };
        KimiVisionSyntheticCheckpoint.Write(dir, stored, KimiVisionSyntheticCheckpoint.Values(stored, seed: 5));
        KimiVisionConfig asked = KimiVisionSyntheticCheckpoint.Tiny(configLayers) with { TextHidden = KimiSyntheticCheckpoint.Hidden };
        JsonObject config = JsonNode.Parse(KimiSyntheticCheckpoint.ConfigJson())!.AsObject();
        config["media_placeholder_token_id"] = 267;
        config["vision_config"] = JsonNode.Parse(
            $"{{\"vt_hidden_size\": {asked.Hidden}, \"vt_num_attention_heads\": {asked.Heads}, \"qkv_hidden_size\": {asked.QkvHidden}, "
            + $"\"vt_intermediate_size\": {asked.MlpDim}, \"vt_num_hidden_layers\": {asked.Layers}, \"patch_size\": {asked.PatchSize}, "
            + $"\"merge_kernel_size\": [{asked.MergeSize}, {asked.MergeSize}], \"init_pos_emb_height\": {asked.InitPosGrid}, "
            + $"\"init_pos_emb_width\": {asked.InitPosGrid}, \"text_hidden_size\": {asked.TextHidden}, \"projector_ln_eps\": 1e-05}}");
        File.WriteAllText(Path.Combine(dir, "config.json"), config.ToJsonString());
        File.WriteAllText(Path.Combine(dir, KimiK31Tokenizer.TiktokenFile), "");
        File.WriteAllText(Path.Combine(dir, "preprocessor_config.json"),
            "{\"media_proc_cfg\": {\"in_patch_limit\": 65536, \"patch_size\": 2, \"image_mean\": [0.5, 0.5, 0.5], \"image_std\": [0.5, 0.5, 0.5], "
            + "\"merge_kernel_size\": 2, \"fixed_output_tokens\": null, \"patch_limit_on_one_side\": 512}}");
        return dir;
    }

    [Fact]
    public void AKimiFolderWhoseVisionTowerChecksOutFromItsFilesTakesImagesOnly()
    {
        Assert.Equal(new TextInputCapabilities(Images: true, Video: false, RealtimeSession: false),
            TextService.InputCapabilities(WriteKimiFolder("kimi-ok")));
    }

    [Fact]
    public void AKimiFolderWhoseIndexLacksAVisionTensorTakesNothing()
    {
        Assert.Equal(TextInputCapabilities.None, TextService.InputCapabilities(WriteKimiFolder("kimi-short", indexLayers: 1, configLayers: 2)));
    }

    [Fact]
    public void AKimiFolderWithAJinjaTemplateFileTakesNothing()
    {
        string dir = WriteKimiFolder("kimi-jinja");
        File.WriteAllText(Path.Combine(dir, "chat_template.jinja"), "{{ messages }}");
        Assert.Equal(TextInputCapabilities.None, TextService.InputCapabilities(dir));
    }

    [Fact]
    public void AKimiFolderWithNoTokenizerFileTakesNoImages()
    {
        string dir = WriteKimiFolder("kimi-no-tokenizer");
        File.Delete(Path.Combine(dir, KimiK31Tokenizer.TiktokenFile));
        Assert.False(TextService.InputCapabilities(dir).Images);
    }

    [Fact]
    public void AnotherFolderOrAPlainGgufTakesNothing()
    {
        Assert.Equal(TextInputCapabilities.None, TextService.InputCapabilities(WriteFolder("qwen", "qwen3")));
        Assert.Equal(TextInputCapabilities.None, TextService.InputCapabilities(WriteGguf("plain.gguf", "llama")));
    }

    [Fact]
    public void AGgufWithASidecarMmprojTakesImagesOnly()
    {
        string text = WriteGguf("vision.gguf", "qwen3vl");
        WriteGguf("vision-mmproj.gguf", "clip");
        Assert.Equal(new TextInputCapabilities(Images: true, Video: false, RealtimeSession: false), TextService.InputCapabilities(text));
    }

    [Fact]
    public void InklingRequiresItsOwnProjectorEvenInAMixedFolder()
    {
        string text = WriteGguf("inkling.gguf", "inkling2_loop");
        WriteGguf("other-mmproj.gguf", "clip");
        Inkling2VisionFixture.Write(Path.Combine(_root, "mmproj-wrong-width.gguf"), "F32", projection: 8);
        Assert.Equal(TextInputCapabilities.None, TextService.InputCapabilities(text));
        Inkling2VisionFixture.Write(Path.Combine(_root, "mmproj-Q8_0.gguf"), "Q8_0", projection: 16);
        Assert.Equal(new TextInputCapabilities(true, false, false), TextService.InputCapabilities(text));
    }

    [Fact]
    public void InklingFolderDetectsEmbeddedTowerFromTheHeader()
    {
        string folder = WriteFolder("inkling", "inkling2_loop");
        string shard = Path.Combine(folder, "model-00001-of-00001.safetensors");
        using Tensor weight = new(new TensorShape(4, 4), DType.BF16);
        SafeTensorsWriter.Save(shard, new Dictionary<string, Tensor> { ["model.llm.embed.weight"] = weight });
        Assert.Equal(TextInputCapabilities.None, TextService.InputCapabilities(folder));
        SafeTensorsWriter.Save(shard, new Dictionary<string, Tensor> { ["model.visual.proj_in.weight"] = weight });
        Assert.Equal(new TextInputCapabilities(true, false, false), TextService.InputCapabilities(folder));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    public void ABlankPathTakesNothing(string? path) => Assert.Equal(TextInputCapabilities.None, TextService.InputCapabilities(path));

    [Fact]
    public void AMissingOrUnreadablePathTakesNothingAndNeverThrows()
    {
        Assert.Equal(TextInputCapabilities.None, TextService.InputCapabilities(Path.Combine(_root, "absent.gguf")));
        string corrupt = Path.Combine(_root, "corrupt.gguf");
        File.WriteAllText(corrupt, "not a gguf file");
        Assert.Equal(TextInputCapabilities.None, TextService.InputCapabilities(corrupt));
    }

    [Fact]
    public void ALoadedMossVlSlotIsReportedWithASingleDevicePlacementAndOtherPlansAreKept()
    {
        TextDeviceSlot moss = new() { LoadedPath = "/models/moss", MossVl = (MossVlRuntime)RuntimeHelpers.GetUninitializedObject(typeof(MossVlRuntime)) };
        TextPlacement planned = new(TextPlacementMode.Split, Feasible: true, ["cuda:0", "cuda:1"], 0, 10, 20, "planned");
        TextDeviceSlot planner = new() { LoadedPath = "/models/llama.gguf", PlannedPlacement = planned };
        TextDeviceSlot idle = new() { LoadedPath = "/models/other.gguf" };
        TextDeviceSlot empty = new();

        IReadOnlyList<LoadedModelPlacement> placed = TextService.PlacementsOf(
        [
            new("vulkan:0", moss), new("cuda:0+cuda:1", planner), new("cpu", idle), new("cuda:1", empty),
        ]);

        Assert.Equal(2, placed.Count);
        LoadedModelPlacement mossPlacement = placed.Single(p => p.ModelPath == "/models/moss");
        Assert.Equal("vulkan:0", mossPlacement.DeviceKey);
        Assert.Equal(["vulkan:0"], mossPlacement.Placement.Devices);
        Assert.True(mossPlacement.Placement.Feasible);
        Assert.Same(planned, placed.Single(p => p.ModelPath == "/models/llama.gguf").Placement);
    }
}

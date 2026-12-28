using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Header-only admission of complete packed releases and original indexed files.</summary>
public sealed class PinnedTextReleaseTests : IDisposable
{
    private const string Template = "Hello {{ messages[0].content }}\n";
    private readonly string _dir = Directory.CreateTempSubdirectory("pinned-text-").FullName;
    private readonly PinnedTextRelease _release;

    public PinnedTextReleaseTests()
    {
        // Independent Python digest of a.weight F32[2,2] followed by z.weight BF16[2].
        _release = new PinnedTextRelease("test", Write("config.json", "{}"), Write("tokenizer.json", "[]"),
            Write("chat_template.jinja", Template), "unused", "a8d751e9044f604ec325055075c94c05071bd9eaed0831ddb420033e744ca4dc",
            PayloadBytes: 20, ShardedBytes: 0, ShardCount: 2, TokenizerConfig: Write("tokenizer_config.json", "{}"));
    }

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private string Write(string name, string text)
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllText(path, text);
        return ArtifactProvenance.HashFile(path)!;
    }

    private string Pack(string? template = Template, string change = "")
    {
        using Tensor a = new(change == "shape" ? new TensorShape(4, 1) : new TensorShape(2, 2), DType.F32);
        using Tensor z = new(new TensorShape(2), change == "dtype" ? DType.F16 : DType.BF16);
        string file = Path.Combine(_dir, "alternate-fp8.safetensors");
        Dictionary<string, Tensor> weights = new() { ["z.weight"] = z, [change == "name" ? "b.weight" : "a.weight"] = a };
        if (change == "missing") weights.Remove("z.weight");
        Dictionary<string, string> metadata = new() { ["format"] = "pt" };
        if (template is not null) metadata.Add("chat_template", template);
        SafeTensorsWriter.Save(file, weights, metadata);
        return file;
    }

    [RealWeightsFact("HARTSY_GLM54_INDEX")]
    [Trait("Category", "Integration")]
    public void OriginalGlm54Release_ValidatesEveryShardWithoutMapping() =>
        CheckSnapshot("HARTSY_GLM54_INDEX", GlmLoopHostPlanner.RequireRelease, 282, 118_980, 780_221_386_756);

    [RealWeightsFact("HARTSY_LING33_INDEX")]
    [Trait("Category", "Integration")]
    public void OriginalLing33Release_ValidatesEveryShardWithoutMapping() =>
        CheckSnapshot("HARTSY_LING33_INDEX", Ling33FlashHostPlanner.RequireRelease, 53, 211_321, 566_654_500_960);

    [RealWeightsFact("HARTSY_GLM54_SINGLE")]
    [Trait("Category", "Integration")]
    public void PackedGlm54Release_ValidatesEveryTensorWithoutMapping() =>
        CheckSnapshot("HARTSY_GLM54_SINGLE", GlmLoopHostPlanner.RequireRelease, 1, 118_980, 780_221_386_756);

    [RealWeightsFact("HARTSY_LING33_SINGLE")]
    [Trait("Category", "Integration")]
    public void PackedLing33Release_ValidatesEveryTensorWithoutMapping() =>
        CheckSnapshot("HARTSY_LING33_SINGLE", Ling33FlashHostPlanner.RequireRelease, 1, 211_321, 566_654_500_960);

    private static void CheckSnapshot(string variable, Func<string, CancellationToken, VerifiedTextCheckpoint> open,
        int files, int tensors, long bytes)
    {
        string path = Path.GetFullPath(Environment.GetEnvironmentVariable(variable)!);
        string directory = Path.GetDirectoryName(path)!;
        if (files != 1) Assert.Equal(HfCheckpointDirectory.IndexFileName, Path.GetFileName(path));
        using VerifiedTextCheckpoint release = open(directory, CancellationToken.None);
        using ShardedSafeTensorSet source = release.TakeWeights();
        if (files == 1) Assert.Equal(path, Assert.Single(source.Shards).Path);
        Assert.Equal(files, source.Shards.Count);
        Assert.Equal(tensors, source.Inventory.Count);
        Assert.Equal(bytes, source.TotalTensorBytes);
        Assert.Equal(0, source.MappedShardCount);
        Assert.NotEmpty(release.Template);
    }

    [Fact]
    public void CancelledAdmissionDoesNotOpenTheWeights()
    {
        Assert.Throws<OperationCanceledException>(() => _release.Open(_dir, new CancellationToken(canceled: true)));
    }

    [Fact]
    public void PackedInventory_AllowsReorderedOffsetsAndOneTransferOfTheVerifiedSource()
    {
        string file = Pack();
        File.Delete(Path.Combine(_dir, "chat_template.jinja"));
        using VerifiedTextCheckpoint release = _release.Open(_dir);
        Assert.Equal(Template, release.Template);
        using ShardedSafeTensorSet source = release.TakeWeights();
        Assert.Equal(0, source.MappedShardCount);
        Assert.Equal(file, Assert.Single(source.Shards).Path);
        Assert.Throws<ObjectDisposedException>(() => release.TakeWeights());
        release.Dispose();
        using Tensor read = source.ReadTensor("z.weight");
        Assert.Equal(DType.BF16, read.DType);
    }

    [Fact]
    public void IndexedLayout_RequiresTheExactOriginalIndexAndAggregateSize()
    {
        const string a = "model-00001-of-00002.safetensors", z = "model-00002-of-00002.safetensors";
        using Tensor first = new(new TensorShape(2, 2), DType.F32);
        using Tensor second = new(new TensorShape(2), DType.BF16);
        SafeTensorsWriter.Save(Path.Combine(_dir, a), new Dictionary<string, Tensor> { ["a.weight"] = first });
        SafeTensorsWriter.Save(Path.Combine(_dir, z), new Dictionary<string, Tensor> { ["z.weight"] = second });
        Dictionary<string, string> map = new() { ["a.weight"] = a, ["z.weight"] = z };
        string digest = Write(HfCheckpointDirectory.IndexFileName, JsonSerializer.Serialize(new { weight_map = map }));
        long stored = Directory.GetFiles(_dir, "*.safetensors").Sum(file => new FileInfo(file).Length);
        PinnedTextRelease indexed = _release with { Index = digest, ShardedBytes = stored };
        using VerifiedTextCheckpoint release = indexed.Open(_dir);
        using ShardedSafeTensorSet source = release.TakeWeights();
        Assert.Equal(2, source.Shards.Count);
        Assert.Equal(Template, release.Template);
        Assert.Throws<HartsyInferenceException>(() => (indexed with { ShardedBytes = stored - 1 }).Open(_dir));
        Assert.Throws<HartsyInferenceException>(() => _release.Open(_dir));
        Pack();
        Assert.Throws<HartsyInferenceException>(() => indexed.Open(_dir));
    }

    [Theory]
    [InlineData("shape")]
    [InlineData("dtype")]
    [InlineData("name")]
    [InlineData("missing")]
    [InlineData("trailing")]
    [InlineData("extra")]
    [InlineData("index")]
    [InlineData("other-index")]
    public void PackedInventory_RejectsOtherLayouts(string change)
    {
        string file = Pack(change: change);
        if (change == "extra") File.Copy(file, Path.Combine(_dir, "model.safetensors"));
        if (change == "other-index") Write("other.safetensors.index.json", "{}");
        if (change == "index") Write(HfCheckpointDirectory.IndexFileName, "{}");
        if (change == "trailing")
        {
            using FileStream stream = File.Open(file, FileMode.Append);
            stream.WriteByte(0);
        }
        Assert.Throws<HartsyInferenceException>(() => _release.Open(_dir));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("Hello {{ messages[0].content }}\r\n")]
    public void OnlyTheOriginalTemplateCanReplaceTheStandaloneFile(string? template)
    {
        Pack(template);
        using VerifiedTextCheckpoint release = _release.Open(_dir);
        Assert.Equal(Template, release.Template);
        File.Delete(Path.Combine(_dir, "chat_template.jinja"));
        Assert.Throws<HartsyInferenceException>(() => _release.Open(_dir));
    }

    [Theory]
    [InlineData("config.json")]
    [InlineData("tokenizer_config.json")]
    [InlineData("tokenizer.json")]
    [InlineData("chat_template.jinja")]
    public void ValidPackedWeightsNeverBypassSidecarPins(string file)
    {
        Pack();
        Write(file, "different");
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => _release.Open(_dir));
        Assert.Contains(file, error.Message);
    }
}

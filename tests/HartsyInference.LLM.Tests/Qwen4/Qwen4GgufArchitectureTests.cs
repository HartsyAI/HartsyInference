using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.Tests;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The Qwen4 GGUF reader takes its key prefix from <c>general.architecture</c> (<see cref="Qwen4GgufArchitecture"/>): <c>clef2</c> files, whose keys are the
/// <c>qwen4exp</c> ones under another prefix, are accepted; every other file reads exactly as before.</summary>
public sealed class Qwen4GgufArchitectureTests : IDisposable
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");
    private static readonly string TinyPle = Path.Combine(Root, "tiny_gguf", "tiny_ple_qwen4exp_f32.gguf");
    private const string EnvGguf = "CLEF2_GGUF", EnvConfig = "CLEF2_RELEASE_CONFIG";

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "q4arch-" + Guid.NewGuid().ToString("N"));

    public Qwen4GgufArchitectureTests() => Directory.CreateDirectory(_dir);

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void Of_ReadsClef2_AndEveryOtherFileAsQwen4Exp()
    {
        using GgufModelLoader.LoadedGgufModel qwen = GgufModelLoader.Load(TinyPle);
        string clef = Rewrite("clef2");
        using GgufModelLoader.LoadedGgufModel clef2 = GgufModelLoader.Load(clef);

        Assert.Equal("qwen4exp", Qwen4GgufArchitecture.Of(qwen.Metadata));
        Assert.Equal("clef2", Qwen4GgufArchitecture.Of(clef2.Metadata));
        Assert.Equal("qwen4exp", Qwen4GgufArchitecture.Of(new GgufMetadata()));
    }

    /// <summary>The same tiny trunk under the <c>clef2</c> prefix gives the config, the trunk layer count, the context length and the logits of the <c>qwen4exp</c> file.</summary>
    [Fact]
    public void AClef2File_ReadsAsTheQwen4ExpFileItIsCopiedFrom()
    {
        string dir = Path.Combine(Root, "tiny_ple");
        Qwen4Config hf = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "model", "config.json")));
        string clef = Rewrite("clef2");
        using GgufModelLoader.LoadedGgufModel qwen = GgufModelLoader.Load(TinyPle);
        using GgufModelLoader.LoadedGgufModel clef2 = GgufModelLoader.Load(clef);

        Qwen4Config a = Qwen4GgufConfig.Read(qwen.Metadata, hf.VocabSize, Qwen4GgufWeights.PleTableWidth(qwen.Weights));
        Qwen4Config b = Qwen4GgufConfig.Read(clef2.Metadata, hf.VocabSize, Qwen4GgufWeights.PleTableWidth(clef2.Weights));

        Assert.Equal(JsonSerializer.Serialize(a), JsonSerializer.Serialize(b));
        Assert.Equal(Qwen4MtpLayout.TrunkLayers(qwen.Metadata), Qwen4MtpLayout.TrunkLayers(clef2.Metadata));
        Assert.Equal(Qwen4GgufConfig.ContextLength(qwen.Metadata), Qwen4GgufConfig.ContextLength(clef2.Metadata));
        using IBackend backend = new CpuBackend();
        Qwen4Weights weights = Qwen4GgufWeights.Load(clef, b);
        using Qwen4Model model = Qwen4Model.FromWeights(backend, weights);
        Qwen4EngineParityTests.AssertClose("clef2 gguf logits", Qwen4EngineParityTests.ReadExpected(dir, "logits"), model.Logits(Qwen4EngineParityTests.ReadIds(dir)));
    }

    /// <summary>A file that names another architecture is still read under the <c>qwen4exp</c> prefix, so its missing keys are refused as before.</summary>
    [Fact]
    public void AFileOfAnotherArchitecture_IsStillReadAsQwen4Exp_AndRefusedForItsMissingKeys()
    {
        string other = Rewrite("llama");
        using GgufModelLoader.LoadedGgufModel model = GgufModelLoader.Load(other);

        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => Qwen4GgufConfig.Read(model.Metadata, 512, 0));
        Assert.Contains("qwen4exp", ex.Message, StringComparison.Ordinal);
    }

    /// <summary>A <c>clef2</c> file that lacks its block count is refused under its own name, so the prefix <see cref="Qwen4GgufArchitecture.Of"/> picked is what the message says.</summary>
    [Fact]
    public void AClef2FileWithoutABlockCount_IsRefusedAsAClef2File()
    {
        string clef = Rewrite("clef2", skipKey: "block_count");
        using GgufModelLoader.LoadedGgufModel model = GgufModelLoader.Load(clef);

        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => Qwen4GgufConfig.Read(model.Metadata, 512, 0));

        Assert.Contains("The clef2 GGUF has block_count 0", ex.Message, StringComparison.Ordinal);
    }

    /// <summary>The PLE layer index base, on the real Clef-2 GGUF header: the file's <c>clef2.ple.layers</c> are layer indices, the release's <c>ple_layer_ids</c> are index + 1
    /// (2 there, 1 here), and the two configs agree on the rest of the trunk.</summary>
    [RealWeightsFact(EnvGguf, EnvConfig)]
    public void TheRealClef2Header_GivesTheConfigOfTheHuggingFaceRelease()
    {
        string config = Environment.GetEnvironmentVariable(EnvConfig)!;
        Qwen4Config hf = Qwen4Config.FromJson(File.ReadAllText(config));
        string path = Environment.GetEnvironmentVariable(EnvGguf)!;
        using GgufModelLoader.LoadedGgufModel gguf = GgufModelLoader.Load(path);
        Assert.Equal("clef2", Qwen4GgufArchitecture.Of(gguf.Metadata));
        Assert.Equal(new[] { 1 }, gguf.Metadata.GetIntArray("clef2.ple.layers")!);
        // The vocabulary size the load uses is the embedded tokenizer's token count; it is the release's, and the output matrix has that many rows.
        int vocab = gguf.Metadata.GetStringArray("tokenizer.ggml.tokens")!.Length;
        using GgufLoader header = new();
        header.Load(path);
        Assert.Equal(hf.VocabSize, vocab);
        Assert.Equal(vocab, header.Descriptors["output.weight"].Shape[1]);

        Qwen4Config fromGguf = Qwen4GgufConfig.Read(gguf.Metadata, vocab, Qwen4GgufWeights.PleTableWidth(gguf.Weights));

        Assert.Equal(new[] { 1 }, fromGguf.PleLayers);
        Assert.Equal(hf.PleLayers, fromGguf.PleLayers);
        Assert.Equal(hf.NumLayers, fromGguf.NumLayers);
        Assert.Equal(hf.HiddenSize, fromGguf.HiddenSize);
        Assert.Equal(hf.NumExperts, fromGguf.NumExperts);
        Assert.Equal(hf.NumExpertsPerTok, fromGguf.NumExpertsPerTok);
        Assert.Equal(hf.PleEmbedDim, fromGguf.PleEmbedDim);
        Assert.Equal(hf.IndexerCompressRatio, fromGguf.IndexerCompressRatio);
        Assert.Equal(hf.VocabSize, fromGguf.VocabSize);
        Assert.Equal(hf.LinearLayers, fromGguf.LinearLayers);
    }

    /// <summary>The tiny PLE GGUF written again with every <c>qwen4exp.</c> key under <paramref name="arch"/> and <c>general.architecture</c> set to it.</summary>
    private string Rewrite(string arch, string? skipKey = null)
    {
        string path = Path.Combine(_dir, arch + (skipKey is null ? "" : "-no-" + skipKey) + ".gguf");
        using GgufLoader source = new();
        source.Load(TinyPle);
        System.Reflection.FieldInfo field = typeof(GgufMetadata).GetField("_values", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!;
        Dictionary<string, object> values = (Dictionary<string, object>)field.GetValue(source.Metadata)!;
        using (GgufWriter writer = new(path))
        {
            foreach (KeyValuePair<string, object> kv in values)
            {
                string key = kv.Key.StartsWith("qwen4exp.", StringComparison.Ordinal) ? arch + kv.Key["qwen4exp".Length..] : kv.Key;
                if (skipKey is not null && key == arch + "." + skipKey)
                {
                    continue;
                }
                writer.SetMetadata(key, kv.Key == "general.architecture" ? arch : kv.Value);
            }
            foreach (GgufTensorDescriptor desc in source.Descriptors.Values)
            {
                // Each tensor goes back in the header's own (ggml) order: GetTensor hands out row-major [out, in], which would swap the file's shape.
                writer.AddTensor(desc.Name, source.GetTensor(desc.Name).Reshape(new TensorShape([.. Enumerable.Range(0, desc.Shape.Rank).Reverse().Select(i => desc.Shape[i])])));
            }
            writer.Flush();
        }
        return path;
    }
}

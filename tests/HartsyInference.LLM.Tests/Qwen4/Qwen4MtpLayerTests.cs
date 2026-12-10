using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Gguf;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>A qwen4exp GGUF that bundles a draft (MTP) block runs its trunk only, as llama.cpp does: <c>block_count</c> counts the draft block,
/// <c>nextn_predict_layers</c> says how many, and the per-layer arrays carry an entry for it.</summary>
public sealed class Qwen4MtpLayerTests
{
    private const string Arch = "qwen4exp";
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    [Fact]
    public void TrunkConfig_DropsTheDraftBlockFromTheLayerCountAndTheArrays()
    {
        using TempGguf withDraft = TempGguf.WithDraft("tiny_qwen4exp_f32.gguf");
        using GgufModelLoader.LoadedGgufModel plain = GgufModelLoader.Load(Path.Combine(Root, "tiny_gguf", "tiny_qwen4exp_f32.gguf"));
        using GgufModelLoader.LoadedGgufModel bundled = GgufModelLoader.Load(withDraft.Path);
        int vocab = 1000;
        Qwen4Config expected = Qwen4GgufConfig.Read(plain.Metadata, vocab, 0);
        Qwen4Config actual = Qwen4GgufConfig.Read(bundled.Metadata, vocab, 0);

        Assert.Equal(expected.NumLayers + 1, bundled.Metadata.GetInteger($"{Arch}.block_count"));
        Assert.Equal(1, Qwen4MtpLayout.DraftLayers(bundled.Metadata));
        Assert.Equal(expected.NumLayers, actual.NumLayers);
        Assert.Equal(expected.LinearLayers, actual.LinearLayers);
        Assert.Equal(expected.IndexerCompressRatio, actual.IndexerCompressRatio);
    }

    [Fact]
    public void Logits_AreTheSameWithAndWithoutTheDraftBlock()
    {
        string dir = Path.Combine(Root, "tiny");
        int[] ids = Qwen4EngineParityTests.ReadIds(dir);
        Qwen4Config cfg = Qwen4Config.FromJson(File.ReadAllText(Path.Combine(dir, "model", "config.json")));
        using IBackend backend = new CpuBackend();
        using Qwen4Model plain = Qwen4Model.FromWeights(backend, Qwen4GgufWeights.Load(Path.Combine(Root, "tiny_gguf", "tiny_qwen4exp_f32.gguf"), cfg));
        float[] expected = plain.Logits(ids);

        using TempGguf withDraft = TempGguf.WithDraft("tiny_qwen4exp_f32.gguf");
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(withDraft.Path);
        Qwen4Config bundledConfig = Qwen4GgufConfig.Read(handle.Metadata, cfg.VocabSize, Qwen4GgufWeights.PleTableWidth(handle.Weights));
        using Qwen4Model bundled = Qwen4Model.FromWeights(backend, Qwen4GgufWeights.Load(withDraft.Path, bundledConfig));
        float[] actual = bundled.Logits(ids);

        Assert.Equal(expected.Length, actual.Length);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void IsDraftTensor_NamesTheBlocksPastTheTrunkAndTheNextnTensors()
    {
        Assert.False(Qwen4MtpLayout.IsDraftTensor("blk.39.attn_q.weight", 40));
        Assert.True(Qwen4MtpLayout.IsDraftTensor("blk.40.attn_q.weight", 40));
        Assert.True(Qwen4MtpLayout.IsDraftTensor("blk.40.nextn.eh_proj.weight", 40));
        Assert.True(Qwen4MtpLayout.IsDraftTensor("nextn.eh_proj.weight", 40));
        Assert.False(Qwen4MtpLayout.IsDraftTensor("output.weight", 40));
    }

    /// <summary>A copy of a tiny fixture GGUF with one more block (a copy of the last) and the metadata and tensors of a draft block.</summary>
    private sealed class TempGguf : IDisposable
    {
        public string Path { get; }

        private TempGguf(string path) => Path = path;

        public static TempGguf WithDraft(string fixture)
        {
            string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"qwen4-mtp-{Guid.NewGuid():N}.gguf");
            using GgufModelLoader.LoadedGgufModel source = GgufModelLoader.Load(System.IO.Path.Combine(Root, "tiny_gguf", fixture));
            int blocks = source.Metadata.GetInteger($"{Arch}.block_count");
            using (GgufWriter writer = new(path))
            {
                foreach (string key in source.Metadata.Keys)
                {
                    if (key == "general.alignment" || !source.Metadata.TryGetValue(key, out object? value) || value is null) continue;
                    object written = key switch
                    {
                        $"{Arch}.block_count" => (uint)(blocks + 1),
                        $"{Arch}.attention.recurrent_layers" => ((bool[])value).Append(false).ToArray(),
                        $"{Arch}.attention.compress_ratios" => value is int[] ratios ? ratios.Append(ratios.LastOrDefault()).ToArray() : value,
                        _ => value,
                    };
                    writer.SetMetadata(key, written);
                }
                writer.SetMetadata($"{Arch}.nextn_predict_layers", 1u);
                foreach ((string name, Tensor tensor) in GgufModelLoader.RelabelToPyTorchOrder(source.Weights))
                {
                    writer.AddTensor(name, tensor);
                    string prefix = $"blk.{blocks - 1}.";
                    if (name.StartsWith(prefix, StringComparison.Ordinal)) writer.AddTensor($"blk.{blocks}." + name[prefix.Length..], tensor);
                }
                using Tensor eh = new(new TensorShape(4, 8), DType.F32);
                writer.AddTensor($"blk.{blocks}.nextn.eh_proj.weight", eh);
                writer.Flush();
            }
            return new TempGguf(path);
        }

        public void Dispose() => File.Delete(Path);
    }
}

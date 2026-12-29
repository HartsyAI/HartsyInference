using System.Text.Json.Nodes;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.Tests;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Nemotron;

// Both the native buffer and mapping counters are process-wide.
[CollectionDefinition(nameof(NemotronDecisionLifetimeTests), DisableParallelization = true)]
public sealed class NemotronDecisionCounters;

[Collection(nameof(NemotronDecisionLifetimeTests))]
public sealed class NemotronDecisionLifetimeTests : IDisposable
{
    private readonly DirectoryInfo _directory = Directory.CreateTempSubdirectory("nemotron-ownership-");

    [Fact]
    public void RepeatedOpenReleasesFusedProjectionsNormCastAndMappingImmediately()
    {
        NemotronTinyRelease.Write(_directory.FullName, bf16Norm: true);
        (long native, long mapped) = Baseline();
        for (int i = 0; i < 2; i++)
        {
            using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory.FullName);
            Tensor norm = pipeline.LoadedWeights["model.norm.weight"];
            Assert.Equal(DType.BF16, norm.DType);
            Assert.Equal((ushort)0x3f80, norm.AsReadOnlySpan<ushort>()[0]);
            // F32 QKV (16+8+8 rows), gate/up (32+32 rows) and the widened final norm.
            const long copies = (32 + 64 + 1) * NemotronTinyRelease.Hidden * sizeof(float);
            Assert.Equal(native + copies, NativeBuffer.LiveBytes);
            Assert.True(MmapHandle.LiveMappedBytes > mapped);
            pipeline.Dispose();
            Assert.Equal(native, NativeBuffer.LiveBytes);
            Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
            GC.KeepAlive(pipeline);
        }
    }

    [Fact]
    public void MissingSecondLayerReleasesCompletedFirstLayerAndMapping()
    {
        NemotronTinyRelease.Write(_directory.FullName, bf16Norm: true);
        string path = Path.Combine(_directory.FullName, "config.json");
        JsonObject config = JsonNode.Parse(File.ReadAllText(path))!.AsObject();
        config["num_hidden_layers"] = 2;
        File.WriteAllText(path, config.ToJsonString());

        (long native, long mapped) = Baseline();
        KeyNotFoundException error = Assert.Throws<KeyNotFoundException>(() => NemotronDecisionPipeline.Open(_directory.FullName));
        Assert.Contains("model.layers.1.input_layernorm.weight", error.Message);
        Assert.Equal(native, NativeBuffer.LiveBytes);
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
    }

    private static (long Native, long Mapped) Baseline()
    {
        // Drain previous tests only. The assertions after this point require synchronous release.
        GC.Collect();
        GC.WaitForPendingFinalizers();
        return (NativeBuffer.LiveBytes, MmapHandle.LiveMappedBytes);
    }

    public void Dispose() => _directory.Delete(recursive: true);
}

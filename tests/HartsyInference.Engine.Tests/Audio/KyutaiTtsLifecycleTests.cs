using System.Reflection;
using HartsyInference.Audio.Models.Codecs;
using HartsyInference.Audio.Models.Codecs.Mimi;
using HartsyInference.Audio.Models.Kyutai;
using HartsyInference.Audio.Streaming;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Tests.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Audio;

/// <summary>Small local tensor tables and injected backend failures exercise the actual Kyutai load and stream boundaries.</summary>
[Collection(HostMemoryCountersCollection.Name)]
public sealed class KyutaiTtsLifecycleTests(ITestOutputHelper output)
{
    /// <summary>The local DSM file, Mimi and SentencePiece assets must share a directory.
    /// This loads the real session without fetching a voice or synthesizing any audio.</summary>
    [RealWeightsFact("HARTSY_KYUTAI_TTS_DSM")]
    [Trait("Category", "Integration")]
    public void InstalledSessionMatchesNativeAndMappedInventoryAndReturnsBothOnDispose()
    {
        string dsm = Path.GetFullPath(Environment.GetEnvironmentVariable("HARTSY_KYUTAI_TTS_DSM")!);
        string directory = Path.GetDirectoryName(dsm)!;
        string mimi = Path.Combine(directory, KyutaiTtsModel.MimiFile);
        string spm = Path.Combine(directory, KyutaiTtsModel.SpmFile);
        Assert.True(File.Exists(mimi), $"Missing local Mimi weights: {mimi}");
        Assert.True(File.Exists(spm), $"Missing local SentencePiece tokenizer: {spm}");
        KyutaiTtsHostProfile expected = KyutaiTtsHostProfile.Read(dsm, mimi)
            ?? throw new InvalidDataException("Expected the released Kyutai TTS DSM and Mimi layout.");

        GC.Collect();
        GC.WaitForPendingFinalizers();
        long native = NativeBuffer.LiveBytes, mapped = MmapHandle.LiveMappedBytes;
        int admissions = 0;
        using (StreamingTtsRunner runner = KyutaiTtsModel.LoadLocal(dsm, mimi, spm, actual =>
        {
            admissions++;
            Assert.Equal<KyutaiTtsHostProfile?>(expected, actual);
            Assert.Equal(native, NativeBuffer.LiveBytes);
            Assert.Equal(expected.MappedBytes, MmapHandle.LiveMappedBytes - mapped);
        }, default))
        {
            Assert.Equal(1, admissions);
            Assert.True(runner.KyutaiFrameBudget!("Hello") > 0);
            Assert.Equal(0L, runner.KyutaiRetainedVoiceBytes!());
            long resident = NativeBuffer.LiveBytes - native, mappings = MmapHandle.LiveMappedBytes - mapped;
            output.WriteLine($"Loaded native {resident} / expected {expected.OwnedBytes} B, mapped {mappings} / expected {expected.MappedBytes} B.");
            Assert.Equal(expected.OwnedBytes, resident);
            Assert.Equal(expected.MappedBytes, mappings);
        }
        output.WriteLine($"After disposal native {NativeBuffer.LiveBytes - native} B, mapped {MmapHandle.LiveMappedBytes - mapped} B above baseline.");
        Assert.Equal(native, NativeBuffer.LiveBytes);
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(MoshiTtsGenerator.TextCard)]
    [InlineData(int.MaxValue)]
    public void InvalidLookaheadTokensAreRejectedBeforeEmbeddingLookup(int invalid)
    {
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => KyutaiTtsModel.Entries(
            word => word == "later" ? [5, invalid] : [7], "first next later"));
        Assert.Contains("SentencePiece", error.Message);
    }

    [Fact]
    public void BoundaryTokensAndInitialSpeakerArePreserved()
    {
        List<KyutaiTextScheduler.Entry> entries = KyutaiTtsModel.Entries(
            static _ => [0, MoshiTtsGenerator.TextCard - 1], "word");
        Assert.Equal(new[] { KyutaiTextScheduler.Main, 0, MoshiTtsGenerator.TextCard - 1 }, Assert.Single(entries).Tokens);
    }

    [Fact]
    public void RefusalCancellationAndBrokenSecondMappingReleaseEverything()
    {
        string first = Path.GetTempFileName(), second = Path.GetTempFileName();
        try
        {
            using Tensor marker = new(new TensorShape(1), DType.F16);
            SafeTensorsWriter.Save(first, new Dictionary<string, Tensor> { ["marker"] = marker });
            File.Copy(first, second, overwrite: true);
            GC.Collect();
            GC.WaitForPendingFinalizers();
            long start = MmapHandle.LiveMappedBytes, bytes = new FileInfo(first).Length;
            InvalidOperationException refusal = new("injected admission refusal");
            Assert.Same(refusal, Assert.Throws<InvalidOperationException>(() =>
                KyutaiTtsModel.LoadLocal(first, second, "unused", profile =>
                {
                    Assert.Null(profile);
                    Assert.Equal(start + 2 * bytes, MmapHandle.LiveMappedBytes);
                    throw refusal;
                }, default)));
            Assert.Equal(start, MmapHandle.LiveMappedBytes);

            using CancellationTokenSource stop = new();
            Assert.Throws<OperationCanceledException>(() =>
                KyutaiTtsModel.LoadLocal(first, second, "unused", _ => stop.Cancel(), stop.Token));
            Assert.Equal(start, MmapHandle.LiveMappedBytes);

            Assert.Throws<InvalidDataException>(() => KyutaiTtsModel.LoadLocal(first, second, "unused", null, default));
            Assert.Equal(start, MmapHandle.LiveMappedBytes);

            File.WriteAllBytes(second, [1, 2, 3]);
            Assert.Throws<HartsyInference.Core.Exceptions.HartsyInferenceException>(() =>
                KyutaiTtsModel.LoadLocal(first, second, "unused", _ => throw refusal, default));
            Assert.Equal(start, MmapHandle.LiveMappedBytes);
        }
        finally
        {
            File.Delete(first);
            File.Delete(second);
        }
    }

    [Fact]
    public void VoiceLookupUsesTheSameKeyForTheVersionedFileAndItsAlias()
    {
        string key = KyutaiTtsModel.VoiceFile(null);
        Assert.Equal("voice-donations/0a67_enhanced.wav.1e68beda@240.safetensors", key);
        Assert.Equal(key, KyutaiTtsModel.VoiceFile("default"));
        Assert.Equal(key, KyutaiTtsModel.VoiceFile("voice-donations/0a67_enhanced.wav"));
        Assert.Equal(key, KyutaiTtsModel.VoiceFile(key));
        Assert.Throws<ArgumentException>(() => KyutaiTtsModel.VoiceFile("voices/../other"));
        Assert.Throws<ArgumentException>(() => KyutaiTtsModel.VoiceFile("voices/\0bad"));
    }

    [Fact]
    public void IncompleteGeneratorReleasesWidenedWeightsAndLeavesBorrowedOnesAlone()
    {
        using Tensor half = new(new TensorShape(2), DType.F16);
        using Tensor borrowed = new(new TensorShape(1), DType.F32);
        half.AsSpan<Half>().Fill((Half)3);
        borrowed.AsSpan<float>()[0] = 5;
        Dictionary<string, Tensor> incomplete = new()
        {
            ["transformer.layers.0.self_attn.in_proj_weight"] = half,
            ["transformer.layers.0.self_attn.out_proj.weight"] = borrowed,
        };
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long before = NativeBuffer.LiveBytes;
        using (MoshiTtsGenerator generator = new())
        {
            Assert.Throws<KeyNotFoundException>(() => generator.LoadWeights(incomplete));
            Assert.Equal(before + 2 * sizeof(float), NativeBuffer.LiveBytes);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal(5f, borrowed.AsReadOnlySpan<float>()[0]);
        Assert.Equal((Half)3, half.AsReadOnlySpan<Half>()[0]);
    }

    [Theory]
    [InlineData(4)]
    [InlineData(6)]
    public void ASecondLayerFaultReleasesCrossCacheAndTemporaries(int failAt)
    {
        using IBackend backend = DispatchProxy.Create<IBackend, ProjectionBackend>();
        ProjectionBackend proxy = (ProjectionBackend)backend;
        using MoshiTransformer model = new(layers: 2);
        using Tensor cross = new(new TensorShape(1, 1, MoshiTransformer.Dim), DType.F32);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        long before = NativeBuffer.LiveBytes;
        proxy.FailAt = failAt;
        OutOfMemoryException error = Assert.Throws<OutOfMemoryException>(() => model.PrecomputeCrossKv(backend, cross));
        Assert.Equal("injected projection failure", error.Message);
        Assert.Equal(before, NativeBuffer.LiveBytes);
        proxy.FailAt = 0;
        using (MoshiTransformer.CrossKvCache retry = model.PrecomputeCrossKv(backend, cross))
            Assert.Equal(2, retry.K.Length);
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    public class ProjectionBackend : DispatchProxy
    {
        private int _calls;
        internal int FailAt { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == "Dispose") return null;
            if (targetMethod?.Name is not ("Linear" or "Permute0213"))
                throw new NotSupportedException(targetMethod?.Name);
            ((Tensor)args![0]!).AsSpan<float>().Fill(1f);
            if (++_calls == FailAt) throw new OutOfMemoryException("injected projection failure");
            return null;
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task StoppingAFullStreamJoinsTheProducerAndSurfacesGenuineFailures(bool fail)
    {
        using IBackend backend = DispatchProxy.Create<IBackend, ProjectionBackend>();
        using StreamingCodecDecoder<Mimi> decoder = new(new Mimi(MimiConfig.Mimi24kHzDsm), backend,
            static (_, _, _, _, _) => new Tensor(new TensorShape(1, 1, 1), DType.F32), 24000, channelCapacity: 1);
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(10));
        TaskCompletionSource blocked = new(TaskCreationOptions.RunContinuationsAsynchronously);
        bool exited = false;
        void Produce(CancellationToken stop)
        {
            using Tensor codes = new(new TensorShape(1), DType.I32);
            try
            {
                for (int i = 0; i < 3; i++)
                {
                    ValueTask write = decoder.SubmitChunkAsync(codes, 1, stop);
                    if (i == 2 && !write.IsCompleted) blocked.SetResult();
                    write.AsTask().GetAwaiter().GetResult();
                }
            }
            finally
            {
                exited = true;
                if (fail) throw new InvalidOperationException("producer failed");
            }
        }
        IAsyncEnumerator<AudioChunk> stream = KyutaiTtsModel.StreamChunks(decoder, Produce, timeout.Token).GetAsyncEnumerator();
        try
        {
            Assert.True(await stream.MoveNextAsync());
            await blocked.Task.WaitAsync(timeout.Token);
        }
        finally
        {
            Task dispose = stream.DisposeAsync().AsTask().WaitAsync(timeout.Token);
            if (fail)
            {
                InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(() => dispose);
                Assert.Equal("producer failed", error.Message);
            }
            else await dispose;
        }
        Assert.True(exited);
    }
}

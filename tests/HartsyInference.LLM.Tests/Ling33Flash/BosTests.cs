using System.Diagnostics;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Numerics;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Ling33Flash;

/// <summary>All 72 text layers on the official beginning-of-sequence ID, with the expert subset chosen by PyTorch.</summary>
public sealed class BosTests(ITestOutputHelper log)
{
    [Trait("Category", "Integration")]
    [RealWeightsFact("LING33_CONFIG", "LING33_BOS_INPUT", "LING33_BOS_REFERENCE")]
    public void BeginningOfSequenceMatchesPytorchVocabulary()
    {
        static string Env(string name) => Environment.GetEnvironmentVariable(name)!;
        string directory = Path.GetDirectoryName(Env("LING33_BOS_INPUT"))!;
        string[] files =
        [
            Env("LING33_BOS_INPUT"), Path.Combine(directory, "output.safetensors"),
            .. Enumerable.Range(0, 72).Select(i => Path.Combine(directory, $"layer-{i:D2}.safetensors")),
            .. Enumerable.Range(4, 68).Select(i => Path.Combine(directory, $"routed-{i:D2}.safetensors")),
        ];
        using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(Env("LING33_CONFIG")));
        using CpuBackend backend = new();
        using Process process = Process.GetCurrentProcess();
        Stopwatch timer = Stopwatch.StartNew();
        using HfQuantCheckpoint checkpoint = HfQuantCheckpoint.OpenFiles(files);
        using Ling33FlashTextDecoder decoder = new(backend, checkpoint, config.RootElement, 1);
        double load = timer.Elapsed.TotalSeconds;
        timer.Restart();
        float[] logits = decoder.Forward([156891]);
        timer.Stop();
        process.Refresh();
        log.WriteLine($"BOS, {CpuParallel.MaxThreads} threads, {load:F3}s open, {timer.Elapsed.TotalSeconds:F3}s forward, peak {process.PeakWorkingSet64} bytes.");
        Assert.Equal(1, decoder.Length);
        Assert.Equal(157184, logits.Length);
        Assert.True(logits.All(float.IsFinite));
        if (Environment.GetEnvironmentVariable("LING33_ARTIFACTS") is { Length: > 0 } output)
        {
            string path = Path.Combine(output, $"ling33-bos-{Guid.NewGuid():N}.f32");
            using FileStream file = new(path, FileMode.CreateNew, FileAccess.Write);
            file.Write(MemoryMarshal.AsBytes(logits.AsSpan()));
            log.WriteLine($"Saved {path}.");
        }
        float[] expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Env("LING33_BOS_REFERENCE"))).ToArray();
        int best = Array.IndexOf(logits, logits.Max());
        log.WriteLine($"Greedy next token {best} with logit {logits[best]:G9}.");
        Assert.Equal(Array.IndexOf(expected, expected.Max()), best);
        DenseLayerTests.Compare(log, expected, logits, "BOS vocabulary");
    }
}

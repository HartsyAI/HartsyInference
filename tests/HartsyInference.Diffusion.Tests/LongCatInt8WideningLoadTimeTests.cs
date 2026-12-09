using System.Diagnostics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>How fast the released INT8 LongCat DiT widens to BF16 on the host, as a CPU shard needs it, from a cold page cache: a disk-read
/// measurement, not a numerical one (the unit tests show the routes widen to the same bytes). <c>HARTSY_LONGCAT_WIDEN_MODE</c> picks the route:
/// <c>policy</c> (default) is the load path, <see cref="LongCatCheckpoint.Open"/> then <see cref="QuantizedWeightPolicy"/>, which reads each
/// weight into owned memory in 16 MiB reads, and holds every widened weight until the end (about twice the INT8 bytes: some 32 GB for the
/// released DiT; it refuses to start with less memory available); <c>mapped-random</c> widens straight from a mapping advised <c>MADV_RANDOM</c>, as the load path
/// did before; <c>mapped-readahead</c> does the same with readahead left on. The mapped routes stop after <c>HARTSY_LONGCAT_WIDEN_SECONDS</c>
/// (default 600) and report the rate so far. Runs only when HARTSY_LONGCAT_INT8_INDEX names the release's index beside its shards.</summary>
[Trait("Category", "Integration")]
public sealed class LongCatInt8WideningLoadTimeTests(ITestOutputHelper output)
{
    private const string EnvName = "HARTSY_LONGCAT_INT8_INDEX";

    [WideningFact]
    public void ReportsTheHostWideningRate()
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(Environment.GetEnvironmentVariable(EnvName)!))!;
        string mode = Environment.GetEnvironmentVariable("HARTSY_LONGCAT_WIDEN_MODE") ?? "policy";
        double budget = double.TryParse(Environment.GetEnvironmentVariable("HARTSY_LONGCAT_WIDEN_SECONDS"), out double s) ? s : 600;
        Stopwatch clock = Stopwatch.StartNew();
        (int widened, long bytes, bool complete) = mode switch
        {
            "policy" => Policy(directory),
            "mapped-random" => Mapped(directory, adviseRandom: true, budget),
            "mapped-readahead" => Mapped(directory, adviseRandom: false, budget),
            _ => throw new ArgumentException($"HARTSY_LONGCAT_WIDEN_MODE '{mode}' is not policy, mapped-random or mapped-readahead."),
        };
        double seconds = clock.Elapsed.TotalSeconds;
        output.WriteLine($"[LongCatWiden] mode={mode} weights={widened} int8MiB={bytes >> 20} seconds={seconds:F1} "
            + $"MBps={bytes / 1e6 / seconds:F1} complete={complete}");
        Assert.True(widened > 0);
    }

    private static (int Widened, long Bytes, bool Complete) Policy(string directory)
    {
        using LongCatCheckpoint checkpoint = LongCatCheckpoint.Open(directory);
        Assert.True(checkpoint.IsInt8);
        Dictionary<string, Tensor> weights = new(checkpoint.Weights, StringComparer.Ordinal);
        long bytes = weights.Values.Where(static t => t.DType == DType.I8 && t.QuantInfo is not null).Sum(static t => t.ElementCount);
        // The policy holds every widened weight until it is disposed: BF16 is twice the INT8 bytes (the few F32-input layers four times).
        long needed = 2 * bytes + (4L << 30), available = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        if (available < needed)
            throw new InvalidOperationException($"policy mode holds about {2 * bytes >> 30} GiB of widened weights; {available >> 30} GiB is "
                + $"available and {needed >> 30} GiB is needed. Raise the memory cap or use a mapped mode.");
        using QuantizedWeightPolicy.PreparedWeights prepared = QuantizedWeightPolicy.PrepareFor(weights, static _ => false, "cpu", DType.BF16);
        return (prepared.WidenedCount, bytes, true);
    }

    private static (int Widened, long Bytes, bool Complete) Mapped(string directory, bool adviseRandom, double budgetSeconds)
    {
        using ShardedSafeTensorSet set = ShardedSafeTensorSet.OpenIndex(directory, new ShardSetOptions { AdviseRandom = adviseRandom },
            LongCatCheckpoint.Int8IndexFileName);
        Stopwatch clock = Stopwatch.StartNew();
        int widened = 0;
        long bytes = 0;
        foreach (string name in set.Inventory.Keys.Where(static k => k.EndsWith(LongCatInt8Converter.QuantizedSuffix, StringComparison.Ordinal)))
        {
            if (clock.Elapsed.TotalSeconds > budgetSeconds) return (widened, bytes, false);
            using Tensor weight = set.GetTensor(name);
            using Tensor scale = set.GetTensor(name[..^LongCatInt8Converter.QuantizedSuffix.Length] + LongCatInt8Converter.ScaleSuffix);
            using Tensor wide = Int8ConvRotCodec.DequantToBf16(weight, scale, 0, referenceRounding: true);
            widened++;
            bytes += weight.ElementCount;
        }
        return (widened, bytes, true);
    }

    private sealed class WideningFactAttribute : FactAttribute
    {
        public WideningFactAttribute()
        {
            string? index = Environment.GetEnvironmentVariable(EnvName);
            if (string.IsNullOrWhiteSpace(index) || !File.Exists(index))
                Skip = $"SKIPPED: {EnvName} is unset or not an existing file.";
        }
    }
}

using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes;
using HartsyInference.ModelAssets.Lora;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests;

/// <summary>Real-file probe: loads the MiniMax-H3 image w4a8 DiT on the CPU backend (weights stay packed) and merges a real
/// LoRA onto it. Runs only when <c>HARTSY_H3_W4A8_DIT</c> and <c>HARTSY_H3_LORA</c> name existing files.</summary>
[Trait("Category", "Integration")]
public sealed class MiniMaxH3W4a8ProbeTests
{
    private readonly ITestOutputHelper _output;

    public MiniMaxH3W4a8ProbeTests(ITestOutputHelper output) => _output = output;

    [Fact]
    public void W4a8DitLoadsPackedAndSkeletorMerges()
    {
        string? dit = Environment.GetEnvironmentVariable("HARTSY_H3_W4A8_DIT");
        string? lora = Environment.GetEnvironmentVariable("HARTSY_H3_LORA");
        if (string.IsNullOrEmpty(dit) || string.IsNullOrEmpty(lora) || !File.Exists(dit) || !File.Exists(lora))
        {
            return;
        }

        long before = Process.GetCurrentProcess().WorkingSet64;
        List<IDisposable> loaders = [];
        try
        {
            using IBackend backend = new CpuBackend();
            MiniMaxH3Transformer transformer = MiniMaxH3Components.LoadTransformer(dit, loaders, DType.F32,
                [backend], out MiniMaxH3Config config, out Dictionary<string, Tensor> weights);
            long afterLoad = Process.GetCurrentProcess().WorkingSet64;
            _output.WriteLine($"blocks={config.NumLayers} hidden={config.HiddenSize} tensors={weights.Count}");
            _output.WriteLine($"RSS before={before / 1_000_000_000.0:F2} GB after load={afterLoad / 1_000_000_000.0:F2} GB");

            Dictionary<string, int> dtypes = new(StringComparer.Ordinal);
            Dictionary<string, int> formats = new(StringComparer.Ordinal);
            foreach (Tensor t in weights.Values)
            {
                string d = t.DType.ToString();
                dtypes[d] = dtypes.TryGetValue(d, out int dn) ? dn + 1 : 1;
                string f = t.QuantInfo?.Format ?? "none";
                formats[f] = formats.TryGetValue(f, out int fn) ? fn + 1 : 1;
            }
            _output.WriteLine("dtypes: " + string.Join(", ", dtypes.Select(kv => $"{kv.Key}={kv.Value}")));
            _output.WriteLine("quant formats: " + string.Join(", ", formats.Select(kv => $"{kv.Key}={kv.Value}")));

            using LoraStack? stack = RecipeLoraMerge.Apply(
                [new LoraResolver.LoraSpec { FilePath = lora, ModelStrength = 1f, TencStrength = 1f }],
                backend, new LoraMergeTargets { Transformer = weights }, "H3W4a8Probe");
            _output.WriteLine(stack is null
                ? "merge: no LoRA applied"
                : $"merge: applied={stack.Report.Applied} skippedMissing={stack.Report.SkippedMissing} skippedShape={stack.Report.SkippedShape}");
            _output.WriteLine($"RSS after merge={Process.GetCurrentProcess().WorkingSet64 / 1_000_000_000.0:F2} GB");
            GC.KeepAlive(transformer);
        }
        finally
        {
            foreach (IDisposable loader in loaders)
            {
                loader.Dispose();
            }
        }
    }
}

using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>The tiny checkpoint and reference velocities come from ComfyUI's own <c>comfy/ldm/flux3/model.py</c>
/// (<c>tests/python-reference/dump_flux3_reference.py</c>; F16 weights, F32 compute): the port, fed through
/// <see cref="Flux3CheckpointConverter"/> (fused qkv split), must reproduce the guided, reference-edit and flow-map
/// velocities and the precomputed text stream.</summary>
public sealed unsafe class Flux3ParityTests(ITestOutputHelper output)
{
    private const int Context = 64;
    private const float Tolerance = 2e-4f;
    private static readonly string FixturePath = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Flux3", "flux3_tiny.safetensors");

    [Fact]
    public void Guided_TextOnly_MatchesComfy() =>
        Run((transformer, backend, f) =>
        {
            Flux3ConditionInput input = Flux3ConditionInput.TextOnly(f["inputs.context"]);
            using Flux3ConditionStates states = transformer.PrecomputeConditioning(backend, input);
            AssertClose(f["guided.txt_states"], states.Text, "txt_states");
            using Tensor velocity = transformer.Forward(backend, f["inputs.latent"], 2, 3, 0.7f, input, states);
            AssertClose(f["guided.velocity"], velocity, "guided velocity");
        }, flowMap: false);

    [Fact]
    public void Edit_TwoReferences_MatchesComfy() =>
        Run((transformer, backend, f) =>
        {
            using Tensor references = new Tensor(new TensorShape(1, 4 + 2, 128), DType.F32);
            backend.Concat(references, [f["inputs.ref0"], f["inputs.ref1"]], 1);
            Flux3ConditionInput input = new Flux3ConditionInput(f["inputs.context"], references, [(2, 2), (1, 2)]);
            using Tensor velocity = transformer.Forward(backend, f["inputs.latent"], 2, 3, 0.7f, input, null);
            AssertClose(f["edit.velocity"], velocity, "edit velocity");
            Flux3ConditionInput mismatched = new Flux3ConditionInput(f["inputs.context"], references, [(2, 2)]);
            Assert.Throws<ArgumentException>(() => transformer.Forward(backend, f["inputs.latent"], 2, 3, 0.7f, mismatched, null));
        }, flowMap: false);

    [Fact]
    public void FlowMap_NextSigmaTarget_MatchesComfy() =>
        Run((transformer, backend, f) =>
        {
            Flux3ConditionInput input = Flux3ConditionInput.TextOnly(f["inputs.context"]);
            using Tensor velocity = transformer.Forward(backend, f["inputs.latent"], 2, 3, 0.7f, input, null, targetSigma: 0.3f);
            AssertClose(f["flowmap.velocity"], velocity, "flow-map velocity");
            Assert.Throws<ArgumentException>(() => transformer.Forward(backend, f["inputs.latent"], 2, 3, 0.7f, input, null));
        }, flowMap: true);

    /// <summary>The F16 stream needs F16 activation kernels, which the CPU backend lacks, so both knobs on still runs the F32 stream.</summary>
    [Fact]
    public void F16Knobs_OnCpu_RunTheF32Stream() =>
        Run((transformer, backend, f) =>
        {
            Flux3ConditionInput input = Flux3ConditionInput.TextOnly(f["inputs.context"]);
            using (KnobProfile.Create("flux3-cpu-f16").With(EngineKnobs.DitF16, true).With(EngineKnobs.Flux3F16, true).Push())
            {
                using Flux3ConditionStates states = transformer.PrecomputeConditioning(backend, input);
                Assert.Equal(DType.F32, states.Text.DType);
            }
        }, flowMap: false);

    /// <summary>The same weights under the names diffusers' own conversion gives them, as in a <c>transformer/</c> folder.</summary>
    [Fact]
    public void FlowMap_DiffusersNames_MatchesComfy() =>
        Run((transformer, backend, f) =>
        {
            Flux3ConditionInput input = Flux3ConditionInput.TextOnly(f["inputs.context"]);
            using Tensor velocity = transformer.Forward(backend, f["inputs.latent"], 2, 3, 0.7f, input, null, targetSigma: 0.3f);
            AssertClose(f["flowmap.velocity"], velocity, "flow-map velocity from diffusers names");
        }, flowMap: true, diffusersNames: true);

    private static Dictionary<string, Tensor> ToDiffusersNames(Dictionary<string, Tensor> bfl, List<Tensor> owned)
    {
        using JsonDocument rules = JsonDocument.Parse(File.ReadAllText(Path.Combine(Path.GetDirectoryName(FixturePath)!, "flux3_bfl_rules.json")));
        Dictionary<string, Tensor> renamed = new Dictionary<string, Tensor>(StringComparer.Ordinal);
        foreach (JsonProperty name in rules.RootElement.GetProperty("diffusers").EnumerateObject())
        {
            // The rules cover the released depth; the tiny model has fewer blocks.
            if (!bfl.TryGetValue(name.Name.Replace("_norm.scale", "_norm.weight", StringComparison.Ordinal), out Tensor? value))
                continue;
            if (name.Name.StartsWith("final_layer.image.adaLN", StringComparison.Ordinal))
                owned.Add(value = CheckpointConvertUtils.SwapScaleShiftHalves(value));
            renamed[name.Value.GetString()!] = value;
        }
        Assert.Equal(bfl.Count, renamed.Count);
        Assert.True(Flux3CheckpointConverter.MatchesByKeys(renamed.Keys));
        return renamed;
    }

    private void Run(Action<Flux3Transformer, IBackend, IReadOnlyDictionary<string, Tensor>> body, bool flowMap, bool diffusersNames = false)
    {
        using SafeTensorsLoader loader = new SafeTensorsLoader();
        loader.Load(FixturePath);
        Dictionary<string, Tensor> all = loader.GetAllTensors();
        Dictionary<string, Tensor> raw = new Dictionary<string, Tensor>(StringComparer.Ordinal);
        foreach ((string key, Tensor value) in all)
        {
            if (!key.StartsWith("weights.", StringComparison.Ordinal))
                continue;
            string name = key["weights.".Length..];
            if (flowMap || !name.StartsWith("ref_time_in.", StringComparison.Ordinal))
                raw[name] = value;
        }
        Dictionary<string, Tensor> converted = Flux3CheckpointConverter.ConvertTransformer(raw);
        List<Tensor> owned = [.. converted.Where(entry => !raw.ContainsKey(entry.Key)).Select(entry => entry.Value)];
        if (diffusersNames)
        {
            converted = Flux3CheckpointConverter.ConvertTransformer(ToDiffusersNames(converted, owned));
            owned.Add(converted[Flux3KeyNames.FinalAdaLn + ".weight"]);
        }
        Flux3Config config = Flux3Config.FromWeights(converted) with { ContextInDim = Context };
        Assert.Equal(flowMap, config.FlowMap);
        using Flux3Transformer transformer = new Flux3Transformer(config);
        transformer.LoadWeights(converted);
        try
        {
            body(transformer, new CpuBackend(), all);
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }

    private void AssertClose(Tensor expected, Tensor actual, string what)
    {
        Assert.Equal(expected.Shape, actual.Shape);
        ReadOnlySpan<float> e = new ReadOnlySpan<float>((void*)expected.DataPointer, (int)expected.ElementCount);
        ReadOnlySpan<float> a = new ReadOnlySpan<float>((void*)actual.DataPointer, (int)actual.ElementCount);
        float worst = 0f;
        for (int i = 0; i < e.Length; i++) worst = MathF.Max(worst, MathF.Abs(e[i] - a[i]));
        output.WriteLine($"{what}: max |Δ| = {worst:E2}");
        Assert.True(worst <= Tolerance, $"{what}: max |Δ| = {worst}");
    }
}

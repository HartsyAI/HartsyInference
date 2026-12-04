using System.Reflection;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The engine's Qwen4 model on the CPU backend must match the same transformers fixtures as the reference, within the same
/// tolerance: every residual stream and the logits. The formula controls flip one formula on the engine path and must leave the
/// tolerance, so the comparison is shown to have power there too.</summary>
public sealed class Qwen4EngineParityTests
{
    private static readonly string Root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4");

    // Stated before the run: F32 on both sides; 1e-3 absolute on logits and streams, the same as the reference suite.
    private const float Tolerance = 1e-3f;

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void Logits_MatchTransformers(string fixture)
    {
        string dir = Path.Combine(Root, fixture);
        using IBackend backend = new CpuBackend();
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), backend);
        AssertClose("logits", ReadExpected(dir, "logits"), model.Logits(ReadIds(dir)));
    }

    [Theory]
    [InlineData("tiny")]
    [InlineData("tiny_ple")]
    [InlineData("tiny_sparse")]
    public void ResidualStreams_MatchTransformers_EveryLayer(string fixture)
    {
        string dir = Path.Combine(Root, fixture);
        int layers = ReadMeta(dir).GetProperty("num_layers").GetInt32();
        using IBackend backend = new CpuBackend();
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), backend);
        float[][] streams = model.Streams(ReadIds(dir));
        Assert.Equal(layers, streams.Length);
        for (int i = 0; i < layers; i++)
        {
            AssertClose($"layer_{i}", ReadExpected(dir, $"layer_{i}"), streams[i]);
        }
    }

    /// <summary>Negative control: a changed prompt moves the engine's logits far past the tolerance.</summary>
    [Fact]
    public void NegativeControl_ComparisonHasPower()
    {
        string dir = Path.Combine(Root, "tiny");
        int[] ids = ReadIds(dir);
        using IBackend backend = new CpuBackend();
        using Qwen4Model model = Qwen4Model.Load(Path.Combine(dir, "model"), backend);
        float[] want = ReadExpected(dir, "logits");
        int[] other = (int[])ids.Clone();
        other[^1] = (other[^1] + 17) % 250;
        float[] a = model.Logits(ids), b = model.Logits(other);
        float moved = 0;
        for (int i = 0; i < a.Length; i++) moved = MathF.Max(moved, MathF.Abs(a[i] - b[i]));
        Assert.True(moved > 10 * Tolerance, $"a changed prompt moved the logits only {moved}");
        float[] corrupted = (float[])want.Clone();
        corrupted[corrupted.Length / 2] += 0.05f;
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose("corrupted", corrupted, a));
    }

    /// <summary>Selection control: with the budget restored to dense, the engine's logits must leave the sparse fixture's tolerance.</summary>
    [Fact]
    public void NegativeControl_IndexerSelectionIsExercised()
    {
        string dir = Path.Combine(Root, "tiny_sparse");
        using IBackend backend = new CpuBackend();
        using Qwen4Model dense = Qwen4Model.Load(Path.Combine(dir, "model"), backend, c => c with { IndexerBudget = 4096 });
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose("dense attention", ReadExpected(dir, "logits"), dense.Logits(ReadIds(dir))));
    }

    /// <summary>Formula control: the sigmoid output gate must not be silently replaced by SiLU on the engine path.</summary>
    [Fact]
    public void NegativeControl_OutputGateFormulaIsExercised()
    {
        string dir = Path.Combine(Root, "tiny");
        using IBackend backend = new CpuBackend();
        using Qwen4Model flipped = Qwen4Model.Load(Path.Combine(dir, "model"), backend, c => c with { OutputGateSilu = true });
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose("flipped gate", ReadExpected(dir, "logits"), flipped.Logits(ReadIds(dir))));
    }

    /// <summary>Formula control: removing the n-gram embedding moves the PLE fixture's logits past the tolerance.</summary>
    [Fact]
    public void NegativeControl_PleBlockIsExercised()
    {
        string dir = Path.Combine(Root, "tiny_ple");
        using IBackend backend = new CpuBackend();
        using Qwen4Model withoutPle = Qwen4Model.Load(Path.Combine(dir, "model"), backend, c => c with { PleLayers = [] });
        Assert.ThrowsAny<Xunit.Sdk.XunitException>(() => AssertClose("without PLE", ReadExpected(dir, "logits"), withoutPle.Logits(ReadIds(dir))));
    }

    /// <summary>Empty rows: with a budget below the compress ratio no group is selected, so a query whose own token sits in no
    /// group or tail sees nothing. The engine must give the reference's result (contract §3: such a row is zero).</summary>
    [Fact]
    public void EmptyIndexerRows_MatchReference()
    {
        string dir = Path.Combine(Root, "tiny_sparse");
        int[] ids = ReadIds(dir);
        using IBackend backend = new CpuBackend();
        using Qwen4ReferenceModel reference = Qwen4ReferenceModel.Load(Path.Combine(dir, "model"), c => c with { IndexerBudget = 0 });
        using Qwen4Model engine = Qwen4Model.Load(Path.Combine(dir, "model"), backend, c => c with { IndexerBudget = 0 });
        AssertClose("empty rows", reference.Logits(ids), engine.Logits(ids));
    }

    /// <summary>A backend with no Qwen4 path is refused by name at load, before any backend op runs.</summary>
    [Fact]
    public void Load_RefusesNonCpuBackend()
    {
        IBackend other = DispatchProxy.Create<IBackend, NonCpuBackendStub>();
        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => Qwen4Model.Load(Path.Combine(Root, "tiny", "model"), other));
        Assert.Contains("CPU and CUDA backends only", ex.Message);
    }

    /// <summary>Any op call on this stand-in fails the test: the load-time refusal must not run a backend op. The device kind is the one
    /// property the refusal reads, so it answers Vulkan (not CUDA) and the refusal fires.</summary>
    public class NonCpuBackendStub : DispatchProxy
    {
        protected override object? Invoke(System.Reflection.MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod?.Name == "get_Device") return HartsyInference.Core.Backends.DeviceKind.Vulkan();
            throw new InvalidOperationException($"backend call {targetMethod?.Name} before the Qwen4 refusal");
        }
    }

    internal static int[] ReadIds(string dir) =>
        ReadMeta(dir).GetProperty("input_ids").EnumerateArray().Select(e => e.GetInt32()).ToArray();

    private static JsonElement ReadMeta(string dir)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(Path.Combine(dir, "meta.json")));
        return doc.RootElement.Clone();
    }

    internal static float[] ReadExpected(string dir, string name)
    {
        using SafeTensorFile expected = SafeTensorFile.Open(Path.Combine(dir, "expected.safetensors"));
        return expected.ReadF32(name, out _);
    }

    internal static void AssertClose(string what, float[] want, float[] got)
    {
        Assert.Equal(want.Length, got.Length);
        float worst = 0;
        int at = -1;
        for (int i = 0; i < got.Length; i++)
        {
            if (float.IsNaN(got[i])) { Assert.Fail($"{what}: NaN at {i}"); }
            float diff = MathF.Abs(want[i] - got[i]);
            if (diff > worst) { worst = diff; at = i; }
        }
        Assert.True(worst <= Tolerance, $"{what}: max |Δ| = {worst} at {at} (want {(at >= 0 ? want[at] : 0)}, got {(at >= 0 ? got[at] : 0)})");
    }
}

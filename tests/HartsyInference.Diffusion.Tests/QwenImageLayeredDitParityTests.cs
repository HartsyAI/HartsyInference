using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Qwen-Image-Layered's DiT against the upstream diffusers transformer, executed (<c>tools/qwen-image-layered-reference/make_tiny.py</c>,
/// fixtures in <c>Fixtures/QwenImageLayered</c>; <c>meta.json</c> pins the diffusers commit and says which shim is a re-implementation). A 4×6
/// packed grid, two cases: 2 layers (3 noisy frames plus the condition image, 24 tokens each; reference-grid count 3 equals the grid's
/// half-extent 3) and 5 layers (6 reference grids, so the layer-count term of the text start position decides, not the extent).
/// <para>Acceptance: the rope tables match the upstream table to 1e-6; the DiT's relative L2 ≤ 1e-5 and max absolute error ≤ 1e-4 on the kept
/// rows (the reviewer measured relative L2 2.9e-7 on the 2-layer case; the bounds leave headroom for backend-order differences without
/// admitting a wrong position). The weights are the fixture's BF16 tensors, read as the engine reads them.</para></summary>
public sealed class QwenImageLayeredDitParityTests
{
    private const int HPacked = 4;
    private const int WPacked = 6;
    private const int TxtLen = 7;
    private const double RelL2Tolerance = 1e-5;
    private const float MaxAbsTolerance = 1e-4f;

    private static string Dir => Path.Combine(AppContext.BaseDirectory, "Fixtures", "QwenImageLayered");

    private static Tensor Npy(string name) => MingImageFixture.Npy(name, Dir);

    /// <summary>The grids after the main frame, as the pipeline passes them: the layer frames, then the condition image.</summary>
    private static (int H, int W)[] RefGrids(int layers) => Enumerable.Repeat((HPacked, WPacked), layers + 1).ToArray();

    [Theory]
    [InlineData(2, "")]
    [InlineData(5, "_L5")]
    public void Layer3dRopeRows_MatchUpstreamFrequencies(int layers, string suffix)
    {
        (int H, int W)[] refGrids = RefGrids(layers);
        int textStart = QwenImagePosEmbed.Layer3dTextPositionStart(HPacked, WPacked, refGrids);
        // The 5-layer case pins the layer-count term: 6 reference grids against a half-extent of 3.
        Assert.Equal(layers == 5 ? 6 : 3, textStart);
        float[] positions = QwenImagePosEmbed.JointRows(HPacked, WPacked, TxtLen, textStart, ropeText: true, refGrids,
            imgTokenStart: 0, imgTokenCount: -1, layer3d: true);
        int tokens = positions.Length / QwenImagePosEmbed.NumAxes;
        RopeFrequencyPlan plan = RopeFrequencyPlan.Create(new RopeSpec { AxisDims = [16, 56, 56], Theta = 10000 });
        float[] cos = new float[tokens * plan.Pairs];
        float[] sin = new float[cos.Length];
        MultiAxisRopeTables.ComputePairs(plan, positions, tokens, RopeAngleOrder.MultiplyByInverse, cos, sin);

        Tensor vid = Npy($"rope_vid{suffix}.npy");   // [S, 64, 2] (real, imag)
        Tensor txt = Npy($"rope_txt{suffix}.npy");   // [TxtLen, 64, 2]
        Assert.Equal(new TensorShape((layers + 2) * HPacked * WPacked, 64, 2), vid.Shape);
        Assert.Equal(TxtLen + vid.Shape[0], tokens);

        ReadOnlySpan<float> vidSpan = vid.AsSpan<float>(), txtSpan = txt.AsSpan<float>();
        float worst = 0;
        for (int row = 0; row < tokens; row++)
        {
            ReadOnlySpan<float> reference = row < TxtLen ? txtSpan : vidSpan;
            int refRow = row < TxtLen ? row : row - TxtLen;
            for (int p = 0; p < plan.Pairs; p++)
            {
                float expectedCos = reference[(refRow * 64 + p) * 2];
                float expectedSin = reference[(refRow * 64 + p) * 2 + 1];
                worst = Math.Max(worst, Math.Max(MathF.Abs(cos[row * plan.Pairs + p] - expectedCos), MathF.Abs(sin[row * plan.Pairs + p] - expectedSin)));
            }
        }
        Assert.True(worst <= 1e-6f, $"worst rope table error {worst:E3}");
    }

    [Theory]
    [InlineData(2, "")]
    [InlineData(5, "_L5")]
    public void LayeredDit_MatchesUpstream_OnTheLayerFrames(int layers, string suffix)
    {
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Dir, "dit.safetensors"));
        Dictionary<string, Tensor> raw = new();
        foreach (string key in loader.Descriptors.Keys)
            raw[key] = loader.GetTensor(key);
        Dictionary<string, Tensor> weights = QwenImageCheckpointConverter.Convert(raw).Transformer;

        QwenImageConfig config = QwenImageConfig.Layered with { HiddenSize = 128, NumHeads = 1, Depth = 2, ContextDim = 48 };
        using QwenImageTransformer transformer = new(config);
        transformer.LoadWeights(weights);

        Tensor x = Npy($"dit_x{suffix}.npy");
        Tensor txt = Npy($"dit_txt{suffix}.npy");
        float t = Npy($"dit_t{suffix}.npy").AsSpan<float>()[0];
        Tensor expected = Npy($"dit_out{suffix}.npy");   // every token, as upstream returns them

        Tensor output = transformer.Forward(cpu, x, txt, t, HPacked, WPacked, RefGrids(layers));

        int keptRows = (layers + 1) * HPacked * WPacked;   // the pipeline's noise_pred[:, :latents.size(1)]
        Assert.Equal(new TensorShape(1, keptRows, 64), output.Shape);
        ReadOnlySpan<float> actual = output.AsSpan<float>();
        ReadOnlySpan<float> reference = expected.AsSpan<float>()[..(keptRows * 64)];
        float maxAbs = 0;
        double num = 0, den = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            float d = actual[i] - reference[i];
            maxAbs = Math.Max(maxAbs, MathF.Abs(d));
            num += (double)d * d;
            den += (double)reference[i] * reference[i];
        }
        double relL2 = Math.Sqrt(num / den);
        Assert.True(relL2 <= RelL2Tolerance && maxAbs <= MaxAbsTolerance, $"layers {layers}: relL2 {relL2:E3}, maxAbs {maxAbs:E3}");
    }

    [Fact]
    public void LayeredDit_RefusesAMissingConditionGrid()
    {
        using IBackend cpu = new CpuBackend();
        using QwenImageTransformer transformer = new(QwenImageConfig.Layered with { HiddenSize = 128, NumHeads = 1, Depth = 2, ContextDim = 48 });
        Tensor x = new(new TensorShape(1, HPacked * WPacked, 64), DType.F32);
        Tensor txt = new(new TensorShape(1, TxtLen, 48), DType.F32);
        Assert.Throws<HartsyInference.Core.Exceptions.HartsyInferenceException>(
            () => transformer.Forward(cpu, x, txt, 0.5f, HPacked, WPacked));
    }
}

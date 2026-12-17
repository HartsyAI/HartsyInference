using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary>One AuraFlow denoiser step against diffusers' <c>AuraFlowTransformer2DModel</c> on a random one-joint, one-single-block
/// model (BF16 weights, CPU F32 on both sides). It pins the two block norms where the engine used to differ: the AdaLN
/// LayerNorms' eps (diffusers' <c>FP32LayerNorm</c>, 1e-5) and the QK-norm, a non-affine LayerNorm rather than an RMSNorm.
/// With either one back as before, the step moves by about 1e-2. Fixture: <c>tools/parity/auraflow_tiny_denoiser_reference.py
/// --fixture</c> (diffusers 0.36.0).</summary>
public sealed class AuraFlowTinyStepParityTests
{
    private static readonly string Dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "auraflow_tiny");

    [Fact]
    public void OneStep_MatchesDiffusers()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Dir, "weights.safetensors"));
        AuraFlowConfig config = new()
        {
            HiddenSize = 64, NumHeads = 2, HeadDim = 32, NumDoubleBlocks = 1, NumSingleBlocks = 1, PatchSize = 2, InChannels = 4,
            OutChannels = 4, ContextDim = 32, CaptionProjectionDim = 64, PosEmbedMaxSize = 64, NumRegisterTokens = 8, MlpDim = 256,
        };
        AuraFlowTransformer model = new(config);
        model.LoadWeights(loader.GetAllTensors());
        using Tensor latent = Read("latent.f32", new TensorShape(1, 4, 16, 16));
        using Tensor conditioning = Read("conditioning.f32", new TensorShape(1, 12, 32));

        // diffusers takes sigma 0.6; the engine takes the scheduler's sigma * 1000.
        using Tensor output = model.Forward(new CpuBackend(), latent, 600f, conditioning);

        float[] expected = Load("out.f32");
        ReadOnlySpan<float> actual = output.AsReadOnlySpan<float>();
        Assert.Equal(expected.Length, actual.Length);
        double maxDiff = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(actual[i] - expected[i]));
        }
        Assert.True(maxDiff < 1e-5, $"max |engine - diffusers| = {maxDiff:E3}");
    }

    private static Tensor Read(string name, TensorShape shape)
    {
        float[] data = Load(name);
        Tensor tensor = new(shape, DType.F32);
        data.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static float[] Load(string name)
    {
        byte[] bytes = File.ReadAllBytes(Path.Combine(Dir, name));
        float[] data = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
        return data;
    }
}

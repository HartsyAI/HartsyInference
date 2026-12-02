using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Features;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>MOSS-Image's Qwen3.5 text encoder accepts an fp8-scaled file, whose linears stay FP8 through <c>QuantizedWeightPolicy</c>. They
/// are marked off the native fp8 GEMM like every other text encoder's; the tiny trunk here is the LLM tests' fixture with its projections
/// requantized to FP8.</summary>
public sealed class Qwen35TextEncoderNativeFp8Tests : IDisposable
{
    private static readonly string Fixtures = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Clef");

    private readonly string _folder = Directory.CreateTempSubdirectory("qwen35-fp8-").FullName;

    [Fact]
    public void LoadMarksTheFp8TrunkOffTheNativeFp8Gemm()
    {
        int packedCount = WriteFp8ScaledEncoder();

        using CpuBackend backend = new();
        using Qwen35TextEncoder encoder = Qwen35TextEncoder.Load(_folder, maxTokens: 16, "test", backend);

        Tensor[] fp8 = encoder.EnumerateWeights().Where(weight => weight.DType.IsFp8).ToArray();
        // The control: the projections reach the trunk as FP8, so without the mark they are what the native route takes.
        Assert.Equal(packedCount, fp8.Length);
        Assert.Contains(fp8, weight => weight.Fp8ScaleFactor != 1f);
        Assert.All(fp8, weight => Assert.True(weight.SkipNativeFp8Gemm, $"an FP8 weight of shape {weight.Shape} is not marked"));
        Assert.All(encoder.EnumerateWeights(), weight => Assert.True(weight.RetainHostCopy, $"a weight of shape {weight.Shape} is not marked"));
        Assert.All(fp8, weight => Assert.False(
            NativeFp8GemmGate.Takes(weight, DType.F32, DType.F32, (int)weight.Shape[0], (int)weight.Shape[1]),
            $"an FP8 weight of shape {weight.Shape} takes the native route"));
    }

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    /// <summary>Writes the tiny trunk as a component folder whose rank-2 <c>*_proj</c> weights are FP8 with a <c>.weight_scale</c>
    /// companion, as a ComfyUI fp8-scaled file stores them. Returns how many it packed.</summary>
    private int WriteFp8ScaledEncoder()
    {
        List<Tensor> owned = [];
        try
        {
            using SafeTensorsLoader loader = new();
            loader.Load(Path.Combine(Fixtures, "qwen35_tiny.safetensors"));
            Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal);
            int packedCount = 0;
            foreach (string name in loader.Descriptors.Keys)
            {
                Tensor tensor = loader.GetTensor(name);
                bool projection = name.Contains(".layers.", StringComparison.Ordinal) && name.EndsWith("_proj.weight", StringComparison.Ordinal)
                    && tensor.Shape.Rank == 2;
                if (!projection)
                {
                    tensors[name] = tensor;
                    continue;
                }
                // The quantizer scales its input in place, and the loader's tensors are a read-only map.
                Tensor wide = tensor.To(tensor.Device);
                owned.Add(wide);
                Tensor packed = CheckpointConvertUtils.QuantizeF32ToFp8Scaled(wide);
                owned.Add(packed);
                Tensor scale = new(new TensorShape(1), DType.F32);
                owned.Add(scale);
                scale.AsSpan<float>()[0] = packed.Fp8ScaleFactor;
                tensors[name] = packed;
                tensors[name[..^".weight".Length] + ".weight_scale"] = scale;
                packedCount++;
            }
            Assert.True(packedCount > 0, "the fixture has no projection to pack");
            SafeTensorsWriter.Save(Path.Combine(_folder, "model.safetensors"), tensors);
            File.Copy(Path.Combine(Fixtures, "qwen35_tiny_config.json"), Path.Combine(_folder, HfCheckpointDirectory.ConfigFileName));
            return packedCount;
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }
}

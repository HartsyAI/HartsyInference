using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The engine's CPU F32 forward of the released MovieRoll DiT on the saved inputs of the upstream comparison. The inputs are the seeded text
/// features and noise (inputs.safetensors); the output velocity is written as raw little-endian floats for the comparison script.
/// Environment: MOVIEROLL_DIT_PATH names the released file; MOVIEROLL_INPUTS names inputs.safetensors; MOVIEROLL_VELOCITY_OUT names the output file.
/// The forward runs over every block, with the per-frame timesteps of the first window of the distilled chain. Runs only on the CPU backend.</summary>
[Trait("Category", "Integration")]
public sealed class MovieRollEngineForwardRealTests(ITestOutputHelper output)
{
    [RealWeightsFact("MOVIEROLL_DIT_PATH", "MOVIEROLL_INPUTS")]
    public void EngineCpuF32Forward_OnTheUpstreamInputs_WritesTheVelocity()
    {
        string dit = Environment.GetEnvironmentVariable("MOVIEROLL_DIT_PATH")!;
        string inputsPath = Environment.GetEnvironmentVariable("MOVIEROLL_INPUTS")!;
        string outPath = Environment.GetEnvironmentVariable("MOVIEROLL_VELOCITY_OUT") ?? "engine_velocity.bin";
        HunyuanVideo15Config config = HunyuanVideo15Config.Full;

        using SafeTensorsLoader weights = new();
        weights.Load(dit);
        using SafeTensorsLoader inputs = new();
        inputs.Load(inputsPath);

        using CpuBackend backend = new();
        Dictionary<string, Tensor> converted = HunyuanVideo15CheckpointConverter.Convert(weights.GetAllTensors(), config.NumBlocks, config.HiddenSize);
        using HunyuanVideo15Dit dit15 = new(config);
        dit15.LoadWeights(converted);
        output.WriteLine($"loaded {converted.Count} converted tensors into the DiT on the CPU backend");

        Tensor qwen = inputs.GetTensor("qwen");
        Tensor byt5 = inputs.GetTensor("byt5");
        Tensor noise = inputs.GetTensor("noise");
        // Per-frame timesteps of the first window: upstream's scheduler gives [1000, 555.56, 769.23, 882.35, 952.38] for the frame step
        // indices [0, 4, 3, 2, 1]; the window (text) timestep is 1000.
        float[] frameTimesteps = [1000f, 555.56f, 769.23f, 882.35f, 952.38f];
        const float windowTimestep = 1000f;

        DateTime start = DateTime.UtcNow;
        using Tensor velocity = dit15.ForwardPerFrame(backend, noise, frameTimesteps, windowTimestep, qwen, byt5, conditioning: null);
        output.WriteLine($"forward {(DateTime.UtcNow - start).TotalSeconds:F1} s; velocity shape {velocity.Shape}");

        ReadOnlySpan<float> values = velocity.AsReadOnlySpan<float>();
        using (FileStream stream = File.Create(outPath))
        using (BinaryWriter writer = new(stream))
        {
            foreach (float v in values) writer.Write(v);
        }
        Assert.Equal(new TensorShape([1L, 32, 5, 17, 30]), velocity.Shape);
    }
}

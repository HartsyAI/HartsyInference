using System.Reflection;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Saves the engine's Ideogram 4.6 velocities on the released weights for <c>tests/python-reference/ideogram46_real_weights.py</c>, which
/// runs the reference transformer on the same inputs and prints the differences. Two cases at 512 x 512: text-to-image, and an edit with one
/// 512 x 512 reference. The text features and the reference tokens come from the engine's own encoders. Four lanes: the INT8 file and its
/// BF16 expansion, each with F32 and F16 blocks. Asserts only that the velocities are finite; the comparison is the script's.</summary>
[Trait("Category", "Integration")]
[Trait("Category", "GpuIntegration")]
public sealed class Ideogram46RealWeightsTests(ITestOutputHelper output)
{
    /// <summary>The two checkpoints, a raw 512 x 512 RGB image, and an existing folder for the results.</summary>
    private const string Int8 = "HARTSY_IDEOGRAM46_INT8", Bf16 = "HARTSY_IDEOGRAM46_BF16", ReferenceRgb = "HARTSY_IDEOGRAM46_RGB",
        Folder = "HARTSY_IDEOGRAM46_OUT";

    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;
    private const int Side = 512, Grid = Side / 16, ReferenceGrid = Side / 32;

    [RealWeightsFact(Int8, ReferenceRgb)]
    public void SaveInt8() => Save(Int8, "int8", saveInputs: true);

    /// <summary>Reads the inputs <see cref="SaveInt8"/> wrote.</summary>
    [RealWeightsFact(Bf16, ReferenceRgb)]
    public void SaveBf16() => Save(Bf16, "bf16", saveInputs: false);

    private void Save(string checkpoint, string weights, bool saveInputs)
    {
        string folder = Environment.GetEnvironmentVariable(Folder)!, inputs = Path.Combine(folder, "inputs.safetensors");
        foreach (bool f16 in new[] { false, true })
        {
            using IDisposable knobs = KnobProfile.Create("ideogram46-real").With(EngineKnobs.DitF16, f16)
                .With(EngineKnobs.ModelsRoot, Environment.GetEnvironmentVariable("HARTSYINFERENCE_MODELS")).Push();
            using CudaBackend backend = GpuDevices.OpenCuda();
            using IRecipePipeline recipe = new Ideogram4Recipe().Construct(new RecipeContext
            {
                CheckpointPath = Environment.GetEnvironmentVariable(checkpoint)!, Backend = backend,
            });
            if (saveInputs && !f16) WriteInputs(recipe, inputs);
            using SafeTensorsLoader saved = new();
            saved.Load(inputs);
            Ideogram4Transformer transformer = (Ideogram4Transformer)Field(recipe, "_conditional");
            Dictionary<string, Tensor> velocities = [];
            foreach (string name in new[] { "edit", "t2i" })
            {
                using Tensor features = saved.GetTensor($"{name}.features"), noise = saved.GetTensor($"{name}.noise"),
                    positions = saved.GetTensor($"{name}.positions"), indicator = saved.GetTensor($"{name}.indicator"), time = saved.GetTensor($"{name}.timestep");
                using Tensor? references = name == "edit" ? saved.GetTensor("edit.references") : null;
                Tensor velocity = transformer.Forward(backend, features, noise, time.AsReadOnlySpan<float>()[0], positions,
                    indicator.AsReadOnlySpan<int>().ToArray(), attentionMask: null, referenceTokens: references);
                velocities[$"{name}.velocity"] = velocity;
                float[] values = velocity.AsReadOnlySpan<float>().ToArray();
                int bad = values.Count(v => !float.IsFinite(v));
                output.WriteLine(FormattableString.Invariant(
                    $"{weights}, {(f16 ? "F16" : "F32")}, {name}: RMS {Math.Sqrt(values.Average(v => (double)v * v)):F4}, {bad} non-finite"));
                Assert.Equal(0, bad);
            }
            SafeTensorsWriter.Save(Path.Combine(folder, $"engine_{weights}_{(f16 ? "f16" : "f32")}.safetensors"), velocities);
            foreach (Tensor velocity in velocities.Values) velocity.Dispose();
        }
    }

    private static void WriteInputs(IRecipePipeline recipe, string path)
    {
        Dictionary<string, Tensor> inputs = [];
        Ideogram4Pipeline pipeline = (Ideogram4Pipeline)Field(recipe, "_pipeline");
        (int Rows, int Columns)[] grids = [(ReferenceGrid, ReferenceGrid)];
        Add("t2i", "A red fox standing in fresh snow at dawn, photograph.", [], tokens: null, timestep: 0.02f);
        using (Tensor image = ReadReference())
        {
            Tensor tokens = (Tensor)typeof(Ideogram4Pipeline).GetMethod("EncodeReferences", Private)!
                .Invoke(pipeline, [new List<Tensor> { image }, grids, ReferenceGrid * ReferenceGrid])!;
            Add("edit", "Change the fox to a white wolf. Keep everything else the same.", grids, tokens, timestep: 0.55f);
        }
        SafeTensorsWriter.Save(path, inputs);
        foreach (Tensor tensor in inputs.Values) tensor.Dispose();

        void Add(string name, string prompt, (int Rows, int Columns)[] layout, Tensor? tokens, float timestep)
        {
            // The trailing assistant turn is left in for the edit too: both sides get the same features, and only those are compared.
            WeightedTokenSequence sequence = (WeightedTokenSequence)recipe.GetType().GetMethod("EncodeWeighted", Private)!.Invoke(recipe, [prompt])!;
            Tensor features = pipeline.EncodeRegionText(sequence.Tokens);
            int text = (int)features.Shape[1], referenceTokens = tokens is null ? 0 : (int)tokens.Shape[1];
            int[] roles = Ideogram4SequenceLayout.BuildIndicator(text, referenceTokens, Grid * Grid);
            Tensor indicator = new(new TensorShape(roles.Length), DType.I32), time = new(new TensorShape(1), DType.F32);
            roles.CopyTo(indicator.AsSpan<int>());
            time.AsSpan<float>()[0] = timestep;
            inputs[$"{name}.features"] = features;
            inputs[$"{name}.noise"] = LongCatTestData.Random(new TensorShape(1, Grid * Grid, 128), name.Length, 1f);
            inputs[$"{name}.positions"] = Ideogram4SequenceLayout.BuildPositionIds(text, layout, Grid, Grid);
            inputs[$"{name}.indicator"] = indicator;
            inputs[$"{name}.timestep"] = time;
            if (tokens is not null) inputs[$"{name}.references"] = tokens;
        }
    }

    private static Tensor ReadReference()
    {
        byte[] rgb = File.ReadAllBytes(Environment.GetEnvironmentVariable(ReferenceRgb)!);
        Assert.Equal(Side * Side * 3, rgb.Length);
        Tensor image = new(new TensorShape(1, 3, Side, Side), DType.F32);
        Span<float> values = image.AsSpan<float>();
        for (int pixel = 0; pixel < Side * Side; pixel++)
        {
            for (int channel = 0; channel < 3; channel++) values[channel * Side * Side + pixel] = rgb[pixel * 3 + channel] / 127.5f - 1f;
        }
        return image;
    }

    private static object Field(object owner, string name) =>
        owner.GetType().GetField(name, Private)?.GetValue(owner) ?? throw new InvalidOperationException($"{owner.GetType().Name}.{name} is not set.");
}

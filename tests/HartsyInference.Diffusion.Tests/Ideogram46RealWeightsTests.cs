using System.Reflection;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Diffusion.Requests;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Saves the engine's Ideogram 4.6 velocities on the released weights for <c>tests/python-reference/ideogram46_real_weights.py</c>, which
/// runs the reference transformer on the same inputs and prints the differences. Three cases at 512 x 512: text-to-image, and edits with one and
/// with two 512 x 512 references. The text features and the reference tokens come from the engine's own encoders. Four lanes: the INT8 file and the
/// BF16 one, each with F32 and F16 blocks. The F16 lanes also make whole edits from the saved noise, without snapback. Asserts only that the
/// velocities are finite; the comparison is the script's.</summary>
[Trait("Category", "Integration")]
[Trait("Category", "GpuIntegration")]
public sealed class Ideogram46RealWeightsTests(ITestOutputHelper output)
{
    /// <summary>The two checkpoints, two raw square RGB images of one size (512 or 1024) in one file, and the folder for the results (a temporary one when unset).</summary>
    /// <remarks><see cref="Seed"/> is optional: with it the noise is the one a request with that seed starts from.</remarks>
    private const string Int8 = "HARTSY_IDEOGRAM46_INT8", Bf16 = "HARTSY_IDEOGRAM46_BF16", ReferenceRgb = "HARTSY_IDEOGRAM46_RGB",
        Folder = "HARTSY_IDEOGRAM46_OUT", Seed = "HARTSY_IDEOGRAM46_SEED";

    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;
    /// <summary>The side of both reference images and of the output, read off the RGB file's size.</summary>
    private static readonly int Side = Environment.GetEnvironmentVariable(ReferenceRgb) is { Length: > 0 } path && File.Exists(path)
        ? (int)Math.Round(Math.Sqrt(new FileInfo(path).Length / 6.0)) : 512;

    private static readonly int Grid = Side / 16, ReferenceGrid = Side / 32;

    [RealWeightsFact(Int8, ReferenceRgb)]
    public void SaveInt8() => Save(Int8, "int8", saveInputs: true);

    /// <summary>Reads the inputs <see cref="SaveInt8"/> wrote, or writes them when it has not run.</summary>
    [RealWeightsFact(Bf16, ReferenceRgb)]
    public void SaveBf16() => Save(Bf16, "bf16", saveInputs: false);

    private void Save(string checkpoint, string weights, bool saveInputs)
    {
        string folder = Environment.GetEnvironmentVariable(Folder) ?? Path.Combine(Path.GetTempPath(), "ideogram46-real-weights");
        Directory.CreateDirectory(folder);
        string inputs = Path.Combine(folder, "inputs.safetensors");
        output.WriteLine($"Results in {folder}");
        foreach (bool f16 in new[] { false, true })
        {
            using IDisposable knobs = KnobProfile.Create("ideogram46-real").With(EngineKnobs.DitF16, f16)
                .With(EngineKnobs.ModelsRoot, Environment.GetEnvironmentVariable("HARTSYINFERENCE_MODELS")).Push();
            using CudaBackend backend = GpuDevices.OpenCuda();
            using IRecipePipeline recipe = new Ideogram4Recipe().Construct(new RecipeContext
            {
                CheckpointPath = Environment.GetEnvironmentVariable(checkpoint)!, Backend = backend,
            });
            if ((saveInputs && !f16) || !File.Exists(inputs)) WriteInputs(recipe, inputs);
            using SafeTensorsLoader saved = new();
            saved.Load(inputs);
            Ideogram4Transformer transformer = (Ideogram4Transformer)Field(recipe, "_conditional");
            Dictionary<string, Tensor> velocities = [];
            foreach (string name in new[] { "two", "edit", "t2i" })
            {
                using Tensor features = saved.GetTensor($"{name}.features"), noise = saved.GetTensor($"{name}.noise"),
                    positions = saved.GetTensor($"{name}.positions"), indicator = saved.GetTensor($"{name}.indicator"), time = saved.GetTensor($"{name}.timestep");
                using Tensor? references = name == "t2i" ? null : saved.GetTensor($"{name}.references");
                Tensor velocity = transformer.Forward(backend, features, noise, time.AsReadOnlySpan<float>()[0], positions,
                    indicator.AsReadOnlySpan<int>().ToArray(), attentionMask: null, referenceTokens: references);
                velocities[$"{name}.velocity"] = velocity;
                float[] values = velocity.AsReadOnlySpan<float>().ToArray();
                int bad = values.Count(v => !float.IsFinite(v));
                output.WriteLine(FormattableString.Invariant(
                    $"{weights}, {(f16 ? "F16" : "F32")}, {name}: RMS {Math.Sqrt(values.Average(v => (double)v * v)):F4}, {bad} non-finite"));
                Assert.Equal(0, bad);
            }
            if (f16)
            {
                backend.FreeWeights(transformer.EnumerateWeights());
                SaveEdit("edit", [0]);
                if (weights == "int8") SaveEdit("two", [0, 1]);
            }
            SafeTensorsWriter.Save(Path.Combine(folder, $"engine_{weights}_{(f16 ? "f16" : "f32")}.safetensors"), velocities);
            foreach (Tensor velocity in velocities.Values) velocity.Dispose();

            void SaveEdit(string name, int[] images)
            {
                using Tensor tokens = saved.GetTensor($"{name}.tokens"), noise = saved.GetTensor($"{name}.noise");
                Tensor start = new(noise.Shape, DType.F32);   // The pipeline steps it in place and disposes it.
                noise.AsReadOnlySpan<float>().CopyTo(start.AsSpan<float>());
                Tensor[] references = [.. images.Select(ReadReference)];
                TextToImageRequest request = new() { Prompt = "", Width = Side, Height = Side, Steps = 12, CfgScale = 1f, Seed = 0, InitialNoise = start };
                (byte[] rgb, _, _, _) = ((Ideogram4Pipeline)Field(recipe, "_pipeline")).GenerateFromTokens(tokens.AsReadOnlySpan<int>().ToArray(), request, references: references);
                foreach (Tensor reference in references) reference.Dispose();
                Tensor image = new(new TensorShape(Side, Side, 3), DType.F32);
                Span<float> values = image.AsSpan<float>();
                for (int i = 0; i < rgb.Length; i++) values[i] = rgb[i];
                velocities[$"{name}.image"] = image;
            }
        }
    }

    private static void WriteInputs(IRecipePipeline recipe, string path)
    {
        Dictionary<string, Tensor> inputs = [];
        Ideogram4Pipeline pipeline = (Ideogram4Pipeline)Field(recipe, "_pipeline");
        Add("t2i", "A red fox standing in fresh snow at dawn, photograph.", [], tokens: null, timestep: 0.02f);
        using (Tensor first = ReadReference(0)) using (Tensor second = ReadReference(1))
        {
            AddEdit("edit", "Change the horse from brown to white. Keep everything else the same.", [first], timestep: 0.55f);
            AddEdit("two", "The astronaut on the horse from image 1 riding along the shore of the lake from image 2, as a photograph.", [first, second], timestep: 0.3f);
        }
        // Encoding a reference frees every device buffer, so features that were not read back by then would be zeros.
        foreach ((string name, Tensor tensor) in inputs.Where(input => input.Key.EndsWith(".features", StringComparison.Ordinal)))
            Assert.True(tensor.AsReadOnlySpan<float>().ToArray().Any(value => value != 0f), $"{name} is all zeros.");
        SafeTensorsWriter.Save(path, inputs);
        foreach (Tensor tensor in inputs.Values) tensor.Dispose();

        void AddEdit(string name, string prompt, List<Tensor> images, float timestep)
        {
            (int Rows, int Columns)[] grids = [.. images.Select(_ => (ReferenceGrid, ReferenceGrid))];
            Tensor tokens = (Tensor)typeof(Ideogram4Pipeline).GetMethod("EncodeReferences", Private)!
                .Invoke(pipeline, [images, grids, images.Count * ReferenceGrid * ReferenceGrid])!;
            Add(name, prompt, grids, tokens, timestep);
        }

        void Add(string name, string prompt, (int Rows, int Columns)[] layout, Tensor? tokens, float timestep)
        {
            int[] ids = ((WeightedTokenSequence)recipe.GetType().GetMethod("EncodeWeighted", Private)!.Invoke(recipe, [prompt])!).Tokens;
            if (tokens is not null) ids = ids[..^3];   // An edit has no assistant turn.
            Tensor features = pipeline.EncodeRegionText(ids), saved = new(new TensorShape(ids.Length), DType.I32);
            ids.CopyTo(saved.AsSpan<int>());
            _ = features.AsReadOnlySpan<float>()[0];   // Read back now: encoding the next case's references drops what is only on the device.
            inputs[$"{name}.tokens"] = saved;
            int text = (int)features.Shape[1], referenceTokens = tokens is null ? 0 : (int)tokens.Shape[1];
            int[] roles = Ideogram4SequenceLayout.BuildIndicator(text, referenceTokens, Grid * Grid);
            Tensor indicator = new(new TensorShape(roles.Length), DType.I32), time = new(new TensorShape(1), DType.F32);
            roles.CopyTo(indicator.AsSpan<int>());
            time.AsSpan<float>()[0] = timestep;
            inputs[$"{name}.features"] = features;
            inputs[$"{name}.noise"] = int.TryParse(Environment.GetEnvironmentVariable(Seed), out int seed)
                ? SeedGenerator.CreateNoise(new TensorShape(1, Grid * Grid, 128), seed) : LongCatTestData.Random(new TensorShape(1, Grid * Grid, 128), name.Length, 1f);
            inputs[$"{name}.positions"] = Ideogram4SequenceLayout.BuildPositionIds(text, layout, Grid, Grid);
            inputs[$"{name}.indicator"] = indicator;
            inputs[$"{name}.timestep"] = time;
            if (tokens is not null) inputs[$"{name}.references"] = tokens;
        }
    }

    private static Tensor ReadReference(int index)
    {
        byte[] rgb = File.ReadAllBytes(Environment.GetEnvironmentVariable(ReferenceRgb)!);
        Assert.Equal(2 * Side * Side * 3, rgb.Length);
        rgb = rgb[(index * Side * Side * 3)..];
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

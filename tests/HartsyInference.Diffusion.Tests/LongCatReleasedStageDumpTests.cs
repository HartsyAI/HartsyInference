using System.Buffers.Binary;
using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Pipelines.LongCat;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The engine's side of the released-weight per-stage comparison of LongCat-Video-Avatar 1.6 (the reference side and the comparison are
/// <c>tests/python-reference/longcat_avatar_stages/</c>). Loads a two-block cut of the released 1.6 INT8 DiT through the recipe's own loader on the
/// CPU, with loraA and loraB at step 0 of the 1.6 mix, runs the step-0 forward on the reference's saved inputs at both timesteps, with
/// <c>numerics.longcatBf16Residual</c> off and on, and writes every probe stage as <c>.npy</c>. Runs only when HARTSY_LONGCAT_STAGE_INPUTS names
/// <c>inputs/inputs.json</c> in a work folder that also holds <c>release-depth2/</c> (see the folder's README); it writes <c>engine-off/</c> and
/// <c>engine-on/</c> there. HARTSY_LONGCAT_STAGE_KNOBS picks the arms (default <c>off,on</c>); HARTSY_LONGCAT_STAGE_NO_LORA=1 leaves both LoRA gates closed.
/// About 8 min and 6 GB of host memory per arm.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class LongCatReleasedStageDumpTests(ITestOutputHelper output)
{
    private const int Frames = 5, Height = 46, Width = 80, TextRows = 512, ValidTokens = 64;

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_LONGCAT_STAGE_INPUTS")]
    public void TheEngineWritesEveryStageOfTheReleasedTwoBlockCut()
    {
        string work = Path.GetDirectoryName(Path.GetDirectoryName(Path.GetFullPath(Environment.GetEnvironmentVariable("HARTSY_LONGCAT_STAGE_INPUTS")!)))!;
        void Say(string text)
        {
            string line = $"{DateTime.Now:HH:mm:ss} engine {text}";
            output.WriteLine(line);
            File.AppendAllText(Path.Combine(work, "progress.log"), line + Environment.NewLine);
        }

        float[] latentValues = ReadNpy(Path.Combine(work, "inputs", "latent.npy"), 16 * Frames * Height * Width);
        float[] textValues = ReadNpy(Path.Combine(work, "inputs", "text.npy"), TextRows * 4096);
        float[] audioValues = ReadNpy(Path.Combine(work, "inputs", "audio.npy"), (1 + 4 * (Frames - 1)) * 5 * 5 * 1280);
        float[] mask = ReadNpy(Path.Combine(work, "inputs", "text_mask.npy"), TextRows);
        Assert.Equal(ValidTokens, mask.Count(static m => m == 1f));
        Assert.All(mask.Take(ValidTokens), static m => Assert.Equal(1f, m));
        string checkpoint = Path.Combine(work, "release-depth2", "base_model_int8");
        string arms = Environment.GetEnvironmentVariable("HARTSY_LONGCAT_STAGE_KNOBS") ?? "off,on";
        bool noLora = Environment.GetEnvironmentVariable("HARTSY_LONGCAT_STAGE_NO_LORA") == "1";

        foreach (string knob in arms.Split(','))
        {
            using IDisposable scope = KnobProfile.Create("longcat-stages-" + knob).With(EngineKnobs.LongcatBf16Residual, knob == "on").Push();
            Say($"knob {knob}: loading");
            List<IDisposable> loaders = [];
            using CpuBackend backend = new();
            // The side models are stand-ins nothing here calls; the DiT's text and audio inputs are the saved arrays.
            using LongCatRecipeStandIns standIns = new(captionChannels: 8, latentChannels: 16);
            try
            {
                LongCatParts parts = LongCatRecipeSupport.LoadParts(new RecipeContext
                {
                    CheckpointPath = checkpoint, Backend = backend, VariantHints = [LongCatAvatarVariants.Avatar16FamilyId],
                }, loaders, standIns.Sides, mixedLoras: LongCatRecipeSupport.Avatar16LoraFiles(checkpoint));
                Assert.Equal(2, parts.Dit.BlockCount);
                LongCatAvatarLoraSchedule mix = new(parts.DmdGate!, parts.OpsdGate!, LongCatAvatarVariants.Avatar16MixAlpha,
                    LongCatAvatarVariants.Avatar16MixSteps);
                using IDisposable? dmd = noLora ? null : mix.EnterDmd(0);
                using IDisposable? opsd = noLora ? null : mix.EnterOpsd(0);
                Say($"knob {knob}: loaded; LoRA gates entered {!noLora}, step-0 scales {mix.ScalesAt(0)}; residual knob {EngineKnobs.LongcatBf16Residual.Value}");
                foreach ((string tag, float timestep) in new[] { ("t1000", 1000f), ("t979p98", 979.98f) })
                {
                    string folder = Path.Combine(work, "engine-" + knob + (noLora ? "-nolora" : ""), tag);
                    Directory.CreateDirectory(folder);
                    int written = 0;
                    void Save(string name, Tensor tensor)
                    {
                        int[] shape = new int[tensor.Shape.Rank];
                        for (int i = 0; i < shape.Length; i++)
                            shape[i] = checked((int)tensor.Shape[i]);
                        File.WriteAllBytes(Path.Combine(folder, name + ".npy"), NpyFile.Float32(tensor.AsReadOnlySpan<float>(), shape));
                        written++;
                    }

                    parts.Dit.Probe = (stage, tensor) =>
                    {
                        // The rotated queries, keys and values and the RoPE tables have no counterpart in the reference dump.
                        if (stage.EndsWith(".q", StringComparison.Ordinal) || stage.EndsWith(".k", StringComparison.Ordinal)
                            || stage.EndsWith(".v", StringComparison.Ordinal) || stage.StartsWith("rope_", StringComparison.Ordinal))
                            return;
                        Save(stage, tensor);
                    };
                    LongCatConditioning conditioning = new(NumCondLatents: 1);
                    float[] timesteps = conditioning.FrameTimesteps(timestep, Frames);
                    using Tensor latent = From(new TensorShape([1L, 16, Frames, Height, Width]), latentValues);
                    using Tensor encoder = From(new TensorShape(TextRows, 4096), textValues);
                    using Tensor raw = From(new TensorShape(1 + 4 * (Frames - 1), 5 * 5 * 1280), audioValues);
                    using Tensor audio = parts.Dit.ProjectAudio(backend, raw, Frames);
                    Save("audio_proj", audio);
                    using Tensor velocity = parts.Dit.Forward(backend, latent, encoder, timesteps, in conditioning, ValidTokens, audio);
                    parts.Dit.Probe = null;
                    Assert.True(written > 30, $"only {written} stages were written");
                    Say($"knob {knob} {tag}: {written} stages written");
                }
            }
            finally
            {
                foreach (IDisposable loader in loaders)
                    loader.Dispose();
            }
        }
    }

    private static Tensor From(TensorShape shape, float[] values)
    {
        Tensor tensor = new(shape, DType.F32);
        values.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static float[] ReadNpy(string path, int count)
    {
        byte[] bytes = File.ReadAllBytes(path);
        int start = 10 + BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8));
        Assert.Contains("'<f4'", System.Text.Encoding.ASCII.GetString(bytes, 10, start - 10));
        Assert.Equal(count * 4, bytes.Length - start);
        return MemoryMarshal.Cast<byte, float>(bytes.AsSpan(start)).ToArray();
    }
}

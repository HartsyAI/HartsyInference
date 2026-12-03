using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The umT5 prompt states LongCat's recipes use (the engine's fp8-scaled Comfy side model, encoded keeping padded rows) against LongCat's
/// own umT5 as its reference computes them (<c>tests/python-reference/longcat_umt5/dump_umt5.py</c>: the release's text encoder in BF16, and
/// in F32 for the floor). Token ids must be equal; the states are reported as relative RMS over the valid rows and over all 512, and held only
/// to a gross bound. Runs on the CPU when HARTSY_LONGCAT_UMT5_REFERENCE names the dump's <c>prompts.json</c> and HARTSY_UMT5_FP8 the
/// <c>umt5_xxl_fp8_e4m3fn_scaled.safetensors</c> file. About 25 GB of host memory.</summary>
public sealed class LongCatUmt5ReferenceTests(ITestOutputHelper output)
{
    private const int Rows = 512, Width = 4096;

    /// <summary>A gross-error bound on the valid rows against the BF16 reference, set before the first run: fp8 weights are expected to
    /// differ by percents, not by tens of percents.</summary>
    private const double GrossBound = 0.25;

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_LONGCAT_UMT5_REFERENCE", "HARTSY_UMT5_FP8")]
    public void TheEnginesUmt5MatchesLongCatsOwnTokensAndIsReportedAgainstItsStates()
    {
        string dump = Path.GetDirectoryName(Path.GetFullPath(Environment.GetEnvironmentVariable("HARTSY_LONGCAT_UMT5_REFERENCE")!))!;
        using JsonDocument report = JsonDocument.Parse(File.ReadAllText(Path.Combine(dump, "prompts.json")));
        string[] prompts = report.RootElement.GetProperty("prompts").EnumerateArray().Select(static p => p.GetString()!).ToArray();
        string[] dtypes = report.RootElement.GetProperty("seconds").EnumerateObject().Select(static p => p.Name).ToArray();

        List<IDisposable> loaders = [];
        using CpuBackend backend = new();
        try
        {
            (T5TextEncoder umt5, T5Tokenizer tokenizer) = VideoRecipeUtils.LoadUmt5(Environment.GetEnvironmentVariable("HARTSY_UMT5_FP8")!, loaders);
            using T5TextEncoder ownedEncoder = umt5;
            using T5Tokenizer ownedTokenizer = tokenizer;
            for (int i = 0; i < prompts.Length; i++)
            {
                int[] tokens = tokenizer.Encode(prompts[i]);
                long[] referenceIds = ReadNpy<long>(Path.Combine(dump, $"ids_{i}.npy"), Rows, "'<i8'");
                Assert.Equal(referenceIds.Select(static id => (int)id).ToArray(), tokens);
                int valid = T5Tokenizer.CreateAttentionMask(tokens).Sum();

                Tensor[] states = VideoRecipeUtils.EncodeUmT5PromptBatchKeepingPadding(backend, umt5, Width, Rows, tokens);
                using Tensor engine = states[0];
                float[] values = engine.AsReadOnlySpan<float>().ToArray();
                foreach (string dtype in dtypes)
                {
                    float[] reference = ReadNpy<float>(Path.Combine(dump, $"states_{dtype}_{i}.npy"), Rows * Width, "'<f4'");
                    double validRms = RelativeRms(values, reference, valid * Width);
                    double allRms = RelativeRms(values, reference, Rows * Width);
                    output.WriteLine($"prompt {i} ({valid} tokens) vs reference {dtype}: valid rows relRMS {validRms:E3}, all 512 rows {allRms:E3}");
                    if (dtype == "bf16")
                        Assert.True(validRms < GrossBound, $"prompt {i}: {validRms:E3} against the BF16 reference");
                }
                if (dtypes.Contains("bf16") && dtypes.Contains("f32"))
                {
                    float[] bf16 = ReadNpy<float>(Path.Combine(dump, $"states_bf16_{i}.npy"), Rows * Width, "'<f4'");
                    float[] f32 = ReadNpy<float>(Path.Combine(dump, $"states_f32_{i}.npy"), Rows * Width, "'<f4'");
                    output.WriteLine($"prompt {i}: reference BF16 vs its F32, valid rows relRMS {RelativeRms(bf16, f32, valid * Width):E3}");
                }
            }
        }
        finally
        {
            foreach (IDisposable loader in loaders)
                loader.Dispose();
        }
    }

    private static double RelativeRms(float[] actual, float[] expected, int count)
    {
        double diff = 0, norm = 0;
        for (int i = 0; i < count; i++)
        {
            double d = (double)actual[i] - expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(diff / Math.Max(norm, double.Epsilon));
    }

    private static T[] ReadNpy<T>(string path, int count, string descriptor) where T : unmanaged
    {
        byte[] bytes = File.ReadAllBytes(path);
        int start = 10 + BinaryPrimitives.ReadUInt16LittleEndian(bytes.AsSpan(8));
        Assert.Contains(descriptor, System.Text.Encoding.ASCII.GetString(bytes, 10, start - 10));
        Assert.Equal(count * Marshal.SizeOf<T>(), bytes.Length - start);
        return MemoryMarshal.Cast<byte, T>(bytes.AsSpan(start)).ToArray();
    }
}

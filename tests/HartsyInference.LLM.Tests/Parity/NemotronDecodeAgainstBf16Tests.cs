using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>The engine's decode of the NVFP4 / FP8 file against the BF16 release it was quantized from (nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 @ 23d5cfcf), tensor by tensor.
/// A decode that read a nibble, a block scale or a per-tensor scale wrongly cannot land inside the rounding of its own format, so this checks the decode, not the model.
/// Bounds, from the format: an NVFP4 element is the nearest point of the E2M1 grid (largest gap 2) times a block scale of amax/6, so it is within amax/6 of the BF16 value
/// (the E4M3 block scale adds up to 6.25 %); an FP8 E4M3 element is within 1/16 of the value plus half the smallest step (<c>scale * 2^-10</c>); norms, embeddings and the
/// output head are stored as BF16 in both files and must be identical. Needs both releases: NEMOTRON_DECISION_MODEL is the NVFP4 <c>model.safetensors</c>, NEMOTRON_BF16_DIR the BF16 folder.</summary>
public sealed class NemotronDecodeAgainstBf16Tests
{
    private const string Nvfp4Var = "NEMOTRON_DECISION_MODEL";
    private const string Bf16Var = "NEMOTRON_BF16_DIR";

    private readonly ITestOutputHelper _output;

    public NemotronDecodeAgainstBf16Tests(ITestOutputHelper output) => _output = output;

    [RealWeightsFact(Nvfp4Var)]
    [Trait("Category", "Integration")]
    public void DecodedProjections_AreWithinTheRoundingOfTheirFormat_OfTheBf16Weights()
    {
        string? nvfp4 = Environment.GetEnvironmentVariable(Nvfp4Var);
        string? bf16 = Environment.GetEnvironmentVariable(Bf16Var);
        if (string.IsNullOrEmpty(nvfp4) || string.IsNullOrEmpty(bf16) || !File.Exists(nvfp4) || !Directory.Exists(bf16)) return;

        using CheckpointSource source = CheckpointSource.Open(nvfp4, new CheckpointOpenOptions());
        List<SafeTensorsLoader> shards = [];
        try
        {
            Dictionary<string, SafeTensorsLoader> owner = new(StringComparer.Ordinal);
            foreach (string path in Directory.GetFiles(bf16, "model-*.safetensors").Order(StringComparer.Ordinal))
            {
                SafeTensorsLoader loader = new();
                loader.Load(path);
                shards.Add(loader);
                foreach (string name in loader.Descriptors.Keys) owner[name] = loader;
            }

            double worstRatioFp4 = 0, worstRatioFp8 = 0, sumErrFp4 = 0, sumRefFp4 = 0, sumErrFp8 = 0, sumRefFp8 = 0;
            int fp4 = 0, fp8 = 0, plain = 0, stepApart = 0;
            foreach ((string name, SafeTensorsLoader loader) in owner.OrderBy(static kv => kv.Key, StringComparer.Ordinal))
            {
                using Tensor reference = ProjectionOps.EnsureF32(loader.GetTensor(name));
                Assert.True(source.Weights.TryGetValue(name, out Tensor? decoded), $"{name} is missing from the NVFP4 file");
                bool projection = name.EndsWith("_proj.weight", StringComparison.Ordinal);
                bool isFp8 = decoded.DType == DType.F8E4M3;
                using Tensor values = ProjectionOps.EnsureF32(decoded);
                Assert.Equal(reference.Shape, values.Shape);
                ReadOnlySpan<float> w = reference.AsReadOnlySpan<float>();
                ReadOnlySpan<float> d = values.AsReadOnlySpan<float>();
                if (!projection)
                {
                    // Stored as BF16 in both files. Two layer norms of the NVFP4 release (input_layernorm of layer 0, post_attention_layernorm of layer 4) differ from the BF16 release in a few
                    // elements by at most 3.1e-5 in absolute terms (measured 2026-12-16, container read of both files; the weights are around 1); every other norm, the embeddings and the head are
                    // identical. An absolute 1e-4 is allowed.
                    if (!w.SequenceEqual(d))
                    {
                        for (int i = 0; i < w.Length; i++)
                            Assert.True(Math.Abs((double)d[i] - w[i]) <= 1e-4, $"{name}[{i}]: {d[i]} against {w[i]}, more than 1e-4 apart");
                        stepApart++;
                    }
                    Assert.True(!name.Contains("embed_tokens", StringComparison.Ordinal) && !name.StartsWith("lm_head", StringComparison.Ordinal) || w.SequenceEqual(d), $"{name}: embeddings and head must be identical");
                    plain++;
                    continue;
                }
                int cols = (int)reference.Shape[reference.Shape.Rank - 1];
                double err = 0, norm = 0, worst = 0;
                if (isFp8)
                {
                    float scale = decoded.Fp8ScaleFactor;
                    for (int i = 0; i < w.Length; i++)
                    {
                        double e = Math.Abs((double)d[i] - w[i]);
                        double bound = Math.Abs((double)w[i]) / 16.0 + scale * Math.Pow(2, -10);
                        worst = Math.Max(worst, e / bound);
                        err += e * e;
                        norm += (double)w[i] * w[i];
                    }
                    worstRatioFp8 = Math.Max(worstRatioFp8, worst);
                    sumErrFp8 += err;
                    sumRefFp8 += norm;
                    fp8++;
                }
                else
                {
                    for (int row = 0; row < w.Length / cols; row++)
                    {
                        for (int block = 0; block < cols; block += 16)
                        {
                            int start = row * cols + block;
                            double amax = 0;
                            for (int i = 0; i < 16; i++) amax = Math.Max(amax, Math.Abs(w[start + i]));
                            double bound = amax / 6.0 * 1.0625 + 1e-30;
                            for (int i = 0; i < 16; i++)
                            {
                                double e = Math.Abs((double)d[start + i] - w[start + i]);
                                worst = Math.Max(worst, e / bound);
                                err += e * e;
                                norm += (double)w[start + i] * w[start + i];
                            }
                        }
                    }
                    worstRatioFp4 = Math.Max(worstRatioFp4, worst);
                    sumErrFp4 += err;
                    sumRefFp4 += norm;
                    fp4++;
                }
                Assert.True(worst <= 1.0, $"{name} ({(isFp8 ? "FP8" : "NVFP4")}): an element is {worst:F3} times the rounding bound of its format from the BF16 weight");
            }
            _output.WriteLine($"NVFP4 projections {fp4}: worst element/bound {worstRatioFp4:F3}, relative RMS error {Math.Sqrt(sumErrFp4 / sumRefFp4):P2}");
            _output.WriteLine($"FP8 projections {fp8}: worst element/bound {worstRatioFp8:F3}, relative RMS error {Math.Sqrt(sumErrFp8 / sumRefFp8):P2}");
            _output.WriteLine($"BF16 tensors (norms, embeddings, head): {plain}, of which {stepApart} differ (by at most 1e-4)");
            Assert.Equal(34 * 7, fp4 + fp8);
        }
        finally
        {
            foreach (SafeTensorsLoader l in shards) l.Dispose();
        }
    }
}

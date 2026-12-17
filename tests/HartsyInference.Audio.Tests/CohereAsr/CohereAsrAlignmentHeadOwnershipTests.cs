using HartsyInference.Audio.Models.CohereAsr;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.CohereAsr;

/// <summary>The alignment heads own every weight they hand to the backend, so unloading the model frees the device copies instead of leaving them to the GC.</summary>
public sealed class CohereAsrAlignmentHeadOwnershipTests
{
    [Fact]
    public void EveryWeightTheHeadsHandToTheBackend_IsOwnedByTheHead_IncludingTheCtcWeightView()
    {
        CohereAsrConfig config = CohereAsrConfig.FromFolder(Path.Combine(AppContext.BaseDirectory, "Fixtures", "CohereAsr", "tiny"));
        Dictionary<string, Tensor> weights = [];
        void Add(string key, params long[] shape) => weights[key] = new Tensor(new TensorShape(shape), DType.BF16);
        string ctc = $"aux_ctc.heads.{config.WordTimestampLayer}.net.1";
        const string head = "aux_ctc.boundary_head";
        int width = config.BoundaryDim;
        Add($"{ctc}.weight", config.AlignmentVocabSize, config.EncoderDim, 1);
        Add($"{ctc}.bias", config.AlignmentVocabSize);
        Add($"{head}.enc_proj.weight", width, config.EncoderDim);
        Add($"{head}.enc_proj.bias", width);
        Add($"{head}.sub", config.SubsamplingFactor, width);
        Add($"{head}.mel_proj.weight", width, config.MelBins, 5);
        Add($"{head}.mel_proj.bias", width);
        for (int i = 0; i < config.BoundaryDilations.Count; i++)
        {
            Add($"{head}.blocks.{i}.norm.weight", width);
            Add($"{head}.blocks.{i}.norm.bias", width);
            Add($"{head}.blocks.{i}.conv.weight", width, width, config.BoundaryKernel);
            Add($"{head}.blocks.{i}.conv.bias", width);
            Add($"{head}.blocks.{i}.pw.weight", width, width, 1);
            Add($"{head}.blocks.{i}.pw.bias", width);
        }
        Add($"{head}.out.weight", 2, width, 1);
        Add($"{head}.out.bias", 2);

        try
        {
            using CohereAsrAlignmentHead heads = new(config, weights);
            List<Tensor> handed = [.. heads.EnumerateWeights()];
            Assert.Equal(6 + 6 * config.BoundaryDilations.Count + 2, handed.Count);
            Assert.All(handed, tensor => Assert.True(heads.Owns(tensor)));
        }
        finally
        {
            foreach (Tensor tensor in weights.Values)
            {
                tensor.Dispose();
            }
        }
    }
}

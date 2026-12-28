using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Tests.Generation;

/// <summary>Reject malformed tokenizer metadata before tensor-parallel weight preparation.</summary>
public sealed class TensorParallelTokenizerTests
{
    [Theory]
    [InlineData(false, "tokenizer.ggml.tokens")]
    [InlineData(true, "tokenizer.ggml.scores")]
    public void InvalidTokenizerPrecedesWideningAndFusedProjectionSplit(bool includeTokens, string missingKey)
    {
        string path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");
        try
        {
            // The fused QKV has only Q's 32 rows. Entering weight preparation would widen the
            // Q4_1 block and then fail slicing K, hiding the tokenizer error.
            using (Tensor qkv = new(new TensorShape(32, 32), DType.Q4_1))
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", "phi3");
                writer.SetMetadata("phi3.block_count", 1u);
                writer.SetMetadata("phi3.embedding_length", 32u);
                writer.SetMetadata("phi3.attention.head_count", 2u);
                writer.SetMetadata("phi3.feed_forward_length", 64u);
                writer.SetMetadata("tokenizer.ggml.model", "llama");
                if (includeTokens) writer.SetMetadata("tokenizer.ggml.tokens", new[] { "<unk>", "a" });
                writer.AddTensor("blk.0.attn_qkv.weight", qkv);
                writer.Flush();
            }

            NotSupportedException error = Assert.Throws<NotSupportedException>(() => GgufLanguageModel.LoadForTensorParallel(path));
            Assert.Contains(missingKey, error.Message);
            using FileStream reopened = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
            Assert.True(reopened.Length > 0);
        }
        finally
        {
            File.Delete(path);
        }
    }
}

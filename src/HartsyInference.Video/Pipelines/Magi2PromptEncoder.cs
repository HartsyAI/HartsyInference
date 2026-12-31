using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Video.Pipelines;

/// <summary>Text-only conditioning from the Qwen3.5-27B decoder. Keeps the prompt and closing chat tokens.</summary>
public static class Magi2PromptEncoder
{
    private const string Prefix = "<|im_start|>user\n以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n" +
        "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n请结合参考素材理解后面的 User Prompt。\n\nUser Prompt:";

    /// <summary>Returns owned F32 feature rows rounded to BF16 as in the text encoder.</summary>
    public static Tensor Encode(IBackend backend, Qwen35Model model, string prompt)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(prompt);
        if (model.NumLayers != 64 || model.DModel != 5120)
            throw new ArgumentException("Expected Qwen3.5-27B.", nameof(model));
        ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(model.Metadata);
        int[] content = tokenizer.EncodeOrdinary(prompt);
        if (content.Length > 16384)
            throw new ArgumentException("MAGI-2 allows up to 16384 prompt tokens.", nameof(prompt));
        int[] prefix = [.. tokenizer.Encode(Prefix, true), .. tokenizer.EncodeOrdinary("\n")];
        int[] ids = [.. prefix, .. content, .. tokenizer.Encode("<|im_end|>\n", true)];
        using Tensor features = model.EncodeThroughLayer(backend, ids, 61);
        using Tensor flat = features.Reshape(new TensorShape(ids.Length, model.DModel));
        using Tensor tail = flat.SliceRows(prefix.Length, ids.Length - prefix.Length);
        using Tensor rounded = new(tail.Shape, DType.BF16);
        backend.CastToBf16(rounded, tail);
        backend.OffloadActivation(rounded);
        return rounded.CastTo(DType.F32);
    }
}

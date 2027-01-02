using HartsyInference.Core.Backends;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Models.Lfm3;
using HartsyInference.LLM.Models.Spark;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Ssm;

/// <summary>Loads a GGUF recurrent (SSM) decoder — mamba/mamba2/rwkv6/rwkv7 — into a ready-to-run <see cref="ISsmModel"/> plus the tokenizer + chat template <see cref="GgufLanguageModel"/> builds for the transformer family; these architectures have no <c>attention.head_count</c> notion (llama.cpp GGUFs store it as 0), so they must never go through <see cref="GgufConfigFactory"/>/<see cref="GenericTransformer"/>, which derives head_dim = hidden/heads and divides by zero. Use <see cref="IsSsmArchitecture"/> to route instead of <see cref="GgufLanguageModel.Load"/>.</summary>
public sealed class SsmLanguageModel : IDisposable
{
    private int _disposed;

    public ISsmModel Model { get; }
    public string Architecture { get; }
    public ILlmTokenizer Tokenizer { get; }
    public IChatTemplate Template { get; }

    private SsmLanguageModel(ISsmModel model, string architecture, ILlmTokenizer tokenizer, IChatTemplate template)
    {
        Model = model; Architecture = architecture; Tokenizer = tokenizer; Template = template;
    }

    /// <summary>True for the <c>general.architecture</c> values this loader (not <see cref="GgufLanguageModel"/>) handles.</summary>
    public static bool IsSsmArchitecture(string architecture) => GgufLanguageModel.SsmArchitectures.Contains(architecture);

    /// <summary>The <c>general.architecture</c> value of the Qwen4 trunk; the one SSM architecture that layer-splits.</summary>
    public const string Qwen4GgufArchitecture = "qwen4exp";

    /// <summary>True for the SSM architectures whose trunk splits its layers across devices (<see cref="Qwen4GgufArchitecture"/>); the others stay single-device.</summary>
    public static bool SupportsLayerSplit(string architecture) => architecture == Qwen4GgufArchitecture;

    /// <summary>Loads the GGUF at <paramref name="path"/>, whose <c>general.architecture</c> is <paramref name="architecture"/> (caller already knows this from a cheap metadata peek — see <see cref="IsSsmArchitecture"/>).</summary>
    /// <param name="dequantizeToF32">For the Qwen3.5 family: expand the quantized weights to F32 at load (a backend without a quantized multiply).</param>
    /// <param name="backend">The backend a <c>qwen4exp</c> trunk runs on (CPU or CUDA); the other architectures ignore it.</param>
    public static SsmLanguageModel Load(string path, string architecture, bool dequantizeToF32 = false, IBackend? backend = null) =>
        Load(path, architecture, dequantizeToF32, backend, packedGather: false);

    /// <summary>Use on-demand embedding rows when the placement has excluded the graph table.</summary>
    internal static SsmLanguageModel Load(string path, string architecture, bool dequantizeToF32, IBackend? backend, bool packedGather)
    {
        if (architecture == Qwen4GgufArchitecture) return LoadQwen4Gguf(path, backend ?? throw new ArgumentNullException(nameof(backend), "The qwen4exp route needs a backend."));
        ISsmModel model = architecture switch
        {
            "mamba2" => Mamba2Model.Load(path),
            "mamba" => MambaModel.Load(path),
            "rwkv7" => Rwkv7Model.Load(path),
            "rwkv6" or "rwkv" => RwkvModel.Load(path),
            "qwen35" or "qwen35moe" or "sensenova_loop" => Qwen35Model.Load(path, Qwen35Model.MaxAttnSeqLen, dequantizeToF32,
                backend?.Capabilities.QuantizedTypes, packedGather),
            _ => throw new NotSupportedException($"'{architecture}' is not a supported SSM architecture."),
        };
        try
        {
            ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(model.Metadata);
            IChatTemplate template = GgufLanguageModel.BuildTemplate(model.Metadata, tokenizer);
            return new SsmLanguageModel(model, architecture, tokenizer, template);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>The Qwen4 trunk from a <c>qwen4exp</c> GGUF on one backend. Its tokenizer is the GGUF's embedded BPE and its template the Qwen4 chat encoder, as the Hugging Face route uses.</summary>
    private static SsmLanguageModel LoadQwen4Gguf(string path, IBackend backend) =>
        FinishQwen4(Qwen4SsmModel.Load(path, backend));

    /// <summary>The Qwen4 trunk from a <c>qwen4exp</c> GGUF on one backend with <paramref name="options"/>: with <see cref="Qwen4LoadOptions.ResidentWeights"/> and
    /// <see cref="Qwen4LoadOptions.PreloadExperts"/> every weight, routed experts included, is uploaded during the load, so the MoE layers can run device-routed.</summary>
    /// <exception cref="NotSupportedException">The weights exceed the device's budget; nothing is left on the device.</exception>
    public static SsmLanguageModel LoadQwen4Gguf(string path, IBackend backend, Qwen4LoadOptions options) =>
        FinishQwen4(Qwen4SsmModel.Load(path, backend, options));

    /// <summary>The Qwen4 trunk from a <c>qwen4exp</c> GGUF across the stages of <paramref name="placement"/>: each stage's decoder layers run on its backend and the
    /// last stage runs lm_head. The engine plans the split (layer ranges, backends) and passes it here; a split needs <see cref="Qwen4LoadOptions.ResidentWeights"/>.
    /// The chat pipeline drives the last stage's backend.</summary>
    /// <exception cref="ArgumentException">The placement does not tile the checkpoint's layers.</exception>
    /// <exception cref="NotSupportedException">A stage has no Qwen4 path, a split is not resident, or a stage's weights exceed its device budget.</exception>
    public static SsmLanguageModel LoadQwen4Gguf(string path, LlmPlacement placement, Qwen4LoadOptions options) =>
        FinishQwen4(Qwen4SsmModel.Load(path, placement, options));

    private static SsmLanguageModel FinishQwen4(Qwen4SsmModel model)
    {
        try
        {
            ILlmTokenizer tokenizer = GgufLanguageModel.BuildTokenizer(model.Metadata);
            IChatTemplate template = new ChatTemplateEncoderAdapter(new Qwen4ConversationEncoder());
            return new SsmLanguageModel(model, Qwen4GgufArchitecture, tokenizer, template);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>True for the Hugging Face <c>model_type</c> values <see cref="LoadHuggingFace"/> loads.</summary>

    public static bool IsHuggingFaceFamily(string modelType) => modelType is Lfm3Config.ModelType or SparkConfig.ModelType;

    /// <summary>Loads a Hugging Face directory of a family that carries its own state: the decoder plus a tokenizer from <c>tokenizer.json</c> and the template from <c>chat_template.jinja</c>.</summary>
    /// <param name="maxSequenceLength">Longest sequence (prompt plus generation) the model accepts.</param>
    /// <exception cref="NotSupportedException"><paramref name="modelType"/> is not one <see cref="IsHuggingFaceFamily"/> accepts.</exception>
    public static SsmLanguageModel LoadHuggingFace(string directory, string modelType, int maxSequenceLength)
    {
        (ISsmModel model, string bos, string eos, int bosId, int eosId) = modelType switch
        {
            Lfm3Config.ModelType => LoadLfm3(directory, maxSequenceLength),
            SparkConfig.ModelType => LoadSpark(directory, maxSequenceLength),
            _ => throw new NotSupportedException($"'{modelType}' is not a Hugging Face family this loader handles."),
        };
        try
        {
            (ILlmTokenizer tokenizer, IChatTemplate template) = HfChatAssets.Load(directory, [eosId], bos, eos);
            if (tokenizer.BosId != bosId || tokenizer.EosId != eosId)
            {
                throw new InvalidDataException(
                    $"tokenizer.json maps {bos} to {tokenizer.BosId} and {eos} to {tokenizer.EosId}; config.json says {bosId} and {eosId}.");
            }
            return new SsmLanguageModel(model, modelType, tokenizer, template);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    private static (ISsmModel, string, string, int, int) LoadLfm3(string directory, int maxSequenceLength)
    {
        Lfm3Model model = Lfm3Model.Load(directory, maxSequenceLength);
        return (model, "<|startoftext|>", "<|im_end|>", model.Config.BosTokenId, model.Config.EosTokenId);
    }

    private static (ISsmModel, string, string, int, int) LoadSpark(string directory, int maxSequenceLength)
    {
        SparkModel model = SparkModel.Load(directory, maxSequenceLength);
        return (model, "<｜start▁of▁sentence｜>", "<｜end▁of▁sentence｜>", model.Config.BosTokenId, model.Config.EosTokenId);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        Model.Dispose();
    }
}

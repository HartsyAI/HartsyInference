using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Features;

/// <summary>The LoRA of Ideogram 4.6's magic prompt, read from either release and split over the two halves of Qwen3-VL it changes: the text model and
/// the vision tower that reads an edit's reference images.</summary>
/// <remarks>Ideogram's own release is a PEFT folder (<c>adapter_config.json</c>, <c>adapter_model.safetensors</c>, F32). ComfyUI's is one BF16 file with
/// the same factors under <c>text_encoders.transformer.</c> and an alpha beside each pair. Neither has a factor for <c>lm_head</c>: Ideogram ships
/// that weight whole because its text encoder comes without one, and the ComfyUI encoder this engine uses has its own.</remarks>
internal sealed class Ideogram46MagicPromptLora : IDisposable
{
    private const string ComfyRoot = "text_encoders.transformer.", PeftText = "model.language_model.", PeftVision = "model.visual.";
    private const string Down = ".lora_A.weight", Up = ".lora_B.weight", Alpha = ".alpha";

    private Ideogram46MagicPromptLora() { }

    /// <summary>The text model's deltas by weight name (<c>layers.0.mlp.up_proj.weight</c>).</summary>
    public Dictionary<string, LowRankAdjunctTerm> Text { get; } = new(StringComparer.Ordinal);

    /// <summary>The vision tower's deltas by weight name (<c>blocks.0.attn.qkv.weight</c>).</summary>
    public Dictionary<string, LowRankAdjunctTerm> Vision { get; } = new(StringComparer.Ordinal);

    /// <summary>Reads the LoRA in <paramref name="folder"/>: the PEFT pair when it is there, else the folder's one safetensors file.</summary>
    /// <exception cref="FileNotFoundException">The folder holds neither.</exception>
    /// <exception cref="InvalidDataException">A tensor of the file is not a factor of a weight the model has, or a factor lacks its partner.</exception>
    public static Ideogram46MagicPromptLora Open(string folder)
    {
        Ideogram46MagicPromptLora lora = new();
        try
        {
            if (File.Exists(Path.Combine(folder, DuoIntentAdapterFile.WeightsFileName)))
            {
                lora.ReadPeft(folder);
                return lora;
            }
            string[] files = Directory.GetFiles(folder, "*.safetensors");
            if (files.Length != 1)
            {
                throw new FileNotFoundException((files.Length == 0 ? $"'{folder}' has no LoRA for the magic prompt." : $"'{folder}' has {files.Length} safetensors files; the magic prompt cannot tell which is its LoRA.")
                    + $" Put {DuoIntentAdapterFile.ConfigFileName} and {DuoIntentAdapterFile.WeightsFileName} there, or ComfyUI's one LoRA file, beside system_prompts.json.");
            }
            lora.ReadComfy(files[0]);
            return lora;
        }
        catch
        {
            lora.Dispose();
            throw;
        }
    }

    /// <summary>Releases the factors.</summary>
    public void Dispose()
    {
        foreach (LowRankAdjunctTerm term in Text.Values.Concat(Vision.Values))
        {
            term.Down.Dispose();
            term.Up?.Dispose();
        }
    }

    private void ReadPeft(string folder)
    {
        using DuoIntentAdapterFile adapter = DuoIntentAdapterFile.Open(folder);
        foreach (string module in adapter.Projections.Keys) _ = Target(module, PeftText, PeftVision);
        if (adapter.TrainableTokenIds.Count > 0) throw new InvalidDataException($"'{folder}' replaces token rows, which the magic prompt's LoRA does not.");
        foreach ((string module, (Tensor a, Tensor b)) in adapter.Projections) Add(module, PeftText, PeftVision, a, b, adapter.Scale);
        adapter.ReleaseOwnership();
        adapter.TokenRows.Dispose();
    }

    private void ReadComfy(string path)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(path);
        int factors = 0;
        foreach (string key in loader.Descriptors.Keys.Where(k => k.EndsWith(Down, StringComparison.Ordinal)))
        {
            string stem = key[..^Down.Length];
            if (!stem.StartsWith(ComfyRoot, StringComparison.Ordinal) || !loader.Descriptors.ContainsKey(stem + Up))
                throw new InvalidDataException($"{Path.GetFileName(path)}: '{key}' is not a text encoder LoRA factor with its '{Up}' partner.");
            Tensor mapped = loader.GetTensor(key);
            float scale = 1f;
            if (loader.Descriptors.ContainsKey(stem + Alpha))
            {
                factors++;
                using Tensor alpha = loader.GetTensor(stem + Alpha).CastTo(DType.F32);
                scale = alpha.AsReadOnlySpan<float>()[0] / mapped.Shape[0];
            }
            _ = Target(stem[ComfyRoot.Length..], "model.", "visual.");
            // The factors outlive the file's mapping. They stay as stored: BF16 is half of what the F32 release takes on the card.
            Tensor down = mapped.To(mapped.Device);
            Tensor up;
            try
            {
                up = loader.GetTensor(stem + Up).To(mapped.Device);
            }
            catch
            {
                down.Dispose();
                throw;
            }
            Add(stem[ComfyRoot.Length..], "model.", "visual.", down, up, scale);
            factors += 2;
        }
        if (factors == 0 || factors != loader.Descriptors.Count)
            throw new InvalidDataException($"{Path.GetFileName(path)} holds {loader.Descriptors.Count} tensors, of which {factors} are LoRA factors of the text encoder.");
    }

    private void Add(string module, string textRoot, string visionRoot, Tensor down, Tensor up, float scale)
    {
        (Dictionary<string, LowRankAdjunctTerm> half, string weight) = Target(module, textRoot, visionRoot);
        half[weight] = new LowRankAdjunctTerm { Down = down, Up = up, Scale = scale };
    }

    private (Dictionary<string, LowRankAdjunctTerm> Half, string Weight) Target(string module, string textRoot, string visionRoot) =>
        module.StartsWith(visionRoot, StringComparison.Ordinal) ? (Vision, module[visionRoot.Length..] + ".weight")
        : module.StartsWith(textRoot + "layers.", StringComparison.Ordinal) ? (Text, module[textRoot.Length..] + ".weight")
        : throw new InvalidDataException($"The magic prompt's LoRA targets '{module}', which is in neither the text model nor the vision tower.");
}

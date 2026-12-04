using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ModelAssets.Duo;

/// <summary>Duo's Intent adapter folder (<c>intent_adapter/</c>): a PEFT LoRA on the Qwen3-VL text model plus PEFT trainable-token rows, read
/// into owned F32 tensors.</summary>
/// <remarks>
/// <para>Upstream loads it with <c>PeftModel.from_pretrained(..., autocast_adapter_dtype=True)</c> over a BF16 base (inclusionAI/Duo
/// <c>duo/models/realization/modules/intent.py::load</c> at 068e357) and never merges it: each targeted projection adds
/// <c>scale · B(A x)</c> in F32 to the base result, with <c>scale = lora_alpha / r</c> (16 / 8 = 2 for the release). The trainable-token
/// tensor replaces, not adds to, the embedding rows of <see cref="TrainableTokenIds"/>; the head rows are untouched.</para>
/// <para>Only what the engine applies is accepted: plain LoRA (no DoRA, rsLoRA, bias, fan-in-fan-out, layer patterns, rank or alpha patterns,
/// modules to save) on linear weights. Every tensor of the file must be a LoRA factor or the trainable-token rows; anything else is refused
/// so nothing is dropped silently.</para>
/// </remarks>
public sealed class DuoIntentAdapterFile : IDisposable
{
    public const string ConfigFileName = "adapter_config.json";
    public const string WeightsFileName = "adapter_model.safetensors";

    /// <summary>The key of the trainable-token rows in a PEFT file over a Qwen3-VL model.</summary>
    public const string TokenRowsKey = "base_model.model.model.language_model.embed_tokens.token_adapter.trainable_tokens_delta";

    private const string Prefix = "base_model.model.";
    private const string LoraA = ".lora_A.weight";
    private const string LoraB = ".lora_B.weight";

    private static readonly string[] RefusedOptions =
    [
        "use_dora", "use_rslora", "use_qalora", "lora_bias", "fan_in_fan_out", "layer_replication", "modules_to_save", "rank_pattern",
        "alpha_pattern", "target_parameters", "layers_to_transform", "layers_pattern", "exclude_modules", "alora_invocation_tokens",
    ];

    private readonly Dictionary<string, (Tensor A, Tensor B)> _projections;
    private int _disposed;

    private DuoIntentAdapterFile(int rank, int alpha, int[] tokenIds, Tensor tokenRows, Dictionary<string, (Tensor A, Tensor B)> projections)
    {
        Rank = rank;
        Alpha = alpha;
        TrainableTokenIds = tokenIds;
        TokenRows = tokenRows;
        _projections = projections;
    }

    /// <summary>The LoRA rank <c>r</c>.</summary>
    public int Rank { get; }

    /// <summary><c>lora_alpha</c>.</summary>
    public int Alpha { get; }

    /// <summary>PEFT's LoRA scale, <c>lora_alpha / r</c>.</summary>
    public float Scale => (float)Alpha / Rank;

    /// <summary>The token ids whose embedding rows <see cref="TokenRows"/> replaces (<c>trainable_token_indices</c>), in row order.</summary>
    public IReadOnlyList<int> TrainableTokenIds { get; }

    /// <summary>The replacement embedding rows, <c>[TrainableTokenIds.Count, hidden]</c> F32.</summary>
    public Tensor TokenRows { get; }

    /// <summary>LoRA factors by module path under the PEFT wrapper (<c>model.language_model.layers.0.self_attn.q_proj</c>, <c>lm_head</c>):
    /// A <c>[r, in]</c> and B <c>[out, r]</c>, F32.</summary>
    public IReadOnlyDictionary<string, (Tensor A, Tensor B)> Projections => _projections;

    /// <summary>Reads <see cref="ConfigFileName"/> and <see cref="WeightsFileName"/> from <paramref name="folder"/>.</summary>
    /// <exception cref="InvalidDataException">The adapter uses an option the engine does not apply, or its file holds a tensor that is
    /// neither a LoRA factor nor the token rows, or a factor's shape disagrees with its partner or the rank.</exception>
    public static DuoIntentAdapterFile Open(string folder)
    {
        ArgumentException.ThrowIfNullOrEmpty(folder);
        string configPath = Path.Combine(folder, ConfigFileName);
        (int rank, int alpha, int[] ids, HashSet<string> targets) = ReadConfig(configPath);
        Dictionary<string, (Tensor A, Tensor B)> projections = new(StringComparer.Ordinal);
        Dictionary<string, Tensor> halves = new(StringComparer.Ordinal);
        Tensor? rows = null;
        using SafeTensorsLoader loader = new();
        try
        {
            loader.Load(Path.Combine(folder, WeightsFileName));
            foreach (string key in loader.Descriptors.Keys.Order(StringComparer.Ordinal))
            {
                if (key == TokenRowsKey)
                {
                    rows = Owned(loader, key);
                    continue;
                }
                bool a = key.EndsWith(LoraA, StringComparison.Ordinal), b = key.EndsWith(LoraB, StringComparison.Ordinal);
                if (!key.StartsWith(Prefix, StringComparison.Ordinal) || !(a || b))
                    throw new InvalidDataException($"{WeightsFileName} holds '{key}', which is neither a LoRA factor nor the trainable-token rows.");
                string module = key[Prefix.Length..^LoraA.Length];
                string leaf = module[(module.LastIndexOf('.') + 1)..];
                if (!targets.Contains(leaf))
                    throw new InvalidDataException($"{WeightsFileName} holds a factor for '{module}', which target_modules does not name.");
                halves[key] = Owned(loader, key);
            }
            foreach (string key in halves.Keys.Where(k => k.EndsWith(LoraA, StringComparison.Ordinal)).ToArray())
            {
                string module = key[Prefix.Length..^LoraA.Length];
                if (!halves.Remove(Prefix + module + LoraB, out Tensor? up))
                    throw new InvalidDataException($"LoRA module '{module}' has an A factor and no B factor.");
                halves.Remove(key, out Tensor? down);
                projections[module] = (down!, up);
                if (down!.Shape.Rank != 2 || up.Shape.Rank != 2 || down.Shape[0] != rank || up.Shape[1] != rank)
                    throw new InvalidDataException(
                        $"LoRA module '{module}' has A {down.Shape} and B {up.Shape}; rank {rank} needs A [{rank}, in] and B [out, {rank}].");
            }
            if (halves.Count > 0)
                throw new InvalidDataException($"LoRA factor '{halves.Keys.First()}' has no A partner.");
            if (projections.Count == 0)
                throw new InvalidDataException($"{WeightsFileName} holds no LoRA factors.");
            if (ids.Length > 0)
            {
                if (rows is null || rows.Shape.Rank != 2 || rows.Shape[0] != ids.Length)
                    throw new InvalidDataException(
                        $"trainable_token_indices names {ids.Length} tokens; {WeightsFileName} needs '{TokenRowsKey}' with as many rows.");
            }
            else if (rows is not null)
            {
                throw new InvalidDataException($"{WeightsFileName} holds trainable-token rows, but trainable_token_indices names no tokens.");
            }
            return new DuoIntentAdapterFile(rank, alpha, ids, rows ?? new Tensor(new TensorShape(0, 1), DType.F32), projections);
        }
        catch
        {
            rows?.Dispose();
            foreach (Tensor half in halves.Values) half.Dispose();
            foreach ((Tensor a, Tensor b) in projections.Values)
            {
                a.Dispose();
                b.Dispose();
            }
            throw;
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        TokenRows.Dispose();
        foreach ((Tensor a, Tensor b) in _projections.Values)
        {
            a.Dispose();
            b.Dispose();
        }
    }

    /// <summary>Hands the factors and rows to a new owner: after this call disposing this object releases nothing.</summary>
    public void ReleaseOwnership() => Interlocked.Exchange(ref _disposed, 1);

    private static (int Rank, int Alpha, int[] Ids, HashSet<string> Targets) ReadConfig(string path)
    {
        if (!File.Exists(path)) throw new InvalidDataException($"{path} does not exist.");
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement root = doc.RootElement;
        string Text(string name) => root.TryGetProperty(name, out JsonElement v) && v.ValueKind == JsonValueKind.String ? v.GetString()! : "";
        if (Text("peft_type") != "LORA") throw new InvalidDataException($"{path}: peft_type is '{Text("peft_type")}', not LORA.");
        if (Text("bias") != "none") throw new InvalidDataException($"{path}: bias is '{Text("bias")}'; only 'none' is applied.");
        foreach (string option in RefusedOptions)
        {
            if (root.TryGetProperty(option, out JsonElement v) && Truthy(v))
                throw new InvalidDataException($"{path}: '{option}' is set; the engine applies plain LoRA only.");
        }
        int rank = root.TryGetProperty("r", out JsonElement r) && r.TryGetInt32(out int rv) && rv > 0 ? rv
            : throw new InvalidDataException($"{path}: r must be a positive integer.");
        int alpha = root.TryGetProperty("lora_alpha", out JsonElement al) && al.TryGetInt32(out int av) ? av
            : throw new InvalidDataException($"{path}: lora_alpha must be an integer.");
        HashSet<string> targets = root.TryGetProperty("target_modules", out JsonElement t) && t.ValueKind == JsonValueKind.Array
            ? [.. t.EnumerateArray().Select(e => e.GetString() ?? "")]
            : throw new InvalidDataException($"{path}: target_modules must be a list of module names.");
        int[] ids = [];
        if (root.TryGetProperty("trainable_token_indices", out JsonElement tok) && tok.ValueKind != JsonValueKind.Null)
        {
            if (tok.ValueKind != JsonValueKind.Array)
                throw new InvalidDataException($"{path}: trainable_token_indices must be a list of token ids (a per-layer map is not supported).");
            ids = [.. tok.EnumerateArray().Select(e => e.GetInt32())];
            if (ids.Distinct().Count() != ids.Length || ids.Any(i => i < 0))
                throw new InvalidDataException($"{path}: trainable_token_indices must be distinct non-negative ids.");
        }
        return (rank, alpha, ids, targets);
    }

    private static bool Truthy(JsonElement v) => v.ValueKind switch
    {
        JsonValueKind.True => true,
        JsonValueKind.String => !string.IsNullOrEmpty(v.GetString()),
        JsonValueKind.Number => v.GetDouble() != 0,
        JsonValueKind.Array => v.GetArrayLength() > 0,
        JsonValueKind.Object => v.EnumerateObject().Any(),
        _ => false,
    };

    private static Tensor Owned(SafeTensorsLoader loader, string key)
    {
        Tensor mapped = loader.GetTensor(key);
        if (mapped.DType != DType.F32)
            throw new InvalidDataException($"'{key}' is {mapped.DType}; the Intent adapter's factors and rows are F32.");
        return mapped.CastTo(DType.F32);
    }
}

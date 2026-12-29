using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Decision.Clef;

/// <summary>Cloudflare Clef and Clef-2 end to end: tokenize the record, run the trunk (<see cref="IDecisionBackbone"/>: Qwen3.5 for Clef,
/// Qwen4 for Clef-2), score every option with the joint schema head, and answer in the Jev / SystemOne response shape (<c>systemone</c> in
/// <c>joint_schema_model.py</c>). A Clef-2 request whose caller-supplied text (state, question names, instructions, options) contains an added-token
/// literal such as <c>&lt;|im_start|&gt;</c> is refused with a 400 naming the field; the release's python would turn it into a control id.</summary>
public sealed class ClefDecisionPipeline : IDecisionPipeline
{
    private readonly IDecisionBackbone _backbone;
    private readonly ClefJointHead _head;
    private readonly ClefRecordEncoder _encoder;
    private readonly int _maxLength;
    private readonly IReadOnlyList<SafeTensorsLoader> _loaders;
    private readonly IReadOnlyList<IDisposable> _before, _after;
    private int _disposed;

    private ClefDecisionPipeline(IDecisionBackbone backbone, ClefJointHead head, ClefRecordEncoder encoder, int maxLength,
        IReadOnlyList<SafeTensorsLoader> loaders, IReadOnlyList<IDisposable>? before = null, IReadOnlyList<IDisposable>? after = null)
    {
        _before = before ?? [];
        _after = after ?? [];
        _backbone = backbone;
        _head = head;
        _encoder = encoder;
        _maxLength = maxLength;
        _loaders = loaders;
    }

    /// <summary>Builds the pipeline from the release's tensors: <paramref name="backbone"/> holds <c>model.language_model.*</c>
    /// and <c>lm_head.weight</c> (vision tensors are ignored), <paramref name="head"/> the joint head's state dict. The caller keeps
    /// ownership of the tensors' storage.</summary>
    public static ClefDecisionPipeline Create(IReadOnlyDictionary<string, Tensor> backbone, IReadOnlyDictionary<string, Tensor> head,
        Qwen35HfConfig backboneConfig, ClefJointHeadConfig headConfig, GgufTokenizer tokenizer, int maxLength = ClefRecordEncoder.DefaultMaxLength)
        => Build(backbone, head, backboneConfig, headConfig, tokenizer, maxLength, []);

    /// <summary>Opens a Clef release directory: the <c>model-*.safetensors</c> shards, <c>joint_head.safetensors</c> with
    /// <c>joint_head_config.json</c>, <c>tokenizer.json</c> and <c>config.json</c>. The pipeline keeps the files mapped and releases them on
    /// <see cref="Dispose"/>.</summary>
    /// <exception cref="HartsyInferenceException">The directory lacks <c>config.json</c>, <c>joint_head.safetensors</c> or <c>tokenizer.json</c>.</exception>
    public static ClefDecisionPipeline Open(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        string configPath = Path.Combine(directory, "config.json");
        string head = Path.Combine(directory, "joint_head.safetensors");
        string tokenizerPath = Path.Combine(directory, "tokenizer.json");
        if (!File.Exists(head) || !File.Exists(tokenizerPath) || !File.Exists(configPath))
        {
            string[] architectures = File.Exists(configPath) ? HfCheckpointDirectory.ReadArchitectures(File.ReadAllText(configPath)) : [];
            throw new HartsyInferenceException($"'{directory}' is not a Clef release (needs config.json, joint_head.safetensors and tokenizer.json); its architecture is '{string.Join(", ", architectures)}', which no decision backend serves.");
        }
        List<SafeTensorsLoader> loaders = [];
        try
        {
            Dictionary<string, Tensor> backbone = new(StringComparer.Ordinal);
            foreach (string shard in Directory.GetFiles(directory, "model-*.safetensors").Order(StringComparer.Ordinal))
            {
                SafeTensorsLoader loader = new();
                loaders.Add(loader);
                loader.Load(shard);
                foreach (string name in loader.Descriptors.Keys)
                {
                    if (name.StartsWith("model.language_model.", StringComparison.Ordinal) || name == "lm_head.weight")
                    {
                        backbone[name] = loader.GetTensor(name);
                    }
                }
            }
            (Dictionary<string, Tensor> headWeights, ClefJointHeadConfig headConfig) = LoadHead(directory, head, loaders);
            GgufTokenizer tokenizer;
            using (FileStream tokenizerStream = File.OpenRead(tokenizerPath))
            {
                tokenizer = HfTokenizerJson.LoadByteLevelBpe(tokenizerStream);
            }
            Qwen35HfConfig config = Qwen35HfConfig.FromJson(File.ReadAllText(configPath));
            return Build(backbone, headWeights, config, headConfig, tokenizer, ClefRecordEncoder.DefaultMaxLength, loaders);
        }
        catch
        {
            foreach (SafeTensorsLoader l in loaders)
            {
                l.Dispose();
            }
            throw;
        }
    }

    /// <summary>Opens a Clef or Clef-2 release directory on <paramref name="backend"/>: a directory whose <c>config.json</c> is <c>qwen4_moe</c>
    /// is Clef-2 (<see cref="Qwen4DecisionBackbone"/>, tokenizer from <c>tiktoken.model</c>, the trunk's matrices kept as mapped safetensors
    /// views), any other is opened as <see cref="Open(string)"/>. Releases are checked against the head before the first decision:
    /// the head's hidden size must be the trunk's. A Clef-2 directory runs on the CPU backend only; on CUDA use the release's GGUF (<see cref="OpenGguf"/>),
    /// whose trunk takes the expert offload.</summary>
    /// <exception cref="HartsyInferenceException">The directory is not a release of either kind.</exception>
    public static ClefDecisionPipeline Open(string directory, IBackend backend)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentNullException.ThrowIfNull(backend);
        return IsQwen4Release(directory) ? OpenQwen4(directory, backend) : Open(directory);
    }

    /// <summary>Selects the Clef-2 release files for both opening and cache validation.</summary>
    internal static bool IsQwen4Release(string directory)
    {
        string configPath = Path.Combine(directory, "config.json");
        if (!File.Exists(configPath))
        {
            return false;
        }
        using JsonDocument config = JsonDocument.Parse(File.ReadAllText(configPath));
        return config.RootElement.TryGetProperty("model_type", out JsonElement type) && type.ValueKind == JsonValueKind.String
            && string.Equals(type.GetString(), Qwen4TextModel.ModelType, StringComparison.Ordinal);
    }

    private static ClefDecisionPipeline OpenQwen4(string directory, IBackend backend)
    {
        // The 35B trunk's experts do not fit a card; until the decision pipeline attaches MoeExpertOffload, a device backend would upload experts until it is full and never free them.
        if (backend.Device != DeviceKind.Cpu)
        {
            throw new NotSupportedException($"Clef-2 runs on the CPU backend only for now: its 35B trunk has no expert offload on {backend.Device} yet, so a decision would fill the card. The release's GGUF opens on CUDA with the expert offload (OpenGguf).");
        }
        string head = Path.Combine(directory, "joint_head.safetensors");
        string tokenizerPath = Path.Combine(directory, "tiktoken.model");
        if (!File.Exists(head) || !File.Exists(tokenizerPath))
        {
            throw new HartsyInferenceException($"'{directory}' is not a Clef-2 release (needs config.json, joint_head.safetensors and tiktoken.model).");
        }
        List<SafeTensorsLoader> loaders = [];
        Qwen4Model? model = null;
        try
        {
            (Dictionary<string, Tensor> headWeights, ClefJointHeadConfig headConfig) = LoadHead(directory, head, loaders);
            GgufTokenizer tokenizer = Qwen4ReleaseTokenizer.Load(directory, VocabSizeOf(Path.Combine(directory, "config.json")));
            model = Qwen4Model.LoadMapped(directory, backend);
            DecisionBackbone backbone = ClefBackbones.ForQwen4(model);
            model = null;
            return Assemble(backbone, headWeights, headConfig, tokenizer, ClefRecordEncoder.DefaultMaxLength, loaders, normalizeNfc: false, refuseControlLiterals: true);
        }
        catch
        {
            model?.Dispose();
            foreach (SafeTensorsLoader l in loaders)
            {
                l.Dispose();
            }
            throw;
        }
    }

    /// <summary>Opens a <c>clef2</c> GGUF: the Qwen4 trunk and its tokenizer from the file as <see cref="Qwen4GgufTokenizer"/> reads them, and the joint head from the file's
    /// <c>dec.*</c> and <c>decision.*</c> tensors (<see cref="ClefGgufHead"/>). The trunk loads with <paramref name="options"/> on <paramref name="backend"/>; on a CUDA device
    /// the caller attaches the expert offload in <paramref name="prepare"/>, after the load and before the first forward, and returns what must be released before the trunk
    /// (the offload), or null. The pipeline owns the trunk, the head and what <paramref name="prepare"/> returned, and keeps the file mapped until <see cref="Dispose"/>.</summary>
    /// <exception cref="HartsyInferenceException">The file is not a <c>clef2</c> GGUF with a Clef decision head.</exception>
    public static ClefDecisionPipeline OpenGguf(string path, IBackend backend, Qwen4LoadOptions? options = null, Func<Qwen4Model, IDisposable?>? prepare = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(backend);
        CheckGguf(path, backend);
        GgufMetadata metadata;
        ClefGgufHead head;
        using (GgufModelLoader.LoadedGgufModel probe = GgufModelLoader.Load(path))
        {
            metadata = probe.Metadata;
            if (!string.Equals(metadata.GetString("general.architecture"), Qwen4GgufArchitecture.Clef2, StringComparison.Ordinal) || !ClefGgufHead.IsPresent(metadata))
            {
                throw new HartsyInferenceException($"'{path}' is not a clef2 GGUF with a Clef decision head (general.architecture '{metadata.GetString("general.architecture") ?? "none"}').");
            }
            head = ClefGgufHead.Read(metadata, probe.Weights);
        }
        Qwen4Model? model = null;
        IDisposable? offload = null;
        try
        {
            GgufTokenizer tokenizer = Qwen4GgufTokenizer.Load(metadata);
            model = Qwen4GgufTrunk.Load(path, backend, options ?? new Qwen4LoadOptions());
            offload = prepare?.Invoke(model);
            DecisionBackbone backbone = ClefBackbones.ForQwen4(model);
            model = null;
            // From here Assemble owns the offload and the trunk (released in that order on a failure); the head stays this method's to release.
            IDisposable? attached = offload;
            offload = null;
            try
            {
                return Assemble(backbone, head.Weights, head.Config, tokenizer, ClefRecordEncoder.DefaultMaxLength, [], normalizeNfc: false,
                    refuseControlLiterals: true, ggufHead: head, before: attached is null ? null : [attached]);
            }
            catch
            {
                head.Dispose();
                throw;
            }
        }
        catch
        {
            offload?.Dispose();
            model?.Dispose();
            head.Dispose();
            throw;
        }
    }

    /// <summary>Refuses, from the file's header and before anything is read, a GGUF that <see cref="OpenGguf"/> cannot run on <paramref name="backend"/>: one that is not a
    /// <c>clef2</c> file with a Clef decision head, and, on the CPU, one that stores a trunk matrix packed (the CPU engine multiplies F32 matrices only, so such a file runs on
    /// CUDA).</summary>
    /// <exception cref="HartsyInferenceException">The file cannot be opened on <paramref name="backend"/>; the message says why.</exception>
    public static void CheckGguf(string path, IBackend backend)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(backend);
        using GgufLoader header = new();
        header.Load(path);
        CheckGguf(header, backend);
    }

    /// <summary>Uses the admission probe's header so placement and the packed-CPU refusal see the same descriptors.</summary>
    internal static void CheckGguf(GgufLoader header, IBackend backend)
    {
        string path = header.FilePath;
        string? architecture = header.Metadata.GetString("general.architecture");
        if (!string.Equals(architecture, Qwen4GgufArchitecture.Clef2, StringComparison.Ordinal) || !ClefGgufHead.IsPresent(header.Metadata))
        {
            throw new HartsyInferenceException($"'{path}' is not a clef2 GGUF with a Clef decision head (general.architecture '{architecture ?? "none"}').");
        }
        if (backend.Device != DeviceKind.Cpu)
        {
            return;
        }
        foreach (GgufTensorDescriptor tensor in header.Descriptors.Values)
        {
            bool trunkMatrix = tensor.Name.StartsWith("blk.", StringComparison.Ordinal) || tensor.Name == "output.weight";
            if (trunkMatrix && tensor.DType.IsQuantized)
            {
                throw new HartsyInferenceException($"'{path}' stores '{tensor.Name}' as {tensor.DType}. The CPU backend multiplies F32 matrices only, so a packed clef2 file runs on CUDA; "
                    + "on the CPU use the release directory.");
            }
        }
    }

    private static int VocabSizeOf(string configPath)
    {
        using JsonDocument config = JsonDocument.Parse(File.ReadAllText(configPath));
        JsonElement root = config.RootElement;
        return (root.TryGetProperty("text_config", out JsonElement text) ? text : root).GetProperty("vocab_size").GetInt32();
    }

    /// <summary>Maps <c>joint_head.safetensors</c> and reads <c>joint_head_config.json</c>; the loader joins <paramref name="loaders"/>.</summary>
    private static (Dictionary<string, Tensor> Weights, ClefJointHeadConfig Config) LoadHead(string directory, string headPath, List<SafeTensorsLoader> loaders)
    {
        SafeTensorsLoader headLoader = new();
        loaders.Add(headLoader);
        headLoader.Load(headPath);
        Dictionary<string, Tensor> headWeights = headLoader.Descriptors.Keys.ToDictionary(k => k, headLoader.GetTensor);
        using JsonDocument headJson = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "joint_head_config.json")));
        JsonElement hc = headJson.RootElement;
        ClefJointHeadConfig headConfig = new()
        {
            HiddenSize = hc.GetProperty("hidden_size").GetInt32(), Width = hc.GetProperty("width").GetInt32(),
            RoutingLayers = hc.GetProperty("routing_layers").GetInt32(), Layers = hc.GetProperty("layers").GetInt32(),
            Heads = hc.GetProperty("heads").GetInt32(), Feedforward = hc.GetProperty("feedforward").GetInt32(),
        };
        return (headWeights, headConfig);
    }

    /// <summary>Answers a <c>/v1/systemone</c> request body with the matching response body.</summary>
    public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        cancel.ThrowIfCancellationRequested();
        using JsonDocument doc = JsonDocument.Parse(requestJson);
        JsonElement request = doc.RootElement;
        if (request.ValueKind != JsonValueKind.Object || !request.TryGetProperty("model", out JsonElement model)
            || model.ValueKind != JsonValueKind.String || !request.TryGetProperty("state", out _))
        {
            throw new ArgumentException("model and state are required");
        }
        if (!request.TryGetProperty("questions", out JsonElement questions) || questions.ValueKind != JsonValueKind.Object
            || !questions.EnumerateObject().Any())
        {
            throw new ArgumentException("at least one question is required");
        }
        foreach (JsonProperty q in questions.EnumerateObject())
        {
            string? type = q.Value.TryGetProperty("type", out JsonElement t) && t.ValueKind == JsonValueKind.String ? t.GetString() : null;
            if (type is not ("noul" or "choice" or "score"))
            {
                throw new ArgumentException($"{q.Name}: type must be noul, choice, or score");
            }
            if (type != "noul" && (!q.Value.TryGetProperty("criteria", out JsonElement c) || IsEmpty(c)))
            {
                throw new ArgumentException($"{q.Name}: criteria must not be empty");
            }
        }

        ClefEncodedRecord record = _encoder.Encode(request, _maxLength);
        float[] hidden = _backbone.ForwardHiddenStates(backend, record.InputIds, cancel);
        float[][] logits = _head.Forward(backend, hidden, record.InputIds.Length, record.InputIds, record.Questions, _backbone.OutputEmbeddingRow);

        return DecisionResponse.Write(model.GetString(), w =>
        {
            for (int i = 0; i < record.Questions.Length; i++)
            {
                ClefQuestionSpans span = record.Questions[i];
                w.WritePropertyName(span.QuestionId);
                WriteAnswer(w, questions.GetProperty(span.QuestionId), span.OptionIds, DecisionMath.Softmax(logits[i]));
            }
            return record.InputIds.Length;
        });
    }

    /// <summary>Releases the trunk and head, then the checkpoint files <see cref="Open"/> mapped.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        // What runs on the trunk (an expert offload) goes first, the trunk and the head next, then what they read (the head's host tensors).
        foreach (IDisposable owner in _before)
        {
            owner.Dispose();
        }
        _backbone.Dispose();
        _head.Dispose();
        foreach (IDisposable owner in _after)
        {
            owner.Dispose();
        }
        foreach (SafeTensorsLoader loader in _loaders)
        {
            loader.Dispose();
        }
    }

    private static ClefDecisionPipeline Build(IReadOnlyDictionary<string, Tensor> backbone, IReadOnlyDictionary<string, Tensor> head,
        Qwen35HfConfig backboneConfig, ClefJointHeadConfig headConfig, GgufTokenizer tokenizer, int maxLength, IReadOnlyList<SafeTensorsLoader> loaders)
    {
        // The head reads the output embedding table as the options' embeddings. A tied release has none of its own: it is the input table. Looked up before the trunk is built,
        // so a release that has neither leaves nothing to dispose.
        string lmHeadKey = backboneConfig.TieWordEmbeddings ? "model.language_model.embed_tokens.weight" : "lm_head.weight";
        if (!backbone.TryGetValue(lmHeadKey, out Tensor? lmHead))
        {
            throw new HartsyInferenceException($"The release has no {lmHeadKey}, which the joint head reads as the options' embeddings.");
        }
        Qwen35Model trunk = Qwen35Model.FromHuggingFace(backbone, backboneConfig, maxLength);
        return Assemble(ClefBackbones.ForQwen35(trunk, lmHead, backboneConfig.HiddenSize), head, headConfig, tokenizer, maxLength, loaders, refuseControlLiterals: true);
    }

    /// <summary>Joins a trunk and the head; on a failure the trunk is disposed, so a caller hands over its ownership either way.</summary>
    private static ClefDecisionPipeline Assemble(IDecisionBackbone trunk, IReadOnlyDictionary<string, Tensor> head, ClefJointHeadConfig headConfig,
        GgufTokenizer tokenizer, int maxLength, IReadOnlyList<SafeTensorsLoader> loaders, bool normalizeNfc = true, bool refuseControlLiterals = true,
        ClefGgufHead? ggufHead = null, IReadOnlyList<IDisposable>? before = null)
    {
        ClefJointHead? jointHead = null;
        try
        {
            if (headConfig.HiddenSize != trunk.HiddenSize)
            {
                throw new HartsyInferenceException($"The joint head reads hidden rows {headConfig.HiddenSize} wide; the trunk's are {trunk.HiddenSize} wide.");
            }
            jointHead = new ClefJointHead(headConfig);
            if (ggufHead is null)
            {
                jointHead.LoadWeights(head);
            }
            else
            {
                jointHead.LoadWeights(head, ggufHead.PriorScale, ggufHead.JointScale, ggufHead.Gate);
            }
            return new ClefDecisionPipeline(trunk, jointHead, new ClefRecordEncoder(tokenizer, normalizeNfc, refuseControlLiterals), maxLength, loaders,
                before, ggufHead is null ? null : [ggufHead]);
        }
        catch
        {
            // What runs on the trunk (an expert offload) goes before the trunk it is attached to.
            foreach (IDisposable owner in before ?? [])
            {
                owner.Dispose();
            }
            jointHead?.Dispose();
            trunk.Dispose();
            throw;
        }
    }

    private static bool IsEmpty(JsonElement criteria) => criteria.ValueKind switch
    {
        JsonValueKind.Object => !criteria.EnumerateObject().Any(),
        JsonValueKind.Array => criteria.GetArrayLength() == 0,
        JsonValueKind.Null => true,
        JsonValueKind.String => criteria.GetString() is { Length: 0 },
        _ => false,
    };

    private static double Round(double value) => Math.Round(value, 4, MidpointRounding.ToEven);

    private static void WriteAnswer(Utf8JsonWriter w, JsonElement question, string[] optionIds, double[] probabilities)
    {
        string type = question.GetProperty("type").GetString()!;
        Dictionary<string, double> byOption = new(StringComparer.Ordinal);
        for (int i = 0; i < optionIds.Length; i++)
        {
            byOption[optionIds[i]] = probabilities[i];
        }
        w.WriteStartObject();
        w.WriteString("type", type);
        if (type == "noul")
        {
            w.WriteNumber("noul", Round(byOption["true"]));
        }
        else if (type == "choice")
        {
            string[] options = [.. question.GetProperty("criteria").EnumerateObject().Select(p => p.Name)];
            string choice = options[0];
            foreach (string option in options)
            {
                if (byOption[option] > byOption[choice])
                {
                    choice = option;
                }
            }
            w.WriteString("choice", choice);
            w.WriteNumber("confidence", Round(byOption[choice]));
            WriteProbabilities(w, options, byOption);
        }
        else
        {
            JsonElement criteria = question.GetProperty("criteria");
            string[] levels = [.. Enumerable.Range(0, criteria.GetArrayLength()).Select(i => i.ToString(System.Globalization.CultureInfo.InvariantCulture))];
            double expected = 0, best = 0;
            for (int i = 0; i < levels.Length; i++)
            {
                expected += i * byOption[levels[i]];
                best = Math.Max(best, byOption[levels[i]]);
            }
            w.WriteNumber("score", Round(expected));
            w.WriteNumber("confidence", Round(best));
            w.WritePropertyName("legend");
            w.WriteStartObject();
            for (int i = 0; i < levels.Length; i++)
            {
                w.WritePropertyName(levels[i]);
                criteria[i].WriteTo(w);
            }
            w.WriteEndObject();
            WriteProbabilities(w, levels, byOption);
        }
        w.WriteEndObject();
    }

    private static void WriteProbabilities(Utf8JsonWriter w, string[] keys, Dictionary<string, double> byOption)
        => DecisionResponse.WriteProbabilities(w, keys, [.. keys.Select(k => Round(byOption[k]))]);
}

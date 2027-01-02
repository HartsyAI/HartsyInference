using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.DeepSeekV41;
using HartsyInference.LLM.Ernie5;
using HartsyInference.LLM.Maxwell;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.LLM.Ling33Flash;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Glm5Next;
using HartsyInference.LLM.GlmLoop;
using HartsyInference.LLM.Kimi;
using HartsyInference.LLM.Models.Ergo;
using HartsyInference.LLM.Models.Lfm3;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.LLM.Models.Spark;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.Core.Configuration;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

/// <summary>Opens a Hugging Face safetensors directory for the Text path; the host reference models (DeepSeek-V4.1, ERNIE-5.5, Maxwell, Kimi K3.1, Hy4 Flash, glm5_next), stateful families (LFM3, Spark-X) and MiniMax-M3 are recognised.</summary>
internal static class HfTextDirectoryLoader
{
    internal static bool IsSingleDeviceVision(string? type) =>
        type is LLM.Models.MossVl.MossVlConfig.ModelType or LLM.Models.DeepseekOcr.DeepseekOcrConfig.ModelType;

    internal static bool IsPinnedCpuStream(HfCheckpointInfo info) =>
        info.ModelType is Ling33FlashTextModel.ModelType or GlmLoopTextModel.ModelType;

    /// <summary>Ling and GLM require the CPU stream. Hy4 also has a resident loader.</summary>
    internal static bool UsesCpuStream(HfCheckpointInfo info, long? hy4Budget) =>
        IsPinnedCpuStream(info) || (hy4Budget.HasValue && IsHy4Flash(info));

    /// <summary>Check the actual directory executor before a warm return or replacement. Returns true for
    /// the dedicated CPU routes whose admission is handled by <see cref="ValidateHostRoute"/>.</summary>
    internal static bool ValidateDirectoryPolicy(HfCheckpointInfo info, MemoryPolicy limits, string device,
        string? placement, IReadOnlyList<string> stages, Func<int, string?> cudaRefusal, int tensorParallelDegree = 1,
        TextRequest? streamedRequest = null)
    {
        IReadOnlyList<string> selectors = device.Contains('+') ? device.Split('+') : stages.Count >= 2 ? stages : [device];
        string[] keys = [.. selectors.Select(BackendFactory.CanonicalDeviceKey)];
        foreach (string key in keys) MemoryDevices.RequireAllowed(key, limits);
        bool split = keys.Length > 1;
        if (split && (!limits.AllowsMultiGpu || keys.Distinct().Count() != keys.Length))
            throw new ArgumentException("A directory split needs distinct devices and multi-GPU enabled.");
        if (limits.PrimaryDevice is string primary && keys[0] != primary)
            throw new ArgumentException($"The first directory stage must run on {primary}.");
        if ((split || tensorParallelDegree > 1) && (IsPinnedCpuStream(info) || (streamedRequest is not null && IsHy4Flash(info))))
        {
            string name = info.ModelType switch
            {
                GlmLoopTextModel.ModelType => GlmLoopHostPlanner.Context.Name,
                Ling33FlashTextModel.ModelType => Ling33FlashHostPlanner.Context.Name,
                _ => Hy4FlashHostPlanner.Context.Name,
            };
            throw new NotSupportedException($"{name} does not support split placement or tensor parallelism.");
        }
        if (ValidateHostRoute(info, limits, device, placement, streamedRequest)) return true;
        if (info.ModelType == MaxwellConfig.ModelType)
        {
            if (split || tensorParallelDegree > 1)
                throw new NotSupportedException("Maxwell has no split placement yet. Load it on one device.");
            TextService.RequireMaxwellPlacement(device);
        }
        // These loaders have no rank executor. The engine's layer hints are best effort only.
        if (split && (IsSingleDeviceVision(info.ModelType) || IsStatefulFamily(info) || IsNanbeige(info)
            || info.ModelType == Inkling2Config.Architecture))
        {
            if (device.Contains('+') || tensorParallelDegree > 1 || limits.AllowFallback == false || IsNanbeige(info))
                throw new NotSupportedException($"The {info.ModelType} directory has no split executor. Select one device.");
            if (device == "cpu")
                throw new ArgumentException("CPU execution cannot use GPU stages. Select CPU without a split.");
        }

        // ERNIE's split preloads every routed expert. Its single GPU path and Maxwell instead upload
        // mapped experts on demand. A GPU selector alone cannot establish a resident execution path.
        bool ernie = info.ModelType == Ernie5Config.ModelType;
        bool gpu = keys.Any(static key => key != "cpu");
        bool preload = gpu && ((split && ernie) || IsErgo(info) || IsNanbeige(info));
        TextPlacementMode mode = TextPlacementModes.Parse(limits.Mode ?? placement ?? EngineKnobs.TextPlacement.Value);
        bool layers = split && (ernie || IsErgo(info));
        bool ranks = split && IsKimiK31(info);
        if (mode == TextPlacementMode.Offload || limits.SplitRatios is not null
            || limits.SplitMode is "expert" or "component" || limits.SplitMode == "tensor" && !ranks
            || limits.SplitMode == "layer" && !layers || mode == TextPlacementMode.Split && !(layers || ranks)
            || mode == TextPlacementMode.Gpu && (!preload || split))
            throw new NotSupportedException($"The {info.ModelType} directory cannot execute the requested placement on {device}.");

        if (limits.RamLimitBytes.HasValue || limits.RamReserveBytes > 0 || limits.PinnedRamLimitBytes.HasValue)
            throw new NotSupportedException($"The {info.ModelType} directory cannot verify RAM or pinned memory limits and reserves.");
        if (gpu && (limits.VramLimitBytes.HasValue || limits.VramReserveBytes > 0))
            throw new NotSupportedException($"The {info.ModelType} directory cannot verify VRAM limits and reserves.");
        if (!preload && !limits.AllowsStorage)
            throw new NotSupportedException($"The {info.ModelType} directory cannot guarantee execution without rereading mapped weights. Storage offload is disabled.");
        if (gpu && !preload && !limits.AllowsCpuOffload)
            throw new NotSupportedException($"The {info.ModelType} directory cannot guarantee GPU-resident weights. CPU offload is disabled.");
        if (gpu && !preload && IsHostReferenceFamily(info) && (limits.ExpertCacheVramBytes.HasValue || limits.ExpertCacheRamBytes.HasValue))
            throw new NotSupportedException($"The {info.ModelType} directory cannot enforce expert cache limits.");

        // Only query actual CUDA ranks, after policy checks and the dedicated CPU routes above.
        if (layers || ranks || device.Contains('+'))
        {
            foreach (string key in keys) TextPlacementProbe.RequireCudaKernels(key, cudaRefusal);
        }
        else
        {
            string primaryKey = BackendFactory.CanonicalDeviceKey(device);
            MemoryDevices.RequireAllowed(primaryKey, limits);
            TextPlacementProbe.RequireCudaKernels(primaryKey, cudaRefusal);
        }
        return false;
    }

    /// <summary>These directory executors always replace the slot backend with a CPU backend.
    /// Validate that route before evicting or reusing a model, even for a slot named after a GPU.</summary>
    internal static bool ValidateHostRoute(HfCheckpointInfo info, MemoryPolicy limits, string device, string? placement,
        TextRequest? streamedRequest = null)
    {
        bool deepSeek = info.ModelType == DeepSeekV41Config.ModelType;
        if (!deepSeek && !IsPinnedCpuStream(info) && !IsHy4Flash(info) && !IsQwen4(info) && info.ModelType != MiniMaxM3HfConfigReader.ModelType)
            return false;
        if (!limits.AllowsCpuCompute || limits.Mode is not null || limits.SplitMode is not null || limits.SplitRatios is not null
            || limits.PrimaryDevice is not null || device.Contains('+')
            || (!limits.AllowsCpuFallback && device != "cpu")
            || TextPlacementModes.Parse(placement ?? EngineKnobs.TextPlacement.Value) != TextPlacementMode.Auto)
            throw new NotSupportedException($"The {info.ModelType} directory loader runs only on CPU. The requested placement does not permit that route.");
        if (deepSeek) DeepSeekV41HostPlanner.DemandSupported(limits);
        else if (info.ModelType == GlmLoopTextModel.ModelType)
        {
            TextRequest text = streamedRequest ?? new TextRequest { Messages = [], IsLoadOnly = true };
            TextService.RequireGlmLoopRequest(text);
            GlmLoopHostPlanner.Context.Validate(limits, text);
        }
        else if (info.ModelType == Ling33FlashTextModel.ModelType)
        {
            TextRequest text = streamedRequest ?? new TextRequest { Messages = [], IsLoadOnly = true };
            Ling33FlashHostPlanner.Context.Validate(limits, text);
            if (text.Tools is { Count: > 0 })
                throw new NotSupportedException("Ling-3.3-flash accepts text only, without tool schemas.");
        }
        else if (IsHy4Flash(info) && streamedRequest is not null) Hy4FlashHostPlanner.Context.Validate(limits, streamedRequest);
        else if (limits.RamLimitBytes.HasValue || limits.RamReserveBytes.HasValue || limits.ExpertCacheRamBytes.HasValue || !limits.AllowsStorage)
            throw new NotSupportedException($"The {info.ModelType} CPU loader has no profile for enforcing the requested host or storage constraints.");
        return true;
    }

    /// <summary>The <c>model_type</c> of a Kimi K3.1 checkpoint.</summary>
    internal const string KimiK31ModelType = "kimi_k31";

    /// <summary>Longest sequence (prompt plus generation) a loaded V4.1 or ERNIE model accepts. It sizes the rope tables and every sequence state; the checkpoint's own limit is far higher, but a host reference run does not need it.</summary>
    internal const int MaxSequenceTokens = 16384;

    /// <summary>Longest sequence (prompt plus generation) a loaded stateful-family model accepts; it sizes the KV cache of its attention layers.</summary>
    internal const int StatefulMaxSequenceTokens = 8192;

    /// <summary>The <c>model_type</c> of an Ergo checkpoint.</summary>
    internal const string ErgoModelType = "ergo";

    /// <summary>The options the Text path loads with; the RAM guard and the memory profile size against the same ones.</summary>
    internal static DeepSeekV41LoadOptions LoadOptions { get; } = new(MaxSequenceTokens);

    /// <summary>The ERNIE-5.5 options the Text path loads with on <paramref name="device"/>. A GPU keeps every layer built and preloads each layer's
    /// per-token weights while it has room. The CPU reads, dequantizes and drops each layer on every forward, since resident layers there would only
    /// add host memory.</summary>
    internal static Ernie5LoadOptions Ernie5OptionsFor(DeviceKind device) => device.IsGpu ? Ernie5Resident : Ernie5Streamed;

    /// <summary>The Maxwell options the Text path loads with on <paramref name="device"/>: resident layers on a GPU, read-and-drop layers on the CPU,
    /// as ERNIE-5.5 does.</summary>
    internal static MaxwellLoadOptions MaxwellOptionsFor(DeviceKind device) => new() { MaxSequenceTokens = MaxSequenceTokens, ResidentWeights = device.IsGpu };

    private static readonly Ernie5LoadOptions Ernie5Resident = new() { MaxSequenceTokens = MaxSequenceTokens, ResidentWeights = true };
    private static readonly Ernie5LoadOptions Ernie5Streamed = new() { MaxSequenceTokens = MaxSequenceTokens, ResidentWeights = false };

    /// <summary>One host reference family <see cref="LoadHostReference"/> serves: its model_type, the checks that refuse a directory before
    /// TextService unloads the model it replaces (null for none), and its loader onto a backend.</summary>
    private sealed record HostReferenceFamily(string ModelType, Action<HfCheckpointInfo>? RequireRunnable,
        Func<HfCheckpointInfo, IBackend, IHostReferenceTextModel> Load);

    /// <summary>DeepSeek-V4.1 keeps its weights on the host, so the caller passes a CPU backend.</summary>
    private static readonly HostReferenceFamily DeepSeekV41Family =
        new(DeepSeekV41Config.ModelType, null, (info, backend) => DeepSeekV41TextModel.Load(backend, info.Root, LoadOptions));

    /// <summary>The host reference families other than ERNIE-5.5, whose load takes its own options (see <see cref="LoadHostReference"/>).</summary>
    private static readonly HostReferenceFamily[] HostReferenceFamilies =
    [
        new(MaxwellConfig.ModelType, RequireMaxwellRunnable, (info, backend) => MaxwellTextModel.Load(backend, info.Root, MaxwellOptionsFor(backend.Device))),
        new(KimiK31ModelType, RequireKimiK31Runnable, (info, backend) => KimiK31TextModel.Load(backend, info.Root, MaxSequenceTokens)),
        // The size and tokenizer checks live in RequireLoadable.
        new(Hy4FlashConfig.ModelType, info => Hy4FlashTextModel.RequireLoadable(info.Root),
            (info, backend) => Hy4FlashTextModel.Load(backend, info.Root, MaxSequenceTokens)),
        new(Glm5NextTextModel.ModelType, RequireGlm5NextRunnable, (info, backend) => Glm5NextTextModel.Load(backend, info.Root, MaxSequenceTokens)),
        // The size and tiktoken checks live in RequireLoadable; the chat template is built in.
        new(Qwen4TextModel.ModelType, info => Qwen4TextModel.RequireLoadable(info.Root),
            (info, backend) => Qwen4TextModel.Load(backend, info.Root, MaxSequenceTokens)),
        DeepSeekV41Family,
    ];

    /// <summary>The table entry for <paramref name="info"/>'s model_type, or null when it is ERNIE-5.5 or not a host reference family.</summary>
    private static HostReferenceFamily? FindHostReferenceFamily(HfCheckpointInfo info)
    {
        foreach (HostReferenceFamily family in HostReferenceFamilies)
            if (string.Equals(info.ModelType, family.ModelType, StringComparison.Ordinal)) return family;
        return null;
    }

    /// <summary>Whether <paramref name="info"/> is a host reference model (DeepSeek-V4.1, ERNIE-5.5, Maxwell, Kimi K3.1, Hy4 Flash or glm5_next) that <see cref="LoadHostReference"/> serves.</summary>
    internal static bool IsHostReferenceFamily(HfCheckpointInfo info) =>
        string.Equals(info.ModelType, Ernie5Config.ModelType, StringComparison.Ordinal) || FindHostReferenceFamily(info) is not null;

    /// <summary>Whether <paramref name="info"/> is a glm5_next checkpoint (Sage S2.1 Flash, GLM-5.3-Flash). It runs on the backend of the requested device.</summary>
    internal static bool IsGlm5Next(HfCheckpointInfo info) => string.Equals(info.ModelType, Glm5NextTextModel.ModelType, StringComparison.Ordinal);

    /// <summary>Whether <paramref name="info"/> is a Hy4 Flash checkpoint (<c>hy_v4_flash</c>, the base and instruct builds alike).</summary>
    internal static bool IsHy4Flash(HfCheckpointInfo info) => string.Equals(info.ModelType, Hy4FlashConfig.ModelType, StringComparison.Ordinal);

    /// <summary>Whether <paramref name="info"/> is a Qwen4 checkpoint (<c>qwen4_moe</c>). It runs on the host reference on the CPU.</summary>
    internal static bool IsQwen4(HfCheckpointInfo info) => string.Equals(info.ModelType, Qwen4TextModel.ModelType, StringComparison.Ordinal);

    /// <summary>Whether <paramref name="info"/> is a Nanbeige checkpoint (a Llama-shaped stack that runs more than once per token).</summary>
    internal static bool IsNanbeige(HfCheckpointInfo info) => string.Equals(info.ModelType, NanbeigeHfConfigReader.ModelType, StringComparison.Ordinal);

    /// <summary>Whether <paramref name="info"/> is an Ergo checkpoint (Amazon's native layout, MXFP4 or BF16).</summary>
    internal static bool IsErgo(HfCheckpointInfo info) => string.Equals(info.ModelType, ErgoModelType, StringComparison.Ordinal);

    /// <summary>Whether <paramref name="info"/> is a Kimi K3.1 checkpoint. Its backend follows the requested device rather than the CPU.</summary>
    internal static bool IsKimiK31(HfCheckpointInfo info) => string.Equals(info.ModelType, KimiK31ModelType, StringComparison.Ordinal);

    /// <summary>Loads a host reference directory onto <paramref name="backend"/>. DeepSeek-V4.1 keeps its weights on the host, so the caller passes a CPU
    /// backend; ERNIE-5.5 and Kimi K3.1 run on the backend they are given.</summary>
    /// <exception cref="HartsyInferenceException">The directory's model_type is not supported, it has no usable tokenizer.json, or the checkpoint is invalid.</exception>
    /// <param name="ernie5">ERNIE-5.5 load options in place of <see cref="Ernie5OptionsFor"/>, such as a layer split over several devices.</param>
    /// <param name="hy4WorkingSet">Admitted layer-streaming working set in bytes, excluding headroom.</param>
    internal static IHostReferenceTextModel LoadHostReference(HfCheckpointInfo info, IBackend backend, Ernie5LoadOptions? ernie5 = null,
        long? hy4WorkingSet = null)
    {
        RequireSupported(info, hy4WorkingSet is not null);
        if (IsHy4Flash(info) && hy4WorkingSet is long bytes)
            return Hy4FlashTextModel.LoadStreamed(backend, info.Root, MaxSequenceTokens, bytes);
        if (string.Equals(info.ModelType, Ernie5Config.ModelType, StringComparison.Ordinal))
            return Ernie5TextModel.Load(backend, info.Root, ernie5 ?? Ernie5OptionsFor(backend.Device));
        return (FindHostReferenceFamily(info) ?? DeepSeekV41Family).Load(info, backend);
    }

    /// <summary>Loads a Kimi K3.1 directory sharded over <paramref name="rankBackends"/>, one backend per rank; <paramref name="comm"/> is the collective
    /// over them and is required with two or more ranks.</summary>
    internal static IHostReferenceTextModel LoadKimiK31Sharded(HfCheckpointInfo info, IReadOnlyList<IBackend> rankBackends, ICollectiveComm? comm)
    {
        RequireSupported(info);
        if (!IsKimiK31(info)) throw new ArgumentException($"'{info.ModelType}' is not a Kimi K3.1 checkpoint.", nameof(info));
        return KimiK31TextModel.Load(rankBackends, comm, info.Root, MaxSequenceTokens);
    }

    /// <summary>The decoder config of a Kimi K3.1 checkpoint directory, read before any weight is loaded.</summary>
    internal static KimiK31Config ReadKimiK31Config(HfCheckpointInfo info) =>
        KimiK31HfConfig.Parse(System.IO.File.ReadAllText(System.IO.Path.Combine(info.Root, "config.json")));

    /// <summary>Whether <paramref name="info"/> is a family that carries its own state (LFM3, Spark-X) rather than DeepSeek-V4.1.</summary>
    internal static bool IsStatefulFamily(HfCheckpointInfo info) => SsmLanguageModel.IsHuggingFaceFamily(info.ModelType);

    /// <summary>Loads a stateful-family directory with its tokenizer and chat template.</summary>
    internal static SsmLanguageModel LoadStateful(HfCheckpointInfo info) =>
        SsmLanguageModel.LoadHuggingFace(info.Root, info.ModelType, StatefulMaxSequenceTokens);

    /// <summary>Loads the MiniMax-M3 directory's text decoder, tokenizer and chat template as the model object the transformer slot serves. Matrices are 4-bit blocks on a backend that reads them,
    /// else F32 (the CPU backend widens quantized weights anyway); <paramref name="memoryBudgetBytes"/> of 0 means no limit.</summary>
    internal static GgufLanguageModel LoadMiniMaxM3(HfCheckpointInfo info, IBackend backend, long memoryBudgetBytes)
    {
        MiniMaxM3HfLoader loader = MiniMaxM3HfLoader.Load(info.Root, backend.Capabilities.SupportsQuantized ? DType.Q4_0 : DType.F32, memoryBudgetBytes);
        try
        {
            GenericTransformer transformer = new(loader.Config);
            transformer.LoadWeights(loader.Weights, "model");
            (ILlmTokenizer tokenizer, IChatTemplate template) = HfChatAssets.Load(info.Root, [], MiniMaxM3Bos, MiniMaxM3Eos);
            return GgufLanguageModel.FromWeights(loader.Config, transformer, tokenizer, template, loader);
        }
        catch
        {
            loader.Dispose();
            throw;
        }
    }

    /// <summary>Loads an Ergo directory's decoder, tokenizer and chat template as the model object the transformer slot serves. The MXFP4 experts are views of the mapped stacks; BF16 matrices stay BF16
    /// on a backend that reads them and are widened for the CPU.</summary>
    internal static GgufLanguageModel LoadErgo(HfCheckpointInfo info, bool widenToF32)
    {
        ErgoHfLoader loader = ErgoHfLoader.Load(info.Root, new ErgoLoadOptions { WidenToF32 = widenToF32 });
        GenericTransformer? transformer = null;
        try
        {
            transformer = loader.CreateTransformer();
            (ILlmTokenizer tokenizer, IChatTemplate template) = ErgoTextAssets.Load(info.Root);
            return GgufLanguageModel.FromWeights(loader.Transformer, transformer, tokenizer, template, loader);
        }
        catch
        {
            // The transformer borrows the loader's tensors: it goes first.
            transformer?.Dispose();
            loader.Dispose();
            throw;
        }
    }

    private const string MiniMaxM3Bos = "]~b]";
    private const string MiniMaxM3Eos = "[e~[";

    /// <summary>Checks the text directory before eviction, without reading any tensor payloads.</summary>
    /// <exception cref="HartsyInferenceException">The model_type is not supported or the tokenizer is missing.</exception>
    internal static void RequireSupported(HfCheckpointInfo info, bool streamHy4 = false)
    {
        if (string.Equals(info.ModelType, Ernie5Config.ModelType, StringComparison.Ordinal))
            Ernie5Config.RequireRunnable(info.Root, info.ConfigPath);
        // Refused here, before TextService unloads the model it replaces.
        if (!streamHy4 || !IsHy4Flash(info)) FindHostReferenceFamily(info)?.RequireRunnable?.Invoke(info);
        bool stateful = IsStatefulFamily(info);
        bool miniMax = string.Equals(info.ModelType, MiniMaxM3HfConfigReader.ModelType, StringComparison.Ordinal);
        bool ergo = IsErgo(info);
        if (ergo) RequireErgoRunnable(info);
        bool nanbeige = IsNanbeige(info);
        if (nanbeige) RequireNanbeigeRunnable(info);
        bool inkling = info.ModelType == Inkling2Config.Architecture;
        if (inkling) Inkling2LanguageModel.ReadConfig(info.Root);
        if (!stateful && !miniMax && !ergo && !nanbeige && !inkling && !IsHostReferenceFamily(info))
        {
            throw new HartsyInferenceException(
                $"'{info.Root}' is a Hugging Face checkpoint with model_type '{info.ModelType}', which the Text path cannot load; "
                + "pass a .gguf file instead.");
        }
        if (miniMax && !File.Exists(Path.Combine(info.Root, "chat_template.jinja")))
            throw new HartsyInferenceException($"'{info.Root}' has no chat_template.jinja, which the MiniMax-M3 Text path needs.");
        if (stateful || inkling)
        {
            bool single = string.Equals(info.ModelType, Lfm3Config.ModelType, StringComparison.Ordinal);
            bool hasWeights = single ? File.Exists(Path.Combine(info.Root, "model.safetensors")) : Directory.EnumerateFiles(info.Root, "*.safetensors").Any();
            if (!hasWeights)
                throw new HartsyInferenceException($"'{info.Root}' has no {(single ? "model.safetensors" : "*.safetensors file")}, which the {info.ModelType} Text path needs.");
            if (!inkling && !File.Exists(Path.Combine(info.Root, "chat_template.jinja")))
                throw new HartsyInferenceException($"'{info.Root}' has no chat_template.jinja, which the {info.ModelType} Text path needs.");
        }
        // A Kimi K3.1 directory may carry tiktoken.model instead; RequireKimiK31Runnable has already checked for one of the two.
        // Kimi K3.1 and Qwen4 may carry tiktoken.model instead; their RequireRunnable checks have already looked for their tokenizer.
        if (!IsKimiK31(info) && !IsQwen4(info) && !File.Exists(Path.Combine(info.Root, "tokenizer.json")))
            throw new HartsyInferenceException($"'{info.Root}' has no tokenizer.json, which the Text path needs to build its prompt.");
    }

    /// <summary>Refuses a Nanbeige directory whose config the engine does not implement, that has no weights, or that has no chat template in <c>tokenizer_config.json</c>.</summary>
    private static void RequireNanbeigeRunnable(HfCheckpointInfo info)
    {
        using (System.Text.Json.JsonDocument config = System.Text.Json.JsonDocument.Parse(File.ReadAllText(info.ConfigPath)))
            NanbeigeHfConfigReader.FromHuggingFace(config.RootElement);
        if (!Directory.EnumerateFiles(info.Root, "*.safetensors").Any())
            throw new HartsyInferenceException($"'{info.Root}' has no *.safetensors file, which the nanbeige Text path needs.");
        if (NanbeigeChatTemplate(info.Root) is null)
            throw new HartsyInferenceException($"'{info.Root}' has no chat template (a chat_template.jinja or a chat_template in tokenizer_config.json), which the nanbeige Text path needs.");
    }

    /// <summary>The text of the directory's <c>chat_template.jinja</c> when it has one, else the <c>chat_template</c> string of its <c>tokenizer_config.json</c>, or null when there is neither. transformers reads the
    /// tokenizer config first and then lets a <c>chat_template.jinja</c> replace the template it found (<c>tokenization_utils_base.py</c>, 5.25.1), so the file wins.</summary>
    internal static string? NanbeigeChatTemplate(string root)
    {
        string jinja = Path.Combine(root, "chat_template.jinja");
        if (File.Exists(jinja)) return File.ReadAllText(jinja);
        string path = Path.Combine(root, "tokenizer_config.json");
        if (!File.Exists(path)) return null;
        using System.Text.Json.JsonDocument doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(path));
        return doc.RootElement.TryGetProperty("chat_template", out System.Text.Json.JsonElement t) && t.ValueKind == System.Text.Json.JsonValueKind.String ? t.GetString() : null;
    }

    /// <summary>Loads a Nanbeige directory's looped decoder, tokenizer and chat template as the model object the transformer slot serves. BF16 matrices stay BF16 on a backend that reads them and are widened for the CPU.</summary>
    internal static GgufLanguageModel LoadNanbeige(HfCheckpointInfo info, bool widenToF32)
    {
        NanbeigeHfLoader loader = NanbeigeHfLoader.Load(info.Root, widenToF32);
        GenericTransformer? transformer = null;
        try
        {
            transformer = new GenericTransformer(loader.Config);
            transformer.LoadWeights(loader.Weights, "model");
            (string? bos, string? eos) = HfChatAssets.SpecialTokenLiterals(info.Root);
            ILlmTokenizer tokenizer = HfChatAssets.LoadTokenizer(info.Root, [], bos, eos);
            // llama.cpp's GGUF path and transformers' add_bos_token both put exactly one BOS in front of a prompt; the template renders its own leading literal.
            IChatTemplate template = new JinjaChatTemplate(NanbeigeChatTemplate(info.Root)!, prependBos: true, hfWhitespace: true);
            return GgufLanguageModel.FromWeights(loader.Config, transformer, tokenizer, template, loader);
        }
        catch
        {
            transformer?.Dispose();
            loader.Dispose();
            throw;
        }
    }

    /// <summary>Refuses an Ergo directory the Text path cannot run for a reason visible without reading a weight: a config the engine does not implement (a layout refused by name), no shard index, or
    /// no tokenizer, chat template or reply markers.</summary>
    private static void RequireErgoRunnable(HfCheckpointInfo info)
    {
        ErgoHfConfig.Load(info.ConfigPath);
        if (info.IndexPath is null)
            throw new HartsyInferenceException($"'{info.Root}' has no model.safetensors.index.json, which the Ergo Text path needs to find its shards.");
        foreach (string file in new[] { "tokenizer.json", "chat_template.jinja", "tokenizer_config.json" })
            if (!File.Exists(Path.Combine(info.Root, file)))
                throw new HartsyInferenceException($"'{info.Root}' has no {file}, which the Ergo Text path needs.");
        if (ControlTokenMarkers.FromTokenizerConfig(File.ReadAllText(Path.Combine(info.Root, "tokenizer_config.json"))) is null)
            throw new HartsyInferenceException($"'{info.Root}' has a tokenizer_config.json without a response_template; the Ergo Text path parses replies by its markers.");
    }

    /// <summary>Refuses a Maxwell directory whose config does not parse or that has no chat template, which the Maxwell Text path needs.</summary>
    private static void RequireMaxwellRunnable(HfCheckpointInfo info)
    {
        MaxwellConfig.Parse(File.ReadAllText(info.ConfigPath));
        if (!File.Exists(Path.Combine(info.Root, "chat_template.jinja")))
            throw new HartsyInferenceException($"'{info.Root}' has no chat_template.jinja, which the Maxwell Text path needs.");
    }

    /// <summary>Refuses a glm5_next directory whose config is not one the engine builds or that has no chat template.</summary>
    private static void RequireGlm5NextRunnable(HfCheckpointInfo info)
    {
        Glm5NextTextModel.ReadConfig(info.ConfigPath);
        if (!File.Exists(Path.Combine(info.Root, "chat_template.jinja")))
            throw new HartsyInferenceException($"'{info.Root}' has no chat_template.jinja, which the Sage S2.1 Flash Text path needs.");
    }

    /// <summary>Refuses a Kimi K3.1 directory the Text path cannot read before any weight is opened. The tokenizer is tokenizer.json or, when that is absent,
    /// tiktoken.model; the template is chat_template.jinja or, on a tiktoken.model checkpoint, the built-in XTML template.</summary>
    /// <exception cref="HartsyInferenceException">The shard index is missing, the directory has neither tokenizer file, or it has tokenizer.json without a chat template.</exception>
    private static void RequireKimiK31Runnable(HfCheckpointInfo info)
    {
        if (info.IndexPath is null)
            throw new HartsyInferenceException($"'{info.Root}' has no model.safetensors.index.json, which the Kimi K3.1 Text path needs to find its shards.");
        bool hasTokenizerJson = File.Exists(Path.Combine(info.Root, "tokenizer.json"));
        bool hasTiktoken = File.Exists(Path.Combine(info.Root, KimiK31Tokenizer.TiktokenFile));
        if (!hasTokenizerJson && !hasTiktoken)
            throw new HartsyInferenceException($"'{info.Root}' has no tokenizer.json or tiktoken.model, which the Kimi K3.1 Text path needs to build its prompt.");
        if (hasTokenizerJson && !File.Exists(Path.Combine(info.Root, "chat_template.jinja")))
            throw new HartsyInferenceException($"'{info.Root}' has no chat_template.jinja, which the Kimi K3.1 Text path needs.");
    }
}

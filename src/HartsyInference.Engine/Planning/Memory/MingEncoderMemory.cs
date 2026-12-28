using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Features;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Minimum private allocations retained by MingTextEncoder on every backend. The mapper
/// decodes flattened expert stacks once and splits them into views. The connector stays packed.
/// Tokenizer objects, transformer setup and prompt workspaces are outside this lower bound.</summary>
internal static class MingEncoderMemory
{
    private const string Phase = "Ming-Image Ling encoder conversion";

    private static string PathFor(MemoryEstimateRequest request) =>
        request.Components?.Ling ?? ModelDownloader.TargetPath(SideModels.MingImageTextEncoder02Int8ConvRot);

    /// <summary>The CUDA preload guard can defer individual uploads. A DiT-only estimate does
    /// not prove the Ling weights stay on the device, even on a single-GPU placement.</summary>
    internal static MemoryPolicy Budget(MemoryPolicy memory, bool usesGpu)
    {
        if (usesGpu && (!memory.AllowsCpuOffload || memory.Mode == "gpu"))
            throw new NotSupportedException("Ming-Image cannot guarantee resident GPU execution. Ling may upload weights "
                + "from the host during encoding. Use Auto with CPU offload allowed to permit these transfers.");
        MemoryPolicy resolved = RecipeMemoryAdmission.RecipeBudget(memory);
        if (!usesGpu) return resolved with { VramLimit = null, VramReserve = null };
        return resolved.VramReserveBytes == 0 ? resolved with { VramReserve = null } : resolved;
    }

    /// <summary>Refuse a known shortfall before evicting any pipelines. The actual conversion
    /// acquires its own lease later, after resolving the package, with fresh telemetry.</summary>
    internal static void Preflight(MemoryEstimateRequest request, PartialHostAdmission? loaded,
        Func<HostMemoryReading> probe, bool usesGpu, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        MemoryPolicy budget = Budget(request.Memory ?? new(), usesGpu);
        if (loaded is null && request.Components?.Ling is null && !File.Exists(PathFor(request))) return;
        PartialHostAdmission admission = loaded ?? Read(PathFor(request));
        if (admission.Weights.OwnedBytes == 0) return;
        admission.Reserve(loaded.HasValue ? default : probe(), budget, cancel, loaded.HasValue)?.Dispose();
    }

    internal static MemoryFit Preview(MemoryEstimateRequest request, PartialHostAdmission? loaded,
        HostMemoryReading machine, MemoryPolicy memory, VramTier tier, bool usesGpu)
    {
        MemoryPolicy budget = Budget(memory, usesGpu);
        PartialHostAdmission admission;
        try
        {
            admission = loaded ?? Read(PathFor(request));
        }
        catch (Exception error) when (error is not (OutOfMemoryException or OperationCanceledException))
        {
            return new MemoryFit
            {
                EffectiveTier = tier, Verdict = MemoryFitVerdict.Unknown,
                Reason = RecipeMemoryAdmission.MissingComponent("the Ming-Image Ling encoder"),
            };
        }
        string state = loaded.HasValue ? "retains" : "needs";
        string reason = $"The Ming-Image Ling encoder {state} at least {MemoryReservation.Size(admission.Weights.OwnedBytes)} "
            + "of private RAM. The full generation peak is unknown.";
        MemoryFit fit = admission.Preview(machine, budget, tier, loaded.HasValue, reason);
        if (fit.Verdict != MemoryFitVerdict.Infeasible) return fit;
        string failure = $"The {Phase} exceeds the budget. {fit.Reason}";
        return fit with { Reason = failure, Host = fit.Host! with { Reason = failure } };
    }

    /// <summary>Read only metadata and grouped quantization descriptors. Never fetch model files.</summary>
    internal static PartialHostAdmission Read(string path)
    {
        IReadOnlyDictionary<string, SafeTensorDescriptor> raw = CheckpointHeader.Read(path).Descriptors;
        return Measure(raw, GroupedInt8HeaderView.Apply(path, Decoder(raw)));
    }

    /// <summary>Repeat the measurement on the exact mapped input to the converter, even if the
    /// checkpoint on disk has changed since a preview or the pipeline's construction.</summary>
    internal static PartialHostAdmission Read(CheckpointSource source)
    {
        IReadOnlyDictionary<string, SafeTensorDescriptor> raw = source.Header.Descriptors;
        return Measure(raw, GroupedInt8HeaderView.Apply(Decoder(raw),
            blob => source.Weights[blob.Name].AsReadOnlySpan<byte>().ToArray(), source.Path));
    }

    private static Dictionary<string, SafeTensorDescriptor> Decoder(IReadOnlyDictionary<string, SafeTensorDescriptor> raw) =>
        raw.Where(static pair => BailingMoeV2CheckpointMapper.Classify(pair.Key) == BailingMoeV2CheckpointMapper.KeyKind.Text)
            .ToDictionary(static pair => pair.Key, static pair => pair.Value, StringComparer.Ordinal);

    /// <summary>LoadWeightsNoLmHead widens the embedding table. Both stacks widen norms and
    /// attention biases. The named MoE routers also retain host vectors for their correction biases.
    /// Use logical shapes for any tensor already decoded from grouped storage.</summary>
    private static long TransformerCopies(IReadOnlyDictionary<string, SafeTensorDescriptor> raw, GroupedInt8Header decoder)
    {
        long total = 0;
        void Add(string key, bool hostVector = false)
        {
            if (!decoder.Descriptors.TryGetValue(key, out SafeTensorDescriptor? tensor) && !raw.TryGetValue(key, out tensor)) return;
            checked
            {
                long bytes = tensor.Shape.ElementCount * sizeof(float);
                if (tensor.DType != DType.F32) total += bytes;
                if (hostVector) total += bytes;
            }
        }

        void Body(string prefix, TransformerConfig config)
        {
            Add($"{prefix}.norm.weight");
            for (int i = 0; i < config.NumLayers; i++)
            {
                string layer = $"{prefix}.layers.{i}";
                Add($"{layer}.input_layernorm.weight");
                Add($"{layer}.post_attention_layernorm.weight");
                if (config.QkNorm)
                {
                    Add($"{layer}.attention.q_norm.weight");
                    Add($"{layer}.attention.k_norm.weight");
                }
                if (config.AttentionBias)
                {
                    Add($"{layer}.self_attn.q_proj.bias");
                    Add($"{layer}.self_attn.k_proj.bias");
                    Add($"{layer}.self_attn.v_proj.bias");
                    Add($"{layer}.self_attn.o_proj.bias");
                }
                if (!config.IsMoeLayer(i) || config.Moe?.RouterNames is not { } names) continue;
                foreach (string name in names)
                {
                    Add($"{layer}.mlp.{name}.proj.weight");
                    Add($"{layer}.mlp.{name}.expert_bias", hostVector: true);
                }
            }
        }

        Add("thinker.embed_tokens.weight");
        Body("thinker", BailingMoeV2ConfigFactory.MingImageTextEncoder);
        Body("connector", TransformerConfig.Qwen2_5_1_5B);
        return total;
    }

    private static PartialHostAdmission Measure(IReadOnlyDictionary<string, SafeTensorDescriptor> raw, GroupedInt8Header decoder)
    {
        long decoded = decoder.DecodedWeights.Sum(key => decoder.Descriptors[key].ByteLength);
        long mapped = raw.Values.Sum(static tensor => tensor.ByteLength);
        long projections = 0;
        checked
        {
            foreach (string name in MingTextEncoder.RequiredInputs)
            {
                if (name == "tokenizer_json" || !raw.TryGetValue(name, out SafeTensorDescriptor? tensor)) continue;
                long bytes = tensor.Shape.ElementCount * sizeof(float);
                if (tensor.DType != DType.F32) projections += bytes;
                // HostF32 also returns a managed copy, even for an already-F32 input.
                if (name == "query_tokens") projections += bytes;
            }
        }
        long transformer = TransformerCopies(raw, decoder);
        long owned = checked(decoded + projections + transformer);
        HostMemoryEstimate weights = new()
        {
            OwnedBytes = owned, StagedBytes = owned, MappedBytes = mapped, Declared = false,
            Parts = [
                new HostMemoryPart("Ling checkpoint", 0, mapped),
                new HostMemoryPart("Ling decoded weights", decoded, 0, Firm: true),
                new HostMemoryPart("Ling and connector F32 copies", transformer, 0, Firm: true),
                new HostMemoryPart("Ling projectors and query tokens", projections, 0, Firm: true),
            ],
        };
        return new PartialHostAdmission("Ming-Image", weights, 0, Phase, UnknownDevicePeak: true);
    }
}

using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Services;

public sealed partial class EmbeddingService
{
    // Embeddings use the ordinary GGUF decoder, never the looped executor or a vision sidecar.
    private static CpuTransformerProfile? ReadProfile(string path, IBackend backend)
    {
        if (!backend.Device.IsCpu || backend.Capabilities.SupportsQuantized || !TextService.IsGgufCheckpoint(path))
            return null;
        using GgufLoader probe = new();
        probe.Load(path, reuseHeaders: true);
        string architecture = probe.Metadata.GetString("general.architecture") ?? "";
        if (!CpuTransformerProfile.Handles(architecture) || architecture == "nanbeige") return null;
        try { return CpuTransformerProfile.Read(probe); }
        catch (NotSupportedException) { return null; } // Extra tensors can be valid, but invalidate the load estimate.
    }

    private static PartialHostAdmission Admission(CpuTransformerProfile profile) =>
        new("CPU decoder embedding", new HostMemoryEstimate
        {
            OwnedBytes = profile.Execution,
            StagedBytes = profile.Execution,
            MappedBytes = profile.Mapped,
            Declared = false,
            Parts = [],
        }, 0, null, UnknownDevicePeak: false);

    private MemoryPolicy ResolvePolicy(MemoryPolicy? request)
    {
        MemoryPolicy policy = MemoryPolicy.Resolve(_engine.MemoryPolicy, request);
        return policy.RamReserveBytes == 0 ? policy with { RamReserve = null } : policy;
    }

    private MemoryReservation? ReserveWeights(CpuTransformerProfile profile, MemoryPolicy policy, bool cached, CancellationToken cancel)
    {
        // A hard limit counts even an existing model. Otherwise live readings already
        // exclude its copies, and only an uncached model needs a new commitment.
        if (RecipeMemoryAdmission.HostBound(policy))
            return Admission(profile).Reserve(_engine.HostMemoryProbe(), policy, cancel, cached);
        return cached ? null : MemoryReservation.AcquireHost(_engine.HostMemoryProbe, profile.Execution, cancel);
    }

    // Each string gets a fresh fixed-capacity F32 KV cache. Only one forward runs at a time.
    // There is no logit projection, sampling, generation allowance or retained prefix cache.
    internal static long ForwardBytes(CpuTransformerProfile weights, int tokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(tokens);
        checked
        {
            long scratch = Math.Max(tokens * weights.PrefillPerToken, weights.RoutedPeakBytes(tokens));
            return tokens * weights.KvPerRow + Math.Max(scratch, (long)(tokens + 1) * weights.HiddenSize * sizeof(float));
        }
    }

    internal MemoryFit? PreviewMemory(ModelSpec spec, MemoryEstimateRequest request, CancellationToken cancel)
    {
        if (spec.LocalPath is not { Length: > 0 } path || VisionService.DinoEmbedding(spec) is not null
            || BackendFactory.Kind(_engine.BackendSelector) is not ("cpu" or "auto")) return null;
        _execution.Wait(cancel);
        try
        {
            PrimaryModelAdmission.Validate(_engine, Modality.Embedding, request.Memory, preview: true, deferBackend: true,
                vram: request.Vram, profiledCpu: true);
            if (_engine.PrimaryIsGpu) return null;
            IBackend backend = _engine.Backend;
            if (!backend.Device.IsCpu) return null;
            MemoryPolicy policy = ResolvePolicy(request.Memory);
            bool cached = _models.TryGetValue(path, out IDecoder? model);
            CpuTransformerProfile? profile = cached ? (model as Decoder)?.Profile : ReadProfile(path, backend);
            if (profile is not { } weights) return null;
            const string reason = "CPU decoder embedding weights only. KV and prefill depend on each tokenized input and are checked before encoding.";
            MemoryFit fit = Admission(weights).Preview(_engine.HostMemoryProbe(), policy,
                VramPolicyRegistry.Resolve(backend, null).Tier, cached, reason);
            return fit with
            {
                Estimate = new MemoryEstimate
                {
                    FamilyId = weights.Architecture!,
                    Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                    Phases = [new MemoryPhase(MemoryComponent.LanguageModel, checked(weights.Mapped + weights.Execution), 0, 0, false)],
                },
            };
        }
        finally { _execution.Release(); }
    }
}

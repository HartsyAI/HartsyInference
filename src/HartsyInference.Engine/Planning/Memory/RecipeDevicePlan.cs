using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Cuda;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Recipes;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>The phases owned by each device. Moving a component removes its weights and workspace
/// from the primary. CFG and context ranks replicate denoiser weights on every participating device.</summary>
internal sealed record RecipeDevicePlan(MemoryEstimate Primary, IReadOnlyDictionary<string, MemoryEstimate> Secondary)
{
    /// <summary>Share one phase timeline for roles on the same GPU. A repeated selector is not extra capacity.</summary>
    internal static RecipeDevicePlan Create(MemoryEstimate estimate, PlacementConfig placement, MemoryCapabilities capabilities,
        string primary, Func<string, MemoryEstimate>? estimateForDevice = null)
    {
        Dictionary<string, MemoryEstimate> secondary = new(StringComparer.OrdinalIgnoreCase);
        if (placement.IsSingle) return new RecipeDevicePlan(estimate, secondary);
        Dictionary<string, HashSet<MemoryComponent>> roles = new(StringComparer.OrdinalIgnoreCase);
        string key = BackendFactory.CanonicalDeviceKey(primary);
        void Assign(string? selector, MemoryComponent component)
        {
            if (!RecipeMemoryAdmission.IsOtherDevice(key, selector)) return;
            string device = BackendFactory.CanonicalDeviceKey(selector);
            if (!BackendFactory.IsDeviceKind(BackendFactory.Kind(device))) return;
            // Preserve an unpinned selector so EnsureBackend reuses the ranked device that the recipe opened.
            if (BackendFactory.Kind(device) == "vulkan" && !BackendFactory.HasExplicitOrdinal(selector))
                device = selector!;
            if (!roles.TryGetValue(device, out HashSet<MemoryComponent>? assigned))
                roles[device] = assigned = [];
            assigned.Add(component);
        }
        if (capabilities.HasFlag(MemoryCapabilities.ComponentPlacement))
        {
            Assign(placement.TextEncoderDevice, MemoryComponent.TextEncoder);
            if (!capabilities.HasFlag(MemoryCapabilities.TextEncoderOnly)) Assign(placement.VaeDevice, MemoryComponent.Vae);
        }
        if (capabilities.HasFlag(MemoryCapabilities.CfgParallel))
            Assign(placement.CfgParallelDevice, MemoryComponent.Denoiser);
        if (capabilities.HasFlag(MemoryCapabilities.ContextParallel) && placement.ContextParallelDevices.Count == 2)
        {
            string[] ranks = placement.ContextParallelDevices.Select(BackendFactory.CanonicalDeviceKey).ToArray();
            if (ranks[0] == key && ranks.Distinct().Count() == ranks.Length)
                foreach (string rank in ranks.Skip(1)) Assign(rank, MemoryComponent.Denoiser);
        }
        foreach ((string device, HashSet<MemoryComponent> assigned) in roles)
        {
            MemoryEstimate target = estimateForDevice?.Invoke(device) ?? estimate;
            // The primary may release its UNet at decode while the negative branch remains cached.
            // A VAE or warm encoder on that same secondary must fit beside the replica.
            bool pinned = assigned.Contains(MemoryComponent.Denoiser) && capabilities.HasFlag(MemoryCapabilities.ResidentCfgReplica);
            secondary.Add(device, target with
            {
                Phases = [.. target.Phases.Where(phase => assigned.Contains(phase.Component))],
                RetainDenoiser = target.RetainDenoiser || pinned,
            });
        }
        Func<MemoryComponent, bool> local = OnPrimary(placement, capabilities, key);
        return new RecipeDevicePlan(estimate with { Phases = [.. estimate.Phases.Where(phase => local(phase.Component))] }, secondary);
    }

    /// <summary>Phases for which the primary has to provide memory, even with secondary devices configured.</summary>
    internal static Func<MemoryComponent, bool> OnPrimary(PlacementConfig placement, MemoryCapabilities capabilities, string primary)
    {
        if (!capabilities.HasFlag(MemoryCapabilities.ComponentPlacement)) return static _ => true;
        bool textEncoderAway = RecipeMemoryAdmission.IsOtherDevice(primary, placement.TextEncoderDevice);
        bool vaeAway = !capabilities.HasFlag(MemoryCapabilities.TextEncoderOnly)
            && RecipeMemoryAdmission.IsOtherDevice(primary, placement.VaeDevice);
        return component => component switch
        {
            MemoryComponent.TextEncoder => !textEncoderAway,
            MemoryComponent.Vae => !vaeAway,
            _ => true,
        };
    }

    /// <summary>Only blocks can leave the primary on a sharded path. Retain activations and the local components
    /// when the loader has not provided an exact block range yet.</summary>
    internal MemoryEstimate ForAdmission(bool sharded) => !sharded ? Primary : Primary with
    {
        Phases = [.. Primary.Phases.Select(static phase => phase.Component == MemoryComponent.Denoiser
            ? phase with { WeightBytes = 0, StreamFloorWeightBytes = 0 } : phase)],
    };

    internal static bool RunsOnCpu(string? selector, bool primaryCpu) =>
        string.IsNullOrWhiteSpace(selector) ? primaryCpu : BackendFactory.CanonicalDeviceKey(selector) == "cpu";

    /// <summary>A GPU primary can still run CLIP or VAE on CPU. An ignored role always stays with the primary.</summary>
    internal static long CpuWorkingBytes(MemoryEstimate estimate, PlacementConfig placement, MemoryCapabilities capabilities,
        bool primaryCpu)
    {
        bool canMove = capabilities.HasFlag(MemoryCapabilities.ComponentPlacement);
        bool OnCpu(MemoryComponent component) => component switch
        {
            MemoryComponent.TextEncoder when canMove => RunsOnCpu(placement.TextEncoderDevice, primaryCpu),
            MemoryComponent.Vae when canMove && !capabilities.HasFlag(MemoryCapabilities.TextEncoderOnly) => RunsOnCpu(placement.VaeDevice, primaryCpu),
            _ => primaryCpu,
        };
        return estimate.Phases.Where(phase => OnCpu(phase.Component))
            .Select(static phase => phase.ActivationBytes).DefaultIfEmpty().Max();
    }

    internal static long WorkingBytes(MemoryEstimate estimate) =>
        estimate.Phases.Select(static phase => phase.ActivationBytes).DefaultIfEmpty().Max();

    /// <summary>Use current readings without opening an additional logical device in a preview.</summary>
    internal static long? ProbeRoom(string selector, Func<int, GpuTopologyInfo?> probe)
    {
        if (BackendFactory.Kind(selector) != "cuda" || probe(BackendFactory.ParseOrdinal(selector)) is not GpuTopologyInfo gpu
            || gpu.TotalMemoryBytes <= 0) return null;
        long free = Math.Min(gpu.FreeMemoryBytes, gpu.PhysicalFreeBytes ?? long.MaxValue);
        return Math.Max(0, Math.Min(free, gpu.TotalMemoryBytes) - PlacementPlanner.PerDeviceReserveBytes);
    }

    /// <summary>Only the primary can choose automatic denoiser streaming here. Auxiliary ranks must hold their own weights.</summary>
    internal IEnumerable<MemoryClaim> SecondaryClaims(VramPolicy policy, Func<string, (string Key, long? Room)> read, bool activationsOnly)
    {
        foreach ((string selector, MemoryEstimate estimate) in Secondary)
        {
            long bytes = activationsOnly ? WorkingBytes(estimate) : estimate.PeakBytes(policy.PhaseUnload != LeverState.Off, static _ => true);
            if (bytes == 0) continue;
            (string key, long? room) = read(selector);
            yield return new MemoryClaim(key, bytes, room);
        }
    }
}

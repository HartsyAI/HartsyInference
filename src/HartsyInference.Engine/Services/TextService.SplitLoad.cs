using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    /// <summary>Keep stage backends private until the entire split has passed admission and preload.
    /// The caller owns the reservation. On success it also owns all the returned backends.</summary>
    internal static LlmPlacement OpenSplitStages(IReadOnlyList<LlmStagePlan> plan, int layers, Func<string, IBackend> open,
        TextPlacement? selected, MemoryReservation? reservation, CancellationToken cancel, Action<IReadOnlyList<LlmStage>> prepare)
    {
        List<LlmStage> stages = new(plan.Count);
        try
        {
            foreach (LlmStagePlan range in plan)
            {
                cancel.ThrowIfCancellationRequested();
                stages.Add(new LlmStage(open(range.Device), range.StartLayer, range.EndLayer));
            }
            LlmPlacement placement = new(stages);
            placement.RequireCovers(layers, nameof(plan));
            cancel.ThrowIfCancellationRequested();
            if (selected is not null)
            {
                ArgumentNullException.ThrowIfNull(reservation);
                if (selected.DeviceBudgets is not { } budgets || budgets.Count != stages.Count)
                    throw new InvalidOperationException("A planned split needs a device budget for every stage.");

                // The host conversion and opening every context can consume the original margin. Check all
                // backends before uploading even the first stage. The lease already includes any extra reserve.
                for (int i = 0; i < stages.Count; i++)
                {
                    IBackend backend = stages[i].Backend;
                    string key = budgets[i].Device;
                    if (!string.Equals(backend.DeviceKey, key, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidOperationException($"Split stage {i} opened on {backend.DeviceKey} but reserved {key}.");
                    DeviceMemoryUsage usage = backend.GetDeviceMemoryUsage();
                    long free = MemoryDeviceInventory.ConstrainFree(backend, usage.FreeBytes);
                    if (UsableDeviceBytes(usage with { FreeBytes = free }) is not long room)
                        throw new NotSupportedException($"Cannot verify memory on {key} after opening the split backend.");
                    reservation.Recheck(key, room);
                }
            }
            cancel.ThrowIfCancellationRequested();
            prepare(stages);
            return placement;
        }
        catch
        {
            foreach (LlmStage stage in stages) DisposeFailedStage(stage.Backend);
            throw;
        }
    }

    private static void DisposeFailedStage(IBackend backend)
    {
        try { backend.Dispose(); }
        catch (Exception error) { Logs.Debug($"[TextService] Disposing an incomplete backend failed: {error.Message}"); }
    }
}

using System.Text.Json;
using System.Text.Json.Serialization;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Services;

namespace HartsyInference.API.Endpoints;

/// <summary>Non-mutating memory previews and server inventory.</summary>
internal static class MemoryEndpoints
{
    /// <summary>Map planner and inventory endpoints under the existing authorization rules.</summary>
    internal static void MapMemoryEndpoints(this WebApplication app)
    {
        app.MapGet("/admin/memory/devices", (MemoryPolicy policy) =>
            Results.Json(MemoryDeviceInventory.Read(policy), MemoryJsonContext.Default.MemoryDeviceInventory));

        app.MapGet("/admin/memory/policy", (MemoryPolicy policy) =>
            Results.Json(policy, MemoryJsonContext.Default.MemoryPolicy));

        app.MapPost("/v1/native/memory/plan", async (MemoryPlanRequest req, IInferenceEngine engine,
            InferenceQueue queue, CancellationToken ct) =>
        {
            ModelSpec? spec = null;
            try
            {
                MemoryEstimateRequest estimate = req.ToEstimate();
                spec = req.Modality == Modality.Mesh
                    ? MeshEndpoints.ResolveMesh(req.Model, req.ModelPath)
                    : ModelResolver.Resolve(req.Model, req.ModelPath, req.Modality);
                MemoryFit fit = await queue.EnqueueAsync(() => engine.MemoryEstimation.AssessAsync(spec, estimate, ct), ct);
                return Results.Json(fit, MemoryJsonContext.Default.MemoryFit);
            }
            catch (InvalidDataException) when (spec is { Modality: Modality.Vision } && VisionService.IsDinoImageEncoder(spec))
            {
                return VisionEndpoints.InvalidDinoCheckpoint();
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });
    }
}

/// <summary>Memory responses use the same camel-case names and string enums as the native routes.</summary>
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, UseStringEnumConverter = true)]
[JsonSerializable(typeof(MemoryFit))]
[JsonSerializable(typeof(MemoryDeviceInventory))]
[JsonSerializable(typeof(MemoryPolicy))]
internal sealed partial class MemoryJsonContext : JsonSerializerContext;

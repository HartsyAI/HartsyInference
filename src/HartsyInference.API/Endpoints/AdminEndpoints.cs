using HartsyInference.API;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Services;
using Microsoft.Extensions.DependencyInjection;

using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Memory.Host;

namespace HartsyInference.API.Endpoints;

/// <summary>Model catalog, disk cache, resident-model, and backend/queue admin endpoints.</summary>
public static class AdminEndpoints
{
    /// <summary>Maps every <c>/admin/*</c> route.</summary>
    public static void MapAdminEndpoints(this WebApplication app)
    {
        app.MapGet("/admin/catalog", (string? modality) =>
        {
            if (string.IsNullOrWhiteSpace(modality))
                return Results.Ok(ModelCatalog.All);
            if (!Modalities.TryParse(modality, out Modality parsed))
            {
                return HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status400BadRequest, $"Unknown modality '{modality}'.", "invalid_request_error");
            }
            return Results.Ok(ModelCatalog.ForModality(parsed));
        });

        // Deployments: a named model loaded onto a device. GET lists them, POST loads one (and waits for the load), DELETE unloads one.
        app.MapGet("/admin/deployments", (IInferenceEngine engine) => Results.Ok(new DeploymentListResponse
        {
            Deployments = [.. engine.Text.Deployments.Select(DeploymentDto.From)],
        }));

        app.MapPost("/admin/deployments", async (DeployRequest req, IInferenceEngine engine, CancellationToken ct) =>
        {
            if (string.IsNullOrWhiteSpace(req.DeploymentId) || string.IsNullOrWhiteSpace(req.Model))
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest,
                    "Fields 'deployment_id' and 'model' are required.", "invalid_request_error");
            }
            // A device no backend knows would load onto a CPU slot without a word, so it is refused before anything loads.
            if (!string.IsNullOrWhiteSpace(req.Device) && !BackendFactory.IsValidSelector(req.Device.Trim().ToLowerInvariant()))
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest,
                    $"Unknown device '{req.Device}'. Valid: {string.Join(", ", BackendFactory.ValidSelectors)} " +
                    "(device backends also accept ':{ordinal}', e.g. cuda:1).", "invalid_request_error");
            }
            try
            {
                ModelSpec spec = ModelResolver.Resolve(req.Model, modelPathArg: null, Modality.Text);
                DeploymentStatus status = await engine.Text.DeployAsync(new DeploymentRequest
                {
                    DeploymentId = req.DeploymentId,
                    Model = spec,
                    Device = req.Device?.Trim().ToLowerInvariant(),
                    Memory = req.Memory,
                }, ct);
                return Results.Ok(DeploymentDto.From(status));
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
        });

        // Unloads by deployment, not by device: a deployment another one replaced frees nothing, so deleting it can never unload its replacement.
        app.MapDelete("/admin/deployments/{deploymentId}", (string deploymentId, IInferenceEngine engine) =>
        {
            DeploymentUnloadOutcome outcome;
            try
            {
                outcome = engine.Text.UnloadDeployment(deploymentId);
            }
            catch (Exception ex)
            {
                return GenerationErrors.Map(ex);
            }
            return outcome switch
            {
                DeploymentUnloadOutcome.Unloaded => Results.Ok(new DeploymentUnloadResponse { DeploymentId = deploymentId, Unloaded = true }),
                DeploymentUnloadOutcome.AlreadyGone => Results.Ok(new DeploymentUnloadResponse
                {
                    DeploymentId = deploymentId,
                    Unloaded = false,
                    Reason = "The deployment does not hold its device: it is still loading, another deployment replaced its model, or it was unloaded or never loaded.",
                }),
                DeploymentUnloadOutcome.TimedOut => HartsyInferenceServiceExtensions.Problem(StatusCodes.Status409Conflict,
                    $"Requests on deployment '{deploymentId}' did not finish in time, so its model stays loaded and serving. Retry the unload.", "conflict_error"),
                _ => HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound,
                    $"'{deploymentId}' is not a known deployment.", "invalid_request_error"),
            };
        });

        app.MapGet("/admin/capacity", (IInferenceEngine engine) => Results.Ok(new DeploymentCapacityResponse
        {
            Deployments = [.. engine.Text.Deployments.Select(d => CapacityDto.For(d, engine.Text.Capacity(d.DeploymentId)))],
        }));

        // The host memory now, and the residency plan each loaded text model was admitted under: its verdict, the ledger reservations and each component's placement.
        static IResult Models(IInferenceEngine engine) => Results.Ok(new MemoryStatsResponse
        {
            HostAvailableBytes = HostMemoryInfo.AvailableBytes(),
            Models = [.. engine.Text.LoadedResidency.Select(LoadedModelMemoryDto.For)],
            Placements = [.. engine.Text.LoadedPlacements.Select(LoadedModelPlacementDto.For)],
            LoadedPipelineKeys = engine.LoadedPipelineKeys,
        });
        app.MapGet("/admin/memory", Models);
        app.MapGet("/admin/memory/models", Models);

        // The text model packages under a directory in the models root, discovered from disk; `root` defaults to its llm folder. Nothing is loaded.
        app.MapGet("/admin/packages", (string? root) => PackageListing.Respond(root));

        app.MapGet("/admin/models", (IInferenceEngine engine) =>
            Results.Ok(new { loaded = engine.LoadedPipelineKeys }));

        // Standard-download families only (image/video/3D/most LLM catalog entries). Audio-cache-backed models
        // (TTS/STT/music/voice-convert/fx) self-download through AudioModelCache during generation instead — see
        // ModelAcquisition.EnsureAudioAssetsPresent in the CLI for the same distinction.
        app.MapPost("/admin/models/pull", async (PullModelRequest req, CancellationToken ct) =>
        {
            if (string.IsNullOrWhiteSpace(req.Model))
            {
                return HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status400BadRequest, "Field 'model' is required.", "invalid_request_error");
            }

            CatalogEntry? entry = ModelCatalog.Find(req.Model);
            if (entry is null)
            {
                return HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status404NotFound, $"'{req.Model}' is not a catalog id.", "invalid_request_error");
            }
            if (entry.Assets.Count == 0)
                return Results.Ok(new { model = entry.Id, pulled = false, reason = "no preset assets for this catalog entry" });

            if (!string.IsNullOrWhiteSpace(req.Variant))
            {
                CatalogVariant variant;
                try
                {
                    variant = ModelDownloader.FindVariant(entry, req.Variant);
                }
                catch (ArgumentException ex)
                {
                    return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound, ex.Message, "invalid_request_error");
                }
                int absent = ModelDownloader.VariantAssets(entry, variant.Id).Count(a => !File.Exists(ModelDownloader.TargetPath(a)));
                if (absent == 0)
                    return Results.Ok(new { model = entry.Id, variant = variant.Id, pulled = false, reason = "already present" });
                try
                {
                    await ModelDownloader.DownloadVariantAsync(entry, variant.Id, onProgress: null, ct);
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status502BadGateway, ex.Message, "download_error");
                }
                return Results.Ok(new { model = entry.Id, variant = variant.Id, pulled = true, files = absent });
            }

            IReadOnlyList<ModelAsset> missing = ModelDownloader.MissingAssets(entry);
            if (missing.Count == 0)
                return Results.Ok(new { model = entry.Id, pulled = false, reason = "already present" });

            try
            {
                await ModelDownloader.DownloadAsync(missing, onProgress: null, ct);
            }
            catch (Exception ex)
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status502BadGateway, ex.Message, "download_error");
            }

            return Results.Ok(new { model = entry.Id, pulled = true, files = missing.Count });
        });

        // Offline quantization. Deliberately synchronous and blocking rather than a background job: a caller that
        // gets 200 has a finished file on disk, and a multi-GB write that reports success before it is durable is
        // the sort of thing nobody notices until the file is loaded.
        app.MapPost("/admin/models/quantize", (QuantizeModelRequest req, CancellationToken ct) =>
        {
            if (string.IsNullOrWhiteSpace(req.ModelPath) || string.IsNullOrWhiteSpace(req.Out))
            {
                return HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status400BadRequest, "Fields 'modelPath' and 'out' are required.", "invalid_request_error");
            }
            if (!QuantizeFormats.TryGetValue(req.Format, out QuantizationTargetKind kind))
            {
                return HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status400BadRequest,
                    $"Unknown format '{req.Format}'. Known: {string.Join(", ", QuantizeFormats.Keys)}.",
                    "invalid_request_error");
            }
            GgufQuantPolicy? policy = null;
            if (kind == QuantizationTargetKind.Gguf && !QuantizePolicies.TryGetValue(req.Quant, out policy))
            {
                return HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status400BadRequest,
                    $"Unknown quant '{req.Quant}'. Known: {string.Join(", ", QuantizePolicies.Keys)}.",
                    "invalid_request_error");
            }
            try
            {
                QuantizationReport report = CheckpointQuantizer.Quantize(new QuantizationJob
                {
                    SourcePath = req.ModelPath,
                    OutputPath = req.Out,
                    Target = new QuantizationTarget(kind, policy),
                    Architecture = req.Architecture,
                    Overwrite = req.Overwrite,
                }, ct);
                return Results.Ok(new
                {
                    output = req.Out,
                    tensors = report.TensorCount,
                    quantized = report.QuantizedCount,
                    sourceBytes = report.SourceBytes,
                    outputBytes = report.OutputBytes,
                });
            }
            catch (FileNotFoundException ex)
            {
                return HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status404NotFound, ex.Message, "invalid_request_error");
            }
            catch (Exception ex) when (ex is HartsyInferenceException or NotSupportedException)
            {
                return HartsyInferenceServiceExtensions.Problem(
                    StatusCodes.Status400BadRequest, ex.Message, "invalid_request_error");
            }
        });

        app.MapGet("/admin/cache", (HartsyInferenceServerOptions options) =>
        {
            ModelCacheStore cache = OpenCache(options);
            List<ModelInfo> entries = [.. cache.CachedModelIds.Select(cache.Get).OfType<ModelInfo>()];
            return Results.Ok(new { directory = cache.CacheDirectory, models = entries });
        });

        app.MapDelete("/admin/cache/{id}", (string id, HartsyInferenceServerOptions options) =>
        {
            ModelCacheStore cache = OpenCache(options);
            return cache.Remove(id) ? Results.Ok(new { removed = id })
                : HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound, $"'{id}' is not in the cache.", "invalid_request_error");
        });

        // Routed through the queue(s) for thread-safety — a bare engine.FreeMemory() call racing an in-flight
        // generation could yank memory out from under it. {hard:true} additionally drains the long-running queue
        // and does a full backend dispose+recreate — see FreeMemoryRequest's doc for why the default soft path
        // can't always reclaim everything (a partially-constructed pipeline that OOM'd mid-build is never
        // registered anywhere, so a soft evict/trim has nothing to find).
        app.MapPost("/admin/memory/free", async (
            FreeMemoryRequest? req, IInferenceEngine engine, InferenceQueue fastQueue,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue longRunningQueue, CancellationToken ct) =>
        {
            bool hard = req?.Hard ?? false;
            try
            {
                if (hard)
                {
                    await fastQueue.EnqueueAsync(() => longRunningQueue.EnqueueAsync(() =>
                    {
                        engine.SetBackend(engine.BackendSelector);
                        return Task.FromResult(true);
                    }, ct), ct);
                }
                else
                {
                    await fastQueue.EnqueueAsync(() =>
                    {
                        engine.FreeMemory();
                        return Task.FromResult(true);
                    }, ct);
                }
            }
            catch (QueueFullException ex)
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status429TooManyRequests, ex.Message, "rate_limit_error");
            }

            return Results.Ok(new { freed = true, hard });
        });

        // Routed through BOTH queues so the switch waits for any in-flight work on the OLD backend — fast AND
        // long-running (a video job or an open world session also holds a pipeline SetBackend would dispose out
        // from under it) — to finish before it runs. Holding both concurrency slots at once IS the drain, no
        // separate lock needed. The two EnqueueAsync calls are sequential rather than parallel deliberately: if
        // the fast queue is full, there's no point also taking the long-running slot first.
        app.MapPost("/admin/backend", async (
            SetBackendRequest req, IInferenceEngine engine, InferenceQueue fastQueue,
            [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue longRunningQueue, CancellationToken ct) =>
        {
            string selector = (req.Backend ?? "").Trim().ToLowerInvariant();
            if (!BackendFactory.IsValidSelector(selector))
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest,
                    $"Unknown backend '{req.Backend}'. Valid: {string.Join(", ", BackendFactory.ValidSelectors)} " +
                    "(device backends also accept ':{ordinal}', e.g. cuda:1).", "invalid_request_error");
            }

            try
            {
                await fastQueue.EnqueueAsync(() => longRunningQueue.EnqueueAsync(() =>
                {
                    engine.SetBackend(selector);
                    return Task.FromResult(true);
                }, ct), ct);
            }
            catch (ArgumentException ex)
            {
                return GenerationErrors.Map(ex);
            }
            catch (QueueFullException ex)
            {
                return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status429TooManyRequests, ex.Message, "rate_limit_error");
            }

            return Results.Ok(new { backend = engine.BackendSelector, resolved = engine.BackendDescription });
        });

        app.MapGet("/admin/usage", (UsageTracker usageTracker) => Results.Ok(usageTracker.Snapshot()));

        app.MapGet("/admin/queue", (
            InferenceQueue fastQueue, [FromKeyedServices(QueueKeys.LongRunning)] InferenceQueue longRunningQueue, HartsyInferenceServerOptions options) =>
            Results.Ok(new
            {
                fast = new { pending = fastQueue.PendingCount, maxConcurrency = options.MaxConcurrency, maxQueueDepth = options.MaxQueueDepth },
                longRunning = new
                {
                    pending = longRunningQueue.PendingCount,
                    maxConcurrency = options.MaxLongRunningConcurrency,
                    maxQueueDepth = options.MaxLongRunningQueueDepth,
                },
            }));
    }

    private static ModelCacheStore OpenCache(HartsyInferenceServerOptions options) =>
        string.IsNullOrWhiteSpace(options.ModelCacheDirectory) ? new ModelCacheStore() : new ModelCacheStore(options.ModelCacheDirectory);

    /// <summary>Output formats the quantize endpoint accepts, matched case-insensitively. Mirrors the CLI's list
    /// so a caller does not have to learn two vocabularies for the same operation.</summary>
    private static readonly Dictionary<string, QuantizationTargetKind> QuantizeFormats = new(StringComparer.OrdinalIgnoreCase)
    {
        ["gguf"] = QuantizationTargetKind.Gguf,
        ["fp8-scaled"] = QuantizationTargetKind.Fp8Scaled,
        ["int8-convrot"] = QuantizationTargetKind.Int8ConvRot,
    };

    /// <summary>GGUF precision presets the quantize endpoint accepts.</summary>
    private static readonly Dictionary<string, GgufQuantPolicy> QuantizePolicies = new(StringComparer.OrdinalIgnoreCase)
    {
        ["Q8_0"] = GgufQuantPolicy.Q8_0,
        ["Q6_K"] = GgufQuantPolicy.Q6_K,
        ["Q5_K_M"] = GgufQuantPolicy.Q5_K_M,
        ["Q4_K_M"] = GgufQuantPolicy.Q4_K_M,
        ["Q4_K_S"] = GgufQuantPolicy.Q4_K_S,
    };
}

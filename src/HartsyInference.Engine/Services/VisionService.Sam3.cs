using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Vision;
using HartsyInference.Vision.Segmentation;
using HartsyInference.Vision.Segmentation.Sam3;

namespace HartsyInference.Engine.Services;

public sealed partial class VisionService
{
    private readonly object _sam3Lock = new();
    private Sam3Entry? _sam3;

    /// <summary>Open the same text-grounded pipeline as HairDeck. The segmenter owns the checkpoint.</summary>
    internal Func<Sam3Config, string, ITextGroundedSegmenter> Sam3Loader { get; set; } = Sam3Pipeline.Load;

    /// <summary>Only the standalone SAM 3 selector or its canonical file selects this route.</summary>
    internal static bool IsSam3(ModelSpec spec) =>
        spec.Modality == Modality.Vision && (string.Equals(spec.Catalog?.Id ?? spec.Requested, "sam3", StringComparison.OrdinalIgnoreCase)
            || spec.Catalog is null && string.Equals(Path.GetFileName(spec.LocalPath), "sam3.pt", StringComparison.OrdinalIgnoreCase));

    // The standalone executor is CPU only. Resolve this before a lazy Auto engine opens a GPU context.
    private MemoryPolicy Sam3Policy(MemoryPolicy? request, VramOverrides? vram)
    {
        MemoryPolicy policy = MemoryPolicy.Resolve(_engine.MemoryPolicy, request);
        string selector = _engine.RequestedBackend;
        bool auto = BackendFactory.Kind(selector) == "auto" && !BackendFactory.HasExplicitOrdinal(selector);
        if (!auto && BackendFactory.Kind(selector) != "cpu" || policy.PrimaryDevice is not null and not "cpu")
            throw new NotSupportedException("Standalone SAM 3 requires CPU execution. Select a CPU backend or unpinned Auto.");
        MemoryDevices.RequireAllowed("cpu", policy);
        if (auto && !policy.AllowsCpuFallback)
            throw new ArgumentException("SAM 3 requires CPU execution and CPU fallback is disabled.");
        PrimaryModelAdmission.Validate(_engine, Modality.Vision, request, preview: true, deferBackend: true, vram: vram, supportsUnload: true);
        return policy;
    }

    private static PartialHostAdmission Sam3Input(int width, int height, Sam3Config config)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        long pixels = checked((long)width * height);
        long bytes = checked((pixels + (long)config.ImageSize * config.ImageSize) * 3 * sizeof(float));
        HostMemoryEstimate unknown = new() { Declared = false, OwnedBytes = 0, MappedBytes = 0, Parts = [] };
        return new PartialHostAdmission("SAM 3", unknown, bytes, "SAM 3 CPU preprocessing", false);
    }

    internal MemoryFit AssessSam3(MemoryEstimateRequest request, VramTier tier)
    {
        MemoryPolicy policy = Sam3Policy(request.Memory, request.Vram);
        PartialHostAdmission input = Sam3Input(request.Width, request.Height, new Sam3Config());
        MemoryFit fit = input.Preview(_engine.HostMemoryProbe(), policy, tier, cached: false,
            "SAM 3 runs on CPU. Only the source and normalized input are priced. Weight, encoder and output peaks are unknown.");
        return fit with
        {
            // There is no weight inventory. Do not report a zero-byte load or an inferred cache miss.
            Host = fit.Host! with { Load = null, Estimate = input.Weights with { CpuWorkspaceBytes = input.WorkspaceBytes } },
            Estimate = new MemoryEstimate
            {
                FamilyId = "sam3", Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                Phases = [new MemoryPhase(MemoryComponent.Stage, 0, input.WorkspaceBytes, 0, false)],
            },
        };
    }

    private Task<VisionResult> SegmentSam3Async(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        if (request.Mode != VisionMode.Segment)
            throw new ArgumentException("SAM 3 accepts a single image in Segment mode.");
        if (string.IsNullOrWhiteSpace(request.Prompt))
            throw new ArgumentException("SAM 3 needs a text prompt describing the object to segment.");
        MemoryPolicy policy = Sam3Policy(request.Memory, request.Vram);
        string? path = spec.LocalPath;
        if (Directory.Exists(path)) path = Path.Combine(path, "sam3.pt");
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            throw new FileNotFoundException("SAM 3 needs a local sam3.pt checkpoint. Specify its file with --model-path.");
        return Task.Run(() =>
        {
            // The runner retains CPU tensors only. Leave the primary available to unrelated workloads.
            using IBackend? cpu = BackendFactory.Kind(_engine.RequestedBackend) == "auto" ? BackendFactory.Create("cpu") : null;
            return SegmentSam3(cpu ?? Backend, path, request.Image, request.Prompt, (float)request.Threshold, policy, cancel);
        }, cancel);
    }

    private VisionResult SegmentSam3(IBackend backend, string path, ImageData image, string prompt, float threshold, MemoryPolicy policy,
        CancellationToken cancel)
    {
        lock (_sam3Lock)
        {
            cancel.ThrowIfCancellationRequested();
            Sam3Config config = new() { ScoreThreshold = threshold };
            FileInfo file = new(path);
            Sam3Key key = new(file.FullName, file.Length, file.LastWriteTimeUtc, threshold);
            // SAM 3 preprocessing holds the planar input and the normalized image together.
            PartialHostAdmission inputPlan = Sam3Input(image.Width, image.Height, config);
            Sam3Entry? active = null;
            bool forwarding = false, completed = false;
            try
            {
                TextGroundedPromptResult result;
                using (inputPlan.Reserve(_engine.HostMemoryProbe(), policy, cancel, cached: false))
                {
                    using Tensor input = FeatureImaging.RgbToTensorZeroOne(image.Rgb, image.Width, image.Height);
                    // Threshold is fixed at construction. Replace only after admission, keeping one checkpoint at most.
                    cancel.ThrowIfCancellationRequested();
                    if (_sam3?.Key != key) ReleaseSam3();
                    active = _sam3 ?? new Sam3Entry(key, Sam3Loader(config, key.Path));
                    cancel.ThrowIfCancellationRequested();
                    using IDisposable gate = DeviceGate.Acquire(backend, cancel);
                    forwarding = true;
                    result = active.Runner.Segment(backend, input, [prompt]).Single();
                    forwarding = false;
                    cancel.ThrowIfCancellationRequested();
                }
                VisionResult output = PackSam3(result, image, cancel);
                if (policy.Retention != "unload") _sam3 = active;
                completed = true;
                return output;
            }
            finally
            {
                // Keep a healthy warm entry on refused output admission. Never publish a failed cold request.
                if (active is not null && (completed ? policy.Retention == "unload" : forwarding || active != _sam3))
                {
                    _sam3 = null;
                    try { active.Runner.Dispose(); }
                    catch (Exception ex) when (!completed) { Logs.Warning($"[Vision] Failed to release SAM 3 after failure: {ex.Message}"); }
                }
            }
        }
    }

    private VisionResult PackSam3(TextGroundedPromptResult result, ImageData image, CancellationToken cancel)
    {
        int width = image.Width, height = image.Height, count = result.Instances.Count;
        if (result.Width != width || result.Height != height)
            throw new InvalidDataException("SAM 3 returned masks outside the source image grid.");
        if (count == 0) return new VisionResult { Masks = [], Detections = [] };
        int pixels = checked(width * height);
        // The binary result buffers are already live. Each instance adds a packed RGB image.
        using MemoryReservation output = MemoryReservation.AcquireHost(_engine.HostMemoryProbe(), checked(pixels * (3L * count + 1)), cancel);
        byte[] gray = new byte[pixels];
        ImageData[] masks = new ImageData[count];
        Detection[] detections = new Detection[count];
        for (int i = 0; i < count; i++)
        {
            cancel.ThrowIfCancellationRequested();
            TextGroundedInstance item = result.Instances[i];
            if (item.Mask.Length != pixels) throw new InvalidDataException("SAM 3 returned an incomplete source mask.");
            for (int j = 0; j < pixels; j++) gray[j] = item.Mask[j] == 0 ? (byte)0 : (byte)255;
            masks[i] = VisionMasks.ToImageData(gray, width, height);
            int left = (int)MathF.Floor(Math.Clamp(item.X0, 0, width));
            int top = (int)MathF.Floor(Math.Clamp(item.Y0, 0, height));
            detections[i] = new Detection
            {
                Label = result.Prompt, Score = item.Score, X = left, Y = top,
                Width = (int)MathF.Ceiling(Math.Clamp(item.X1, left, width)) - left,
                Height = (int)MathF.Ceiling(Math.Clamp(item.Y1, top, height)) - top,
            };
        }
        return new VisionResult { Masks = masks, Detections = detections };
    }

    private void ReleaseSam3()
    {
        Sam3Entry? entry = _sam3;
        _sam3 = null;
        entry?.Runner.Dispose();
    }

    private readonly record struct Sam3Key(string Path, long Length, DateTime Written, float Threshold);
    private sealed record Sam3Entry(Sam3Key Key, ITextGroundedSegmenter Runner);
}

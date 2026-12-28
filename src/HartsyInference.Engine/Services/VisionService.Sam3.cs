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

    /// <summary>Inspect the file's tensor table without reading or converting checkpoint data.</summary>
    internal Func<string, Sam3MemoryProfile?> Sam3Header { get; set; } = Sam3MemoryProfile.Read;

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

    private static string? Sam3Path(ModelSpec spec)
    {
        string? path = spec.LocalPath;
        if (Directory.Exists(path)) path = Path.Combine(path, "sam3.pt");
        return File.Exists(path) ? path : null;
    }

    private Sam3MemoryProfile? Sam3Profile(Sam3Key key)
    {
        if (_sam3?.Key == key) return _sam3.Profile;
        Sam3MemoryProfile? profile = Sam3Header(key.Path);
        key.RequireUnchanged();
        return profile;
    }

    internal MemoryFit AssessSam3(ModelSpec spec, MemoryEstimateRequest request, VramTier tier)
    {
        MemoryPolicy policy = Sam3Policy(request.Memory, request.Vram);
        lock (_sam3Lock)
        {
            float threshold = (float)(request.Threshold ?? 0.25);
            string? path = Sam3Path(spec);
            Sam3Key? key = path is null ? null : Sam3Key.For(path, threshold);
            bool cached = key.HasValue && _sam3?.Key == key;
            Sam3MemoryProfile? profile = key is Sam3Key found ? Sam3Profile(found) : null;
            PartialHostAdmission input = profile.GetValueOrDefault().Admission(request.Width, request.Height, cached);
            string reason = profile is null
                ? "SAM 3 runs on CPU. No local tensor table is available. Only preprocessing is priced."
                : "SAM 3 CPU load and preprocessing minimum. Full forward and mask peaks are unknown.";
            if (!request.Threshold.HasValue) reason += " Assumes the default threshold of 0.25.";
            MemoryFit fit = input.Preview(_engine.HostMemoryProbe(), policy, tier, cached, reason);
            return fit with
            {
                Host = fit.Host! with
                {
                    Load = profile is null ? null : fit.Host!.Load,
                    Estimate = input.Weights with { CpuWorkspaceBytes = input.WorkspaceBytes },
                },
                Estimate = new MemoryEstimate
                {
                    FamilyId = "sam3", Accuracy = MemoryEstimateAccuracy.HeaderOnly,
                    Phases = [new MemoryPhase(MemoryComponent.Stage, input.Weights.OwnedBytes, input.WorkspaceBytes, 0, false)],
                },
            };
        }
    }

    private Task<VisionResult> SegmentSam3Async(ModelSpec spec, VisionRequest request, CancellationToken cancel)
    {
        if (request.Mode != VisionMode.Segment)
            throw new ArgumentException("SAM 3 accepts a single image in Segment mode.");
        if (string.IsNullOrWhiteSpace(request.Prompt))
            throw new ArgumentException("SAM 3 needs a text prompt describing the object to segment.");
        MemoryPolicy policy = Sam3Policy(request.Memory, request.Vram);
        string path = Sam3Path(spec) ?? throw new FileNotFoundException("SAM 3 needs a local sam3.pt checkpoint. Specify its file with --model-path.");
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
            Sam3Key key = Sam3Key.For(path, threshold);
            bool cached = _sam3?.Key == key;
            Sam3MemoryProfile? profile = Sam3Profile(key);
            PartialHostAdmission inputPlan = profile.GetValueOrDefault().Admission(image.Width, image.Height, cached, out long coldLoadBytes);
            Sam3Entry? active = null;
            bool forwarding = false, completed = false;
            try
            {
                TextGroundedPromptResult result;
                using (MemoryReservation? reservation = inputPlan.Reserve(_engine.HostMemoryProbe(), policy, cancel, cached))
                {
                    using Tensor input = FeatureImaging.RgbToTensorZeroOne(image.Rgb, image.Width, image.Height);
                    // The source image already appears in live readings during the checkpoint load.
                    reservation?.Materialized("host", input.OwnedHostBytes);
                    reservation?.Materialized("commit", input.OwnedHostBytes);
                    // Threshold is fixed at construction. Replace only after admission, keeping one checkpoint at most.
                    cancel.ThrowIfCancellationRequested();
                    key.RequireUnchanged();
                    if (!cached) ReleaseSam3();
                    active = _sam3 ?? new Sam3Entry(key, Sam3Loader(config, key.Path), profile);
                    if (!cached) key.RequireUnchanged();
                    // Owned tensors and RoPE are now live. Any excess reorder scratch has been released.
                    // A warm reservation never included the resident weights.
                    reservation?.Materialized("host", coldLoadBytes);
                    reservation?.Materialized("commit", coldLoadBytes);
                    cancel.ThrowIfCancellationRequested();
                    using IDisposable gate = DeviceGate.Acquire(backend, cancel);
                    if (reservation is not null)
                    {
                        HostMemoryReading machine = _engine.HostMemoryProbe();
                        reservation.Recheck("host", machine.LoadRoom(policy.AllowsStorage));
                        reservation.Recheck("commit", machine.AvailableCommitBytes);
                    }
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

    private readonly record struct Sam3Key(string Path, VisionCheckpointStamp Stamp, float Threshold)
    {
        internal static Sam3Key For(string path, float threshold) =>
            new(System.IO.Path.GetFullPath(path), VisionCheckpointStamp.Read(path), threshold);

        internal void RequireUnchanged()
        {
            if (Stamp != VisionCheckpointStamp.Read(Path))
                throw new IOException("The SAM 3 checkpoint changed during admission or loading. Retry with a stable file.");
        }
    }
    private sealed record Sam3Entry(Sam3Key Key, ITextGroundedSegmenter Runner, Sam3MemoryProfile? Profile);
}

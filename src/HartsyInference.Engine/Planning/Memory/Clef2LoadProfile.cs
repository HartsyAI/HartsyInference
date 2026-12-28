using HartsyInference.Core.Backends;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Clef-2 GGUF opening only. The mapped file contributes to RAM headroom, never private commit.
/// The decision forward and optional expert cache have separate lifetimes.</summary>
internal readonly record struct Clef2LoadProfile(long HostBytes, long CommitBytes, long HeadBytes, long HeadPeakBytes)
{
    internal static Clef2LoadProfile Read(string path, IBackend backend)
    {
        using GgufLoader header = new();
        header.Load(path);
        ClefDecisionPipeline.CheckGguf(header, backend);
        return Measure(header, backend.Capabilities.SupportsQuantized);
    }

    internal static Clef2LoadProfile Measure(GgufLoader header, bool supportsQuantized)
    {
        GgufMetadata metadata = header.Metadata;
        IReadOnlyDictionary<string, GgufTensorDescriptor> tensors = header.Descriptors;
        int routing = metadata.GetInteger("clef2.decision.routing_block_count", -1);
        int layers = metadata.GetInteger("clef2.decision.block_count", -1);
        if (routing < 0 || layers < 0 || (long)routing + layers > tensors.Count)
            throw new InvalidDataException("Invalid clef2 decision layer counts.");

        GgufTensorDescriptor Require(string name) => tensors.TryGetValue(name, out GgufTensorDescriptor? tensor)
            ? tensor : throw new InvalidDataException($"The clef2 GGUF has no tensor '{name}'.");

        // Scales are copied to three scalar fields and released before the first projection.
        if (Require("decision.scales").Shape.ElementCount != 3)
            throw new InvalidDataException("The clef2 decision head requires three scales.");
        long retained = 0, peak = 3 * sizeof(float);
        ClefGgufHead.Visit(routing, layers, (from, _) =>
        {
            // Wide also copies a mapped F32 source into private storage.
            retained = checked(retained + Require(from).Shape.ElementCount * sizeof(float));
        }, (to, q, k, v) =>
        {
            TensorShape shape = Require(q).Shape;
            if (shape != Require(k).Shape || shape != Require(v).Shape)
                throw new InvalidDataException($"The clef2 QKV projections for '{to}' have different shapes.");
            long piece = checked(shape.ElementCount * sizeof(float));
            retained = checked(retained + 3 * piece);
            peak = Math.Max(peak, checked(retained + piece));
        });
        peak = Math.Max(peak, retained);

        // The trunk opens after head assembly. The common Qwen4 estimate counts the mapped head
        // descriptors once, but only the trunk has untile copies and assembled parameters.
        IEnumerable<GgufTensorDescriptor> trunk = TextService.Qwen4TrunkDescriptors(tensors.Values, Qwen4MtpLayout.TrunkLayers(metadata));
        TextService.Qwen4HostRamBytes(trunk, out double mapped, out double extra, metadata);
        long commit = Math.Max(peak, checked(retained + (long)extra));
        long host;
        checked
        {
            if (supportsQuantized)
                host = (long)Math.Ceiling(mapped * TextService.QuantizedResidentHeadroomMultiplier) + commit;
            else
            {
                // Preserve the non-packed backend's file plus full expansion guard as a floor.
                // Quantized head tensors already contribute to the F32 head, so do not add them again.
                long file = Math.Max((long)mapped, LinkedFileLength.Of(header.FilePath));
                long legacy = (long)TextService.ExpandedF32RequiredBytes(tensors.Values, file);
                host = Math.Max(legacy, file + commit);
            }
        }
        return new(host, commit, retained, peak);
    }

    internal MemoryReservation Reserve(HostMemoryReading reading) => MemoryReservation.Acquire(
        [new("host", HostBytes, reading.LoadRoom(allowStorage: true)), new("commit", CommitBytes, reading.AvailableCommitBytes)]);
}

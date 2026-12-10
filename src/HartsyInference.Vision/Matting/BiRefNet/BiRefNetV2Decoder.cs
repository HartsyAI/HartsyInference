using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>Upstream BiRefNet-v2 <c>Decoder</c>. The backbone gives four maps of one size, so each is resized to its stage (1/32 to 1/4) and projected; every
/// stage adds the one before, takes the gated image patches beside it, and runs a dual-branch block. The first three stages are then scaled by an edge-aware
/// gate (<c>GradientOR</c>). The last map is resized to the image and joined by the full-resolution reference for the logits.</summary>
internal sealed class BiRefNetV2Decoder
{
    private const int Stages = 4, DeepestCell = 32;

    private readonly BiRefNetV2Conv[] _necks = [new(), new(), new(), new()];
    private readonly BiRefNetV2InwardReference[] _references = [new(windowed: true), new(windowed: true), new(windowed: true), new(windowed: true), new(windowed: false)];
    private readonly BiRefNetV2DecoderBlock[] _blocks = [new(), new(), new(), new()];
    private readonly BiRefNetV2Conv[] _edges = [new(gelu: true), new(gelu: true), new(gelu: true)], _edgePoints = [new(gelu: true), new(gelu: true), new(gelu: true)];
    private readonly BiRefNetV2Conv[] _edgeGates = [new(), new(), new()];
    private readonly BiRefNetV2Conv _logits = new();

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, BiRefNetWeights weights)
    {
        for (int i = 0; i < Stages; i++)
        {
            _necks[i].Load(w, $"decoder.pyramid_necks.{i}", null, weights);
            _blocks[i].LoadWeights(w, $"decoder.decoder_blocks.{i}", weights);
        }
        for (int i = 0; i < _references.Length; i++) _references[i].LoadWeights(w, $"decoder.inward_refs.{i}", weights);
        for (int i = 0; i < _edges.Length; i++)
        {
            string prefix = $"decoder.or_module.{i}";
            _edges[i].Load(w, $"{prefix}.feat.0", $"{prefix}.feat.1", weights);
            _edgePoints[i].Load(w, $"{prefix}.feat.3", $"{prefix}.feat.4", weights);
            _edgeGates[i].Load(w, $"{prefix}.gdt_convs_attn", null, weights);
        }
        _logits.Load(w, "decoder.conv_out1", null, weights);
    }

    /// <summary>The logits <c>[1,1,H,W]</c> for the normalized <paramref name="image"/> and the four backbone maps, shallowest first (the last one squeezed).</summary>
    public Tensor Forward(IBackend backend, Tensor image, IReadOnlyList<Tensor> features, Action<string, Tensor>? tap = null)
    {
        int h = (int)image.Shape[2], w = (int)image.Shape[3];
        Tensor? previous = null;
        try
        {
            for (int stage = 0; stage < Stages; stage++)
            {
                int cell = DeepestCell >> stage;
                using Tensor joined = WithReference(backend, image, Feature(backend, features[Stages - 1 - stage], previous, stage, h / cell, w / cell), stage, tap);
                previous?.Dispose();
                previous = null;
                previous = _blocks[stage].Forward(backend, joined);
                tap?.Invoke($"decoder_block{stage}_out", previous);
                if (stage < _edges.Length)
                {
                    Tensor gated = ScaleByEdges(backend, previous, stage);
                    previous.Dispose();
                    previous = gated;
                    tap?.Invoke($"or_stage{stage}_out", previous);
                }
            }
            using Tensor last = WithReference(backend, image, BiRefNetOps.Resize(backend, previous!, h, w), Stages, tap);
            return _logits.Forward(backend, last);
        }
        finally
        {
            previous?.Dispose();
        }
    }

    /// <summary>The backbone map resized to the stage and projected, plus the stage before (if any) resized to it.</summary>
    private Tensor Feature(IBackend backend, Tensor map, Tensor? previous, int stage, int h, int w)
    {
        Tensor lateral = Lateral(backend, map, stage, h, w);
        if (previous is null) return lateral;
        using (lateral)
        {
            using Tensor up = BiRefNetOps.Resize(backend, previous, h, w);
            return BiRefNetOps.Add(backend, up, lateral);
        }
    }

    private Tensor Lateral(IBackend backend, Tensor feature, int stage, int h, int w)
    {
        using Tensor sized = BiRefNetOps.Resize(backend, feature, h, w);
        return _necks[stage].Forward(backend, sized);
    }

    /// <summary>Joins the stage's gated image patches to <paramref name="feature"/>, which it consumes.</summary>
    private Tensor WithReference(IBackend backend, Tensor image, Tensor feature, int stage, Action<string, Tensor>? tap)
    {
        using (feature)
        {
            using Tensor reference = _references[stage].Forward(backend, image, feature);
            tap?.Invoke($"inward_ref{stage}_out", reference);
            return BiRefNetOps.Concat(backend, feature, reference);
        }
    }

    /// <summary><c>x · (1 + sigmoid(gate))</c>.</summary>
    private Tensor ScaleByEdges(IBackend backend, Tensor x, int stage)
    {
        using Tensor edges = _edges[stage].Forward(backend, x);
        using Tensor points = _edgePoints[stage].Forward(backend, edges);
        using Tensor logits = _edgeGates[stage].Forward(backend, points);
        using Tensor gate = BiRefNetOps.Sigmoid(backend, logits);
        using Tensor extra = new(x.Shape, DType.F32);
        backend.Mul(extra, x, gate);
        return BiRefNetOps.Add(backend, x, extra);
    }
}

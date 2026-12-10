using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>Upstream <c>BasicDecBlk</c> with a plain dilated <c>ASPP</c> (dilations 1, 6, 12, 18 and a global-average branch), added to its own input: the
/// bottleneck on the deepest backbone map.</summary>
internal sealed class BiRefNetV2Squeeze
{
    private const string Aspp = "squeeze_module.aspp";

    private readonly BiRefNetV2Conv _in = new(gelu: true), _out = new(), _pooled = new(gelu: true), _merge = new(gelu: true);
    private readonly BiRefNetV2Conv[] _branches = [new(gelu: true), new(gelu: true, dilation: 6), new(gelu: true, dilation: 12), new(gelu: true, dilation: 18)];

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, BiRefNetWeights weights)
    {
        _in.Load(w, "squeeze_module.conv_in", "squeeze_module.norm_in", weights);
        _out.Load(w, "squeeze_module.conv_out", "squeeze_module.norm_out", weights);
        for (int i = 0; i < _branches.Length; i++) _branches[i].Load(w, $"{Aspp}.aspp{i + 1}.atrous_conv", $"{Aspp}.aspp{i + 1}.norm", weights);
        _pooled.Load(w, $"{Aspp}.global_avg_pool.1", $"{Aspp}.global_avg_pool.2", weights);
        _merge.Load(w, $"{Aspp}.conv1", $"{Aspp}.norm1", weights);
    }

    public Tensor Forward(IBackend backend, Tensor x)
    {
        using Tensor reduced = _in.Forward(backend, x);
        using Tensor a = _branches[0].Forward(backend, reduced), b = _branches[1].Forward(backend, reduced),
            c = _branches[2].Forward(backend, reduced), d = _branches[3].Forward(backend, reduced);
        Tensor mean = BiRefNetOps.GlobalMean(backend, reduced);
        mean = mean.IntoShape(new TensorShape(1, mean.Shape[1], 1, 1));
        using Tensor summary = _pooled.Forward(backend, mean);
        mean.Dispose();
        using Tensor everywhere = BiRefNetOps.Spread(backend, summary, (int)x.Shape[2], (int)x.Shape[3]);
        using Tensor stacked = BiRefNetOps.Concat(backend, a, b, c, d, everywhere);
        using Tensor merged = _merge.Forward(backend, stacked);
        using Tensor expanded = _out.Forward(backend, merged);
        return BiRefNetOps.Add(backend, expanded, x);
    }
}

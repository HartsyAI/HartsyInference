namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>Enumerates the tensors a TRELLIS.2 flow checkpoint holds for a <see cref="Trellis2FlowConfig"/>, under the upstream
/// state-dict names, which the flow classes read directly.</summary>
public static class Trellis2FlowKeyMap
{
    /// <summary>Every tensor the checkpoint must contain for <paramref name="config"/>, with its expected shape.</summary>
    public static IReadOnlyList<ShapeVaeKeyMap.TensorSpec> Specs(Trellis2FlowConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        config.Validate();
        int c = config.ModelChannels;
        List<ShapeVaeKeyMap.TensorSpec> specs = [];
        AddLinear(specs, "input_layer", c, config.InChannels);
        AddLinear(specs, "t_embedder.mlp.0", c, Trellis2FlowConfig.TimestepFrequencyDim);
        AddLinear(specs, "t_embedder.mlp.2", c, c);
        AddLinear(specs, "adaLN_modulation.1", 6 * c, c);
        AddLinear(specs, "out_layer", config.OutChannels, c);
        for (int i = 0; i < config.NumBlocks; i++)
            AddBlock(specs, config, $"blocks.{i}");
        if (config.PointConditioning is { } points)
            AddPointConditioning(specs, points, c, config.CondChannels);
        return specs;
    }

    private static void AddBlock(List<ShapeVaeKeyMap.TensorSpec> specs, Trellis2FlowConfig config, string p)
    {
        int c = config.ModelChannels;
        Add(specs, $"{p}.modulation", 6 * c);
        AddLinear(specs, $"{p}.self_attn.to_qkv", 3 * c, c);
        if (config.QkRmsNorm)
            AddGammas(specs, $"{p}.self_attn", config);
        AddLinear(specs, $"{p}.self_attn.to_out", c, c);
        Add(specs, $"{p}.norm2.weight", c);
        Add(specs, $"{p}.norm2.bias", c);
        string cross = $"{p}.{config.CrossAttentionScope}";
        AddLinear(specs, $"{cross}.to_q", c, c);
        AddLinear(specs, $"{cross}.to_kv", 2 * c, config.CondChannels);
        if (config.QkRmsNormCross)
            AddGammas(specs, cross, config);
        AddLinear(specs, $"{cross}.to_out", c, c);
        if (config.HasProjection)
            AddLinear(specs, $"{p}.cross_attn.proj_linear", c, config.ProjInChannels);
        AddLinear(specs, $"{p}.mlp.mlp.0", config.MlpHidden, c);
        AddLinear(specs, $"{p}.mlp.mlp.2", c, config.MlpHidden);
    }

    // A multi-view flow's per-view camera MLP and its per-voxel point branch (a Perceiver of cross-attention blocks and one adapter per residual block), under
    // the checkpoint's own names; nn.MultiheadAttention keeps its packed in_proj tensors.
    private static void AddPointConditioning(List<ShapeVaeKeyMap.TensorSpec> specs, Trellis2PointConditioningConfig g, int modelChannels, int condChannels)
    {
        int w = g.PointChannels;
        AddLinear(specs, "view_camera.mlp.0", g.CameraHiddenChannels, g.CameraChannels);
        AddLinear(specs, "view_camera.mlp.2", condChannels, g.CameraHiddenChannels);
        string a = "point_conditioning.aggregator";
        Add(specs, $"{a}.input_projection.weight", w, Trellis2PointConditioningConfig.PointFeatureChannels);
        AddLinear(specs, $"{a}.query_embedding.linear", w, 3 * (2 * g.QueryFrequencies + 1));
        for (int i = 0; i < g.PerceiverBlocks; i++)
        {
            string b = $"{a}.cross_blocks.{i}";
            foreach (string norm in new[] { "norm_q", "norm_kv", "norm_mlp" })
            {
                Add(specs, $"{b}.{norm}.weight", w);
                Add(specs, $"{b}.{norm}.bias", w);
            }

            Add(specs, $"{b}.attn.in_proj_weight", 3 * w, w);
            Add(specs, $"{b}.attn.in_proj_bias", 3 * w);
            AddLinear(specs, $"{b}.attn.out_proj", w, w);
            AddLinear(specs, $"{b}.mlp.0", 4 * w, w);
            AddLinear(specs, $"{b}.mlp.2", w, 4 * w);
        }

        for (int i = 0; i < g.ResidualBlocks; i++)
        {
            Add(specs, $"point_conditioning.block_adapters.{i}.1.weight", g.ConditioningWidth, w);
            Add(specs, $"point_conditioning.block_adapters.{i}.3.weight", g.AdapterRank, g.ConditioningWidth);
            Add(specs, $"point_conditioning.block_adapters.{i}.5.weight", modelChannels, g.AdapterRank);
        }
    }

    private static void AddGammas(List<ShapeVaeKeyMap.TensorSpec> specs, string p, Trellis2FlowConfig config)
    {
        Add(specs, $"{p}.q_rms_norm.gamma", config.NumHeads, config.HeadDim);
        Add(specs, $"{p}.k_rms_norm.gamma", config.NumHeads, config.HeadDim);
    }

    private static void AddLinear(List<ShapeVaeKeyMap.TensorSpec> specs, string p, int outDim, int inDim)
    {
        Add(specs, $"{p}.weight", outDim, inDim);
        Add(specs, $"{p}.bias", outDim);
    }

    private static void Add(List<ShapeVaeKeyMap.TensorSpec> specs, string key, params int[] dims)
        => specs.Add(new ShapeVaeKeyMap.TensorSpec(key, ShapeVaeKeyMap.ToParameterName(key), dims.Select(d => (long)d).ToArray()));
}

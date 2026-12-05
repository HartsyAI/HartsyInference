using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.LLM.Transformer.Quant;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Models.Ergo;

/// <summary>How <see cref="ErgoHfLoader"/> materializes weights.</summary>
public sealed record ErgoLoadOptions
{
    /// <summary>Widen every BF16 matrix to F32 (the CPU backend, and the exact-math comparison against the reference). Off keeps BF16 matrices as views of the mapped shards.</summary>
    public bool WidenToF32 { get; init; }

    /// <summary>The most bytes the BF16 repo's in-major expert stacks, over all MoE layers together, may be transposed into per-expert copies (the engine reads <c>[out, in]</c>); checked before any copy is made. The MXFP4 repo needs no copy.</summary>
    public long MaxExpertCopyBytes { get; init; } = 4L << 30;

    /// <summary>Lower bound on the residual weight's square (<c>alpha²</c>); Ergo has none, so 0. Tests raise it to show the floor matters.</summary>
    internal float ResidualAlphaSquaredFloor { get; init; }
}

/// <summary>An Ergo checkpoint directory (<c>config.json</c> plus safetensors shards in Amazon's native layout, MXFP4 or BF16) as what <see cref="GenericTransformer"/> reads: engine-named
/// weights, and for the MXFP4 layout the routed experts as <see cref="PackedMxfp4Expert"/>s that are views of the mapped stacks, never copied or widened.</summary>
/// <remarks>The checkpoint's key set, shapes and dtypes are verified against the config before anything is read (<see cref="ErgoWeightMap"/>). Tensors the engine reads as stored are borrowed views of the
/// mapped shards, so this object owns them until it is disposed; the router and shared-expert projections the checkpoint stores as <c>(in, out)</c> are transposed copies. At the real size those copies are
/// about 16 GiB of host memory (BF16; twice with <see cref="ErgoLoadOptions.WidenToF32"/>) across the 63 MoE layers, made once at load and not covered by <see cref="ErgoLoadOptions.MaxExpertCopyBytes"/>.</remarks>
public sealed class ErgoHfLoader : IDisposable
{
    /// <summary>The MXFP4 experts stay views of a 1.1T mapping touched per routed token, so the shards are advised <c>MADV_RANDOM</c>.</summary>
    private static readonly ShardSetOptions ShardOptions = new() { AdviseRandom = true };

    private readonly ShardedSafeTensorSet _shards;
    private readonly List<Tensor> _owned = [];
    private readonly ErgoLoadOptions _options;

    private readonly int _firstLayer;

    private ErgoHfLoader(ShardedSafeTensorSet shards, ErgoHfConfig config, ErgoLoadOptions options, int firstLayer = 0, int count = 0)
    {
        _shards = shards;
        _options = options;
        _firstLayer = firstLayer;
        Config = config;
        Transformer = count == 0 ? ErgoTransformerConfig.From(config) : ErgoTransformerConfig.ForLayers(config, firstLayer, count);
        Weights = new Dictionary<string, Tensor>(StringComparer.Ordinal);
        PackedExperts = new Dictionary<int, IReadOnlyList<PackedMxfp4Expert>>();
    }

    /// <summary>The checkpoint's config.</summary>
    public ErgoHfConfig Config { get; }

    /// <summary>The mapped shards the weights borrow.</summary>
    internal ShardedSafeTensorSet Shards => _shards;

    /// <summary>The engine config <see cref="GenericTransformer"/> runs.</summary>
    public TransformerConfig Transformer { get; }

    /// <summary>The weights by the names <see cref="GenericTransformer.LoadWeights"/> reads under the <c>model</c> prefix (the head as <c>lm_head.weight</c>).</summary>
    public Dictionary<string, Tensor> Weights { get; }

    /// <summary>For the MXFP4 layout, every MoE layer's experts by layer index, for <see cref="GenericTransformer.LoadPackedExperts"/>; empty for the BF16 layout, whose experts are in <see cref="Weights"/>.</summary>
    public Dictionary<int, IReadOnlyList<PackedMxfp4Expert>> PackedExperts { get; }

    /// <summary>Opens <paramref name="directory"/> and reads its weights.</summary>
    /// <exception cref="HartsyInferenceException">The config is not an Ergo layout the engine runs, or the checkpoint's keys, shapes or dtypes do not match it.</exception>
    public static ErgoHfLoader Load(string directory, ErgoLoadOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        ErgoHfConfig config = ErgoHfConfig.Load(Path.Combine(directory, "config.json"));
        ShardedSafeTensorSet shards = ShardedSafeTensorSet.OpenIndex(directory, ShardOptions);
        ErgoHfLoader? loader = null;
        try
        {
            loader = new ErgoHfLoader(shards, config, options ?? new ErgoLoadOptions());
            ErgoWeightMap.Check(config, shards.Inventory.Select(static kv => new CheckpointTensorInfo(kv.Key, DTypeName(kv.Value.DType), Dims(kv.Value.Shape), kv.Value.ByteLength))).RequireComplete();
            loader.RequireExpertCopyBudget();
            loader.ReadAll();
        }
        catch
        {
            if (loader is not null) loader.Dispose();
            else shards.Dispose();
            throw;
        }
        return loader;
    }

    /// <summary>Opens only the shard files that hold layers <paramref name="firstLayer"/> to <paramref name="firstLayer"/> + <paramref name="count"/> - 1 of a (possibly partly downloaded) checkpoint and
    /// reads those layers as a <paramref name="count"/>-layer stack: layer <c>firstLayer</c> becomes engine layer 0, with stand-ins for the embedding, final norm and head that are never read: the embedding and head are filled with NaN, so logits taken from such a stack are visibly invalid, and the layers are meant to be driven with <c>ForwardEmbeds(..., applyFinalNorm: false)</c> only.
    /// For checking real weights a layer at a time against the reference, before the whole checkpoint is on disk.</summary>
    public static ErgoHfLoader LoadLayers(string directory, int firstLayer, int count, ErgoLoadOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        ErgoHfConfig config = ErgoHfConfig.Load(Path.Combine(directory, "config.json"));
        ArgumentOutOfRangeException.ThrowIfNegative(firstLayer);
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(firstLayer + count, config.NumHiddenLayers);
        using System.Text.Json.JsonDocument index = System.Text.Json.JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "model.safetensors.index.json")));
        HashSet<string> files = new(StringComparer.Ordinal);
        foreach (System.Text.Json.JsonProperty entry in index.RootElement.GetProperty("weight_map").EnumerateObject())
        {
            if (!entry.Name.StartsWith("layers.", StringComparison.Ordinal)) continue;
            int dot = entry.Name.IndexOf('.', 7);
            if (dot > 0 && int.TryParse(entry.Name.AsSpan(7, dot - 7), out int layer) && layer >= firstLayer && layer < firstLayer + count) files.Add(entry.Value.GetString()!);
        }
        string[] paths = [.. files.Select(f => Path.Combine(directory, f))];
        foreach (string path in paths)
            if (!File.Exists(path)) throw new HartsyInferenceException($"Layers {firstLayer} to {firstLayer + count - 1} are in {Path.GetFileName(path)}, which is not in '{directory}'.");
        ShardedSafeTensorSet shards = ShardedSafeTensorSet.OpenFiles(paths, ShardOptions);
        ErgoHfLoader? loader = null;
        try
        {
            loader = new ErgoHfLoader(shards, config, options ?? new ErgoLoadOptions(), firstLayer, count);
            loader.RequireExpertCopyBudget();
            loader.ReadStandIns();
            for (int layer = firstLayer; layer < firstLayer + count; layer++) loader.ReadLayer(layer);
        }
        catch
        {
            if (loader is not null) loader.Dispose();
            else shards.Dispose();
            throw;
        }
        return loader;
    }

    /// <summary>A <see cref="GenericTransformer"/> loaded with these weights and experts. It borrows this loader's tensors: dispose it first, then this.</summary>
    public GenericTransformer CreateTransformer() => CreateTransformer(Transformer);

    /// <summary>As <see cref="CreateTransformer()"/> over <paramref name="config"/>, which tests alter to show a wrong convention is caught.</summary>
    internal GenericTransformer CreateTransformer(TransformerConfig config)
    {
        GenericTransformer transformer = new(config);
        try
        {
            transformer.LoadWeights(Weights, "model", "lm_head.weight");
            foreach ((int layer, IReadOnlyList<PackedMxfp4Expert> experts) in PackedExperts) transformer.LoadPackedExperts(layer, experts);
        }
        catch
        {
            transformer.Dispose();
            throw;
        }
        return transformer;
    }

    private static long[] Dims(TensorShape shape) => [.. Enumerable.Range(0, shape.Rank).Select(i => shape[i])];

    private static string DTypeName(DType type) =>
        type == DType.F32 ? "F32" : type == DType.BF16 ? "BF16" : type == DType.U8 ? "U8" : type.Name;

    /// <summary>Refuses a BF16 checkpoint whose per-expert <c>[out, in]</c> copies, over every MoE layer, would exceed the budget, before any of them is made.</summary>
    private void RequireExpertCopyBudget()
    {
        if (Config.Quantization == ErgoQuantization.Mxfp4) return;
        long moeLayers = Enumerable.Range(0, Config.NumHiddenLayers).Count(Config.IsMoeLayer);
        long perLayer = 2L * Config.NumExperts * Config.HiddenSize * Config.MoeIntermediateSize * (_options.WidenToF32 ? 4 : 2);
        if (perLayer * moeLayers > _options.MaxExpertCopyBytes)
            throw new HartsyInferenceException($"The BF16 expert stacks of {moeLayers} MoE layers need {perLayer * moeLayers >> 20} MiB as per-expert [out, in] copies, over the "
                + $"{_options.MaxExpertCopyBytes >> 20} MiB budget. Use the MXFP4 checkpoint, which the engine reads in place.");
    }

    private void ReadAll()
    {
        Weights["model.embed_tokens.weight"] = Borrow("tok_embeddings.weight");
        Weights["model.norm.weight"] = Borrow("norm.weight");
        Weights["lm_head.weight"] = Matrix("output.weight");
        for (int layer = 0; layer < Config.NumHiddenLayers; layer++) ReadLayer(layer);
    }

    /// <summary>Stand-ins for the tensors a layer-range load does not read: a 4-row NaN embedding and head (never a plausible-looking one) and a unit final norm.</summary>
    private void ReadStandIns()
    {
        int hidden = Config.HiddenSize;
        Tensor embed = Own(new Tensor(new TensorShape(4, hidden), DType.F32));
        Tensor head = Own(new Tensor(new TensorShape(4, hidden), DType.F32));
        Tensor norm = Own(new Tensor(new TensorShape(hidden), DType.F32));
        embed.AsSpan<float>().Fill(float.NaN);
        head.AsSpan<float>().Fill(float.NaN);
        norm.AsSpan<float>().Fill(1f);
        Weights["model.embed_tokens.weight"] = embed;
        Weights["lm_head.weight"] = head;
        Weights["model.norm.weight"] = norm;
    }

    private void ReadLayer(int layer)
    {
        // A layer-range load numbers its engine layers from 0.
        string n = $"layers.{layer}.", e = $"model.layers.{layer - _firstLayer}.";
        Weights[e + "self_attn.qkv_proj.weight"] = Matrix(n + "attention.wqkv.weight");
        Weights[e + "self_attn.o_proj.weight"] = Matrix(n + "attention.wo.weight");
        Weights[e + "self_attn.q_norm.weight"] = Borrow(n + "attention.q_norm.weight");
        Weights[e + "self_attn.k_norm.weight"] = Borrow(n + "attention.k_norm.weight");
        Weights[e + "input_layernorm.weight"] = Borrow(n + "attention_norm.weight");
        Weights[e + "post_attention_layernorm.weight"] = Borrow(n + "post_attention_norm.weight");
        Weights[e + "pre_feedforward_layernorm.weight"] = Borrow(n + "ffn_norm.weight");
        Weights[e + "post_feedforward_layernorm.weight"] = Borrow(n + "post_ffn_norm.weight");
        Gate(e + "post_attention_residual_gate", Borrow(n + "post_attention_residual.scale"));
        Gate(e + "post_feedforward_residual_gate", Borrow(n + "post_ffn_residual.scale"));
        if (!Config.IsMoeLayer(layer))
        {
            Weights[e + "mlp.up_proj.weight"] = Matrix(n + "feed_forward.up.weight");
            Weights[e + "mlp.down_proj.weight"] = Matrix(n + "feed_forward.down.weight");
            return;
        }
        string f = n + "feed_forward.", m = e + "mlp.";
        // The router is read in F32; the checkpoint stores it (hidden, experts).
        Weights[m + "gate.weight"] = Own(Transposed(Borrow(f + "gate_kernel"), toF32: true));
        Weights[m + "gate.e_score_correction_bias"] = Borrow(f + "router_bias");
        Weights[m + "post_expert_norm.weight"] = Borrow(f + "expert_output_norm.scale");
        // The shared projections are stored (in, out); the engine reads (out, in).
        Weights[m + "shared_expert.up_proj.weight"] = Own(Transposed(Borrow(f + "shared_up_proj"), _options.WidenToF32));
        Weights[m + "shared_expert.down_proj.weight"] = Own(Transposed(Borrow(f + "shared_down_proj"), _options.WidenToF32));
        Weights[m + "shared_expert.norm.weight"] = Borrow(f + "shared_expert_output_norm.scale");
        if (Config.Quantization == ErgoQuantization.Mxfp4) PackedExperts[layer - _firstLayer] = PackedLayerExperts(f);
        else BfloatExperts(layer, f, m);
    }

    /// <summary>The learned residual-gate parameter as the <c>alpha</c> and <c>beta</c> vectors the residual join reads: <c>beta = σ(g)</c> and <c>alpha = sqrt(σ(−g)(1 + β))</c>, with no floor.</summary>
    private void Gate(string key, Tensor scale)
    {
        (Tensor alpha, Tensor beta) = ResidualGateWeights.Resolve(scale, temperature: 1f, alphaSquaredFloor: _options.ResidualAlphaSquaredFloor);
        Weights[key + ".alpha"] = Own(alpha);
        Weights[key + ".beta"] = Own(beta);
    }

    /// <summary>Each expert's up and down projection as views of the packed stacks <c>[E, out, in / 2]</c> and their scales <c>[E, out, in / 32]</c>: nothing is read, copied or widened.</summary>
    private List<PackedMxfp4Expert> PackedLayerExperts(string f)
    {
        long experts = Config.NumExperts, hidden = Config.HiddenSize, moe = Config.MoeIntermediateSize;
        Tensor up = Borrow(f + "up_proj"), upScale = Borrow(f + "up_proj_scale"), down = Borrow(f + "down_proj"), downScale = Borrow(f + "down_proj_scale");
        List<PackedMxfp4Expert> result = new((int)experts);
        for (int i = 0; i < experts; i++)
        {
            PackedMxfp4Projection upProjection = PackedMxfp4Projection.Create(Slice(up, i, moe, hidden / 2), Slice(upScale, i, moe, hidden / 32), moe, hidden, $"{f}up_proj[{i}]");
            PackedMxfp4Projection downProjection = PackedMxfp4Projection.Create(Slice(down, i, hidden, moe / 2), Slice(downScale, i, hidden, moe / 32), hidden, moe, $"{f}down_proj[{i}]");
            result.Add(new PackedMxfp4Expert(null, upProjection, downProjection));
        }
        return result;
    }

    private Tensor Slice(Tensor stack, long expert, long rows, long cols) => Own(Own(stack.SliceRows(expert, 1)).Reshape(new TensorShape(rows, cols)));

    /// <summary>The BF16 repo's experts: stacks <c>[E, in, out]</c> become one <c>[out, in]</c> copy per expert (the tiny fixtures only; the real repo is refused by the byte budget).</summary>
    private void BfloatExperts(int layer, string f, string m)
    {
        long experts = Config.NumExperts, hidden = Config.HiddenSize, moe = Config.MoeIntermediateSize;
        Tensor up = Borrow(f + "up_proj"), down = Borrow(f + "down_proj");
        for (int i = 0; i < experts; i++)
        {
            Weights[$"{m}experts.{i}.up_proj.weight"] = Own(Transposed(Own(Own(up.SliceRows(i, 1)).Reshape(new TensorShape(hidden, moe))), _options.WidenToF32));
            Weights[$"{m}experts.{i}.down_proj.weight"] = Own(Transposed(Own(Own(down.SliceRows(i, 1)).Reshape(new TensorShape(moe, hidden))), _options.WidenToF32));
        }
    }

    private Tensor Borrow(string name) => Own(_shards.GetTensor(name));

    private Tensor Own(Tensor tensor)
    {
        _owned.Add(tensor);
        return tensor;
    }

    /// <summary>A matrix as the engine reads it: the stored BF16 view, or an F32 copy when widening was asked for.</summary>
    private Tensor Matrix(string name)
    {
        Tensor stored = Borrow(name);
        return _options.WidenToF32 && stored.DType == DType.BF16 ? Own(GenericTransformer.EnsureF32(stored)) : stored;
    }

    /// <summary>A transposed copy of the <c>[a, b]</c> F32 or BF16 matrix <paramref name="source"/> as <c>[b, a]</c>, in F32 when asked or when the source is F32. Tiled and run on every core: the real
    /// shared-expert projections are 8192 x 8192 and there are 126 of them.</summary>
    private static unsafe Tensor Transposed(Tensor source, bool toF32)
    {
        if (source.Shape.Rank != 2) throw new InvalidDataException($"Cannot transpose a rank-{source.Shape.Rank} tensor.");
        if (source.DType != DType.F32 && source.DType != DType.BF16) throw new InvalidDataException($"Cannot transpose a {source.DType} tensor.");
        long a = source.Shape[0], b = source.Shape[1];
        bool wide = toF32 || source.DType == DType.F32;
        Tensor result = new(new TensorShape(b, a), wide ? DType.F32 : DType.BF16);
        byte* from = (byte*)source.DataPointer, to = (byte*)result.DataPointer;
        bool sourceF32 = source.DType == DType.F32;
        const long Tile = 64;
        long tilesA = (a + Tile - 1) / Tile;
        System.Threading.Tasks.Parallel.For(0, tilesA, tileA =>
        {
            long i0 = tileA * Tile, i1 = Math.Min(a, i0 + Tile);
            for (long j0 = 0; j0 < b; j0 += Tile)
            {
                long j1 = Math.Min(b, j0 + Tile);
                for (long i = i0; i < i1; i++)
                    for (long j = j0; j < j1; j++)
                    {
                        long src = i * b + j, dst = j * a + i;
                        if (sourceF32) ((float*)to)[dst] = ((float*)from)[src];
                        else if (wide) ((float*)to)[dst] = BitConverter.Int32BitsToSingle(((ushort*)from)[src] << 16);
                        else ((ushort*)to)[dst] = ((ushort*)from)[src];
                    }
            }
        });
        return result;
    }

    /// <summary>Releases every tensor this loader made or borrowed, and the mapped shards.</summary>
    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
        _owned.Clear();
        Weights.Clear();
        PackedExperts.Clear();
        _shards.Dispose();
    }
}

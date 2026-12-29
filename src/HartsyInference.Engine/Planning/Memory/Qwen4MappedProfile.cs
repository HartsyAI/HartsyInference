using HartsyInference.Core.Backends.Gpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Qwen4;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Host working set for a single CUDA text trunk with cold file reads and no whole-table warm-up.</summary>
internal static class Qwen4MappedProfile
{
    private const long Page = 4096;
    private const long Reserve = 512L << 20;
    private const long Chunk = MappedUploadStaging.DefaultChunkBytes;

    /// <summary>Keep the full-context allowance for placement and expert cache sizing. On the loaded
    /// device route, a short sequence that cannot start the sparse indexer needs only one pass's
    /// activations and the larger of its attention and per-layer embedding temporaries.</summary>
    internal static long RunScratch(TextPlacement plan, int heads, int pendingRows, long streamWidth, int embeddingWidth, long reach)
    {
        long full = plan.Qwen4PrefillBytes;
        if (plan.Qwen4MappedRun is null || plan.Devices.Count != 1 || plan.AssumedContext
            || plan.PromptTokens is not > 0 || plan.MaxNewTokens is not > 0 || plan.Qwen4PrefillBytesPerToken <= 0
            || heads <= 0 || streamWidth <= 0 || embeddingWidth <= 0 || reach < 0)
            return full;
        // Count even the reusable part of the prompt, every output position and the attention padding.
        long rows = Qwen4Model.RequiredContextRows(plan.PromptTokens.Value, plan.MaxNewTokens.Value);
        if (rows > Math.Min(Qwen4Model.DevicePassRows, pendingRows)) return full;
        checked
        {
            long activations = Qwen4Model.DevicePassRows * plan.Qwen4PrefillBytesPerToken;
            long attention = 2 * rows * rows * heads * sizeof(float); // scores and probabilities
            // ForwardRows holds the input, key, normalized key/query, gated values, convolution window,
            // accumulator, activation, delta and output. Allow a full-width value and tap, plus both tails.
            long ple = ((12 * rows + 2 * reach) * streamWidth + rows * embeddingWidth) * sizeof(float);
            return Math.Min(full, activations + Math.Max(attention, ple));
        }
    }

    /// <summary>Retain the resident guard and zero both incremental costs if the bounded route is unavailable.</summary>
    internal static long RequiredBytes(IEnumerable<GgufTensorDescriptor> trunk, GgufMetadata metadata, int deviceCount,
        int contextTokens, out long runWindow, out long extraCommit)
    {
        runWindow = extraCommit = 0;
        GgufTensorDescriptor[] tensors = [.. trunk];
        long resident = checked((long)Math.Ceiling(TextService.Qwen4HostRamBytes(tensors, out _, out double owned, metadata)));
        if (deviceCount != 1 || contextTokens < 1 || Environment.SystemPageSize != Page
            || metadata.GetString("general.architecture") != SsmLanguageModel.Qwen4GgufArchitecture
            || EngineKnobs.SdpaNoTf32.Value || !EngineKnobs.Qwen4DeviceNgramRows.Value)
            return resident;

        int layers = metadata.GetInteger("qwen4exp.block_count") - Qwen4MtpLayout.DraftLayers(metadata);
        int count = metadata.GetInteger("qwen4exp.expert_count"), topK = metadata.GetInteger("qwen4exp.expert_used_count");
        int hidden = metadata.GetInteger("qwen4exp.embedding_length"), inner = metadata.GetInteger("qwen4exp.expert_feed_forward_length");
        bool[]? recurrent = metadata.GetBoolArray("qwen4exp.attention.recurrent_layers");
        if (layers < 1 || layers > tensors.Length / 3 || count < 1 || topK < 1 || topK > count || hidden < 1 || inner < 1
            || recurrent is null || recurrent.Length < layers) return resident;

        int order = metadata.GetInteger("qwen4exp.ple.ngram_size"), perOrder = metadata.GetInteger("qwen4exp.ple.heads_per_ngram");
        if (metadata.GetIntArray("qwen4exp.ple.layers") is not [int ple] || ple < 0 || ple >= layers
            || order < 2 || perOrder < 1 || (long)(order - 1) * perOrder > int.MaxValue) return resident;
        int heads = Qwen4Config.PleHeadsOf(order, perOrder);
        int rows = Math.Min(contextTokens, Qwen4Model.DevicePassRows);
        long[] dense = new long[layers], experts = new long[layers];
        int[] projections = new int[layers];
        long globals = 0, tokenPages = 0, plePages = 0, decoded = 0;
        bool head = false;
        checked
        {
            foreach (GgufTensorDescriptor t in tensors)
            {
                long bytes = Tensor.ComputeByteSize(t.Shape, t.DType);
                if (t.Name == "token_embd.weight")
                {
                    if (tokenPages != 0 || !Table(t) || t.Shape[0] != hidden) return resident;
                    tokenPages = Rows(t, rows);
                }
                else if (t.Name == "per_layer_token_embd.weight")
                {
                    if (plePages != 0 || !Table(t)) return resident;
                    plePages = Rows(t, (long)heads * rows);
                    decoded = (long)rows * heads * t.Shape[0] * sizeof(float);
                }
                else if (t.Name == "output.weight")
                {
                    if (head || t.Shape.Rank != 2 || t.Shape[0] != hidden) return resident;
                    head = true;
                }
                else if (WeightCastProfile.TryLayer(t.Name, out int layer, out int dot) && layer < layers)
                {
                    int mask = t.Name[(dot + 1)..] switch
                    {
                        "ffn_gate_exps.weight" => 1,
                        "ffn_up_exps.weight" => 2,
                        "ffn_down_exps.weight" => 4,
                        _ => 0,
                    };
                    if (mask == 0)
                    {
                        dense[layer] += Pages(bytes);
                        continue;
                    }
                    if ((projections[layer] & mask) != 0 || t.Shape.Rank != 3 || t.Shape[2] != count
                        || t.Shape[0] != (mask == 4 ? inner : hidden) || t.Shape[1] != (mask == 4 ? hidden : inner)
                        || TextPlacementDemandReader.ExpertsHostReason([t.DType], hidden, inner) is not null) return resident;
                    projections[layer] |= mask;
                    experts[layer] += Pages(bytes);
                }
                else globals += Pages(bytes);
            }
            if (!head || tokenPages == 0 || plePages == 0 || projections.Any(static mask => mask != 7)) return resident;

            // Conversion visits one layer at a time. Mapped CUDA uploads fence each chunk, including the logits head.
            long source = globals + Math.Max(dense.Max(), Pages(Chunk));
            // A pass can touch every expert. Allow a second layer for prefetch, even during cache seeding.
            long routed = Math.Min(experts.Sum(), 2 * experts.Max());
            long pages = Math.Max(routed, Math.Max(tokenPages, plePages));
            int linear = recurrent.Take(layers).Count(static value => value);
            long state = TextService.Qwen4StateMarkBytes(metadata) / Qwen4Model.DeviceStateCopies;
            if (linear > 0 && state == 0) return resident;
            // Advance joins the hidden rows from all passes while the current pass decodes its embeddings.
            long rowBytes = (long)hidden * sizeof(float);
            long scratch = Reserve + state * linear + rowBytes * contextTokens + Math.Max(decoded, rowBytes * rows);
            long window = source + pages + scratch;
            long required = (long)owned + Chunk + window;
            if (required >= resident) return resident;
            runWindow = window;
            extraCommit = Chunk + scratch;
            return required;
        }
    }

    private static bool Table(GgufTensorDescriptor tensor) =>
        tensor.Shape.Rank == 2 && tensor.Shape[0] > 0 && tensor.Shape[1] > 0
        && (tensor.DType == DType.F32
            ? tensor.Shape.ElementCount <= int.MaxValue
            : tensor.DType.IsQuantized && GgufCodecRegistry.Supports(tensor.DType)
                && tensor.Shape[0] % tensor.DType.BlockElementCount == 0);

    private static long Rows(GgufTensorDescriptor table, long count) =>
        Math.Min(Pages(Tensor.ComputeByteSize(table.Shape, table.DType)), checked(count * Pages(table.DType.ComputeByteCount(table.Shape[0]))));

    // A mapped range can begin at the final byte of a physical page.
    private static long Pages(long bytes) => checked((bytes + 2 * (Page - 1)) / Page * Page);
}

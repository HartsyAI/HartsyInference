using System.Reflection;
using System.Text;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>A tiny <c>clef2</c> GGUF written the way the real converter lays one out: the tiny Qwen4 trunk of <c>Fixtures/Qwen4/tiny_gguf</c> under the <c>clef2</c> key prefix, the
/// byte-level BPE vocabulary and merges of the tiny release's <c>tiktoken.model</c> (the specials of its <c>tokenizer_config.json</c> as control tokens, every other reserved slot as the
/// <c>[PAD&lt;id&gt;]</c> of the unused type, as the real file has them), and the joint head of <c>Fixtures/Clef2/tiny/joint_head.safetensors</c> under the <c>dec.*</c> and
/// <c>decision.*</c> names with the three scalars stored as the factors the head uses. Everything is F32, except with <c>packedHead</c>: then one head matrix is stored as Q8_0
/// and one as BF16, the two types the real file's head uses (<see cref="PackedHead"/>).</summary>
internal static class Clef2TinyGguf
{
    private static readonly string Fixtures = Path.Combine(AppContext.BaseDirectory, "Fixtures");

    /// <summary>The tiny release's vocabulary size, the trunk's embedding rows.</summary>
    public const int VocabSize = 512;

    /// <summary>The tiny release directory's fixture files (<c>tiktoken.model</c>, <c>tokenizer_config.json</c>, the head and its config).</summary>
    public static string ReleaseFixtures => Path.Combine(Fixtures, "Clef2", "tiny");

    /// <summary>The head tensors <c>Build(path, packedHead: true)</c> stores packed, by GGUF name: the global projection as Q8_0 and the first decoder layer's feed-forward input as BF16.</summary>
    public static readonly IReadOnlyDictionary<string, DType> PackedHead = new Dictionary<string, DType>(StringComparer.Ordinal)
    {
        ["decision.proj_global.weight"] = DType.Q8_0,
        ["dec.blk.2.ffn_up.weight"] = DType.BF16,
    };

    /// <summary>The trunk matrix <c>Build(path, packedTrunkMatrix: true)</c> stores as Q8_0 (the first two-dimensional <c>blk.*</c> weight whose rows are whole Q8_0 blocks), or null before a build.</summary>
    public static string? PackedTrunkMatrixName { get; private set; }

    public static string Build(string path, bool packedHead = false, bool packedTrunkMatrix = false)
    {
        string trunk = Path.Combine(Fixtures, "Qwen4", "tiny_gguf", "tiny_ple_qwen4exp_f32.gguf");
        using GgufLoader source = new();
        source.Load(trunk);
        FieldInfo field = typeof(GgufMetadata).GetField("_values", BindingFlags.NonPublic | BindingFlags.Instance)!;
        Dictionary<string, object> values = (Dictionary<string, object>)field.GetValue(source.Metadata)!;
        using SafeTensorsLoader head = new();
        head.Load(Path.Combine(ReleaseFixtures, "joint_head.safetensors"));
        using GgufWriter writer = new(path);
        foreach (KeyValuePair<string, object> kv in values)
        {
            if (kv.Key.StartsWith("tokenizer.", StringComparison.Ordinal))
            {
                continue;
            }
            string key = kv.Key.StartsWith("qwen4exp.", StringComparison.Ordinal) ? "clef2" + kv.Key["qwen4exp".Length..] : kv.Key;
            writer.SetMetadata(key, kv.Key == "general.architecture" ? "clef2" : kv.Value);
        }
        (string[] tokens, string[] merges, int[] types) = Vocabulary();
        writer.SetMetadata("tokenizer.ggml.model", "gpt2");
        writer.SetMetadata("tokenizer.ggml.pre", "qwen4");
        writer.SetMetadata("tokenizer.ggml.tokens", tokens);
        writer.SetMetadata("tokenizer.ggml.token_type", types);
        writer.SetMetadata("tokenizer.ggml.merges", merges);
        writer.SetMetadata("clef2.decision.type", "clef");
        writer.SetMetadata("clef2.decision.routing_block_count", 2u);
        writer.SetMetadata("clef2.decision.block_count", 2u);
        writer.SetMetadata("clef2.decision.head_count", 4u);
        List<Tensor> trunkPacked = [];
        PackedTrunkMatrixName = null;
        foreach (GgufTensorDescriptor desc in source.Descriptors.Values)
        {
            // Each tensor goes back in the header's own (ggml) order: GetTensor hands out row-major [out, in], which would swap the file's shape.
            Tensor ggmlOrder = source.GetTensor(desc.Name).Reshape(new TensorShape([.. Enumerable.Range(0, desc.Shape.Rank).Reverse().Select(i => desc.Shape[i])]));
            if (packedTrunkMatrix && PackedTrunkMatrixName is null && desc.Name.StartsWith("blk.", StringComparison.Ordinal) && desc.Name.EndsWith(".weight", StringComparison.Ordinal)
                && desc.Shape.Rank == 2 && desc.Shape[0] % 32 == 0)
            {
                PackedTrunkMatrixName = desc.Name;
                Tensor q8 = GgufQuantizer.Quantize(ggmlOrder, DType.Q8_0);
                trunkPacked.Add(q8);
                writer.AddTensor(desc.Name, q8);
                continue;
            }
            writer.AddTensor(desc.Name, ggmlOrder);
        }
        List<Tensor> packed = [.. trunkPacked];
        try
        {
            AddHead(new Sink(writer, packedHead ? PackedHead : new Dictionary<string, DType>(), packed), head);
            writer.Flush();
        }
        finally
        {
            foreach (Tensor t in packed)
            {
                t.Dispose();
            }
        }
        return path;
    }

    /// <summary>Hands a head tensor to the writer as it is, or packed as <see cref="PackedHead"/> asks.</summary>
    private sealed class Sink(GgufWriter writer, IReadOnlyDictionary<string, DType> packedTypes, List<Tensor> packed)
    {
        public void AddTensor(string name, Tensor tensor)
        {
            if (!packedTypes.TryGetValue(name, out DType type))
            {
                writer.AddTensor(name, tensor);
                return;
            }
            Tensor converted = type == DType.BF16 ? tensor.CastTo(DType.BF16) : GgufQuantizer.Quantize(tensor, type);
            packed.Add(converted);
            writer.AddTensor(name, converted);
        }
    }

    /// <summary>The head's tensors under the converter's names: the attention's fused <c>in_proj</c> split into q, k and v, the output layer's matrix as a vector.</summary>
    private static void AddHead(Sink writer, SafeTensorsLoader head)
    {
        for (int i = 0; i < 2; i++)
        {
            string e = $"evidence_layers.{i}.", b = $"dec.blk.{i}.";
            Qkv(writer, head, e + "attention.in_proj_", b + "cross_attn_");
            Copy(writer, head, e + "attention.out_proj.", b + "cross_attn_o.");
            Copy(writer, head, e + "feedforward.0.", b + "ffn_up.");
            Copy(writer, head, e + "feedforward.3.", b + "ffn_down.");
            Copy(writer, head, e + "feedforward_norm.", b + "ffn_norm.");
            Copy(writer, head, e + "memory_norm.", b + "cross_attn_norm_kv.");
            Copy(writer, head, e + "query_norm.", b + "cross_attn_norm.");
        }
        for (int j = 0; j < 2; j++)
        {
            string l = $"layers.{j}.", b = $"dec.blk.{2 + j}.";
            Qkv(writer, head, l + "self_attn.in_proj_", b + "attn_");
            Copy(writer, head, l + "self_attn.out_proj.", b + "attn_o.");
            Qkv(writer, head, l + "multihead_attn.in_proj_", b + "cross_attn_");
            Copy(writer, head, l + "multihead_attn.out_proj.", b + "cross_attn_o.");
            Copy(writer, head, l + "linear1.", b + "ffn_up.");
            Copy(writer, head, l + "linear2.", b + "ffn_down.");
            Copy(writer, head, l + "norm1.", b + "attn_norm.");
            Copy(writer, head, l + "norm2.", b + "cross_attn_norm.");
            Copy(writer, head, l + "norm3.", b + "ffn_norm.");
        }
        foreach ((string from, string to) in new[]
        {
            ("field_norm.", "decision.field_norm."), ("hidden_norm.", "decision.hidden_norm."), ("option_norm.", "decision.option_norm."),
            ("option_summary_norm.", "decision.option_summary_norm."), ("residual_scorer.0.", "decision.scorer."),
        })
        {
            Copy(writer, head, from, to);
        }
        foreach ((string from, string to) in new[]
        {
            ("global_projection.weight", "decision.proj_global.weight"), ("memory_projection.weight", "decision.proj_memory.weight"),
            ("option_context_projection.weight", "decision.proj_option_context.weight"), ("option_lexical_projection.weight", "decision.proj_option_lexical.weight"),
            ("option_question_projection.weight", "decision.proj_option_question.weight"), ("question_projection.weight", "decision.proj_question.weight"),
            ("type_embedding.weight", "token_types.weight"),
        })
        {
            writer.AddTensor(to, F32(head, from));
        }
        float[] scorer = F32(head, "residual_scorer.3.weight").AsReadOnlySpan<float>().ToArray();
        writer.AddTensor("decision.scorer_out.weight", HostMath.Tensor(scorer, scorer.Length));
        writer.AddTensor("decision.scorer_out.bias", F32(head, "residual_scorer.3.bias"));
        float prior = Scalar(head, "prior_logit_scale"), joint = Scalar(head, "joint_logit_scale"), gate = Scalar(head, "residual_gate");
        float[] scales = [MathF.Exp(MathF.Min(prior, MathF.Log(100f))), MathF.Exp(MathF.Min(joint, MathF.Log(100f))), 1f / (1f + MathF.Exp(-gate))];
        writer.AddTensor("decision.scales", HostMath.Tensor(scales, 3));
    }

    private static void Copy(Sink writer, SafeTensorsLoader head, string from, string to)
    {
        writer.AddTensor(to + "weight", F32(head, from + "weight"));
        writer.AddTensor(to + "bias", F32(head, from + "bias"));
    }

    private static void Qkv(Sink writer, SafeTensorsLoader head, string from, string to)
    {
        using Tensor weight = F32(head, from + "weight");
        using Tensor bias = F32(head, from + "bias");
        float[] w = weight.AsReadOnlySpan<float>().ToArray(), b = bias.AsReadOnlySpan<float>().ToArray();
        int rows = (int)weight.Shape[0] / 3, cols = (int)weight.Shape[1];
        string[] parts = ["q", "k", "v"];
        for (int p = 0; p < 3; p++)
        {
            // Row-major [rows, cols]; the writer lists the columns first, as ggml does.
            writer.AddTensor($"{to}{parts[p]}.weight", HostMath.Tensor(w[(p * rows * cols)..((p + 1) * rows * cols)], rows, cols));
            writer.AddTensor($"{to}{parts[p]}.bias", HostMath.Tensor(b[(p * rows)..((p + 1) * rows)], rows));
        }
    }

    private static Tensor F32(SafeTensorsLoader head, string name) => head.GetTensor(name).CastTo(DType.F32);

    private static float Scalar(SafeTensorsLoader head, string name)
    {
        using Tensor t = F32(head, name);
        return t.AsReadOnlySpan<float>()[0];
    }


    /// <summary>The vocabulary the converter would write for the tiny release: byte-level token strings, merges recovered from the ranks, specials and unused slots.</summary>
    private static (string[] Tokens, string[] Merges, int[] Types) Vocabulary()
    {
        List<byte[]> ranks = [];
        foreach (string line in File.ReadLines(Path.Combine(ReleaseFixtures, "tiktoken.model")))
        {
            string[] parts = line.Split(' ');
            if (parts.Length == 2)
            {
                ranks.Add(Convert.FromBase64String(parts[0]));
            }
        }
        Dictionary<string, int> rankOf = [];
        for (int i = 0; i < ranks.Count; i++)
        {
            rankOf[Convert.ToBase64String(ranks[i])] = i;
        }
        IReadOnlyDictionary<int, (string Content, bool Special)> added = TiktokenFileTokenizer.ReadAddedTokens(
            File.ReadAllText(Path.Combine(ReleaseFixtures, "tokenizer_config.json")), "tokenizer_config.json", required: false);
        string[] tokens = new string[VocabSize];
        int[] types = new int[VocabSize];
        List<string> merges = [];
        for (int id = 0; id < VocabSize; id++)
        {
            if (id < ranks.Count)
            {
                tokens[id] = ByteLevel(ranks[id]);
                types[id] = 1;
                if (ranks[id].Length > 1)
                {
                    List<byte[]> pieces = Split(ranks[id], id, rankOf);
                    merges.Add(ByteLevel(pieces[0]) + " " + ByteLevel(pieces[1]));
                }
            }
            else if (added.TryGetValue(id, out (string Content, bool Special) token))
            {
                tokens[id] = token.Content;
                types[id] = 3;
            }
            else
            {
                tokens[id] = $"[PAD{id}]";
                types[id] = 5;
            }
        }
        return (tokens, [.. merges], types);
    }

    /// <summary>tiktoken's <c>bpe(mergeable_ranks, token, max_rank)</c>: merges the pair of lowest rank below <paramref name="maxRank"/> until two pieces are left.</summary>
    private static List<byte[]> Split(byte[] token, int maxRank, Dictionary<string, int> rankOf)
    {
        List<byte[]> parts = [.. token.Select(static b => new[] { b })];
        while (parts.Count > 2)
        {
            int best = -1, bestRank = maxRank;
            for (int i = 0; i < parts.Count - 1; i++)
            {
                if (rankOf.TryGetValue(Convert.ToBase64String([.. parts[i], .. parts[i + 1]]), out int rank) && rank < bestRank)
                {
                    best = i;
                    bestRank = rank;
                }
            }
            if (best < 0)
            {
                break;
            }
            parts[best] = [.. parts[best], .. parts[best + 1]];
            parts.RemoveAt(best + 1);
        }
        return parts;
    }

    /// <summary>GPT-2's byte to printable-character map applied to every byte.</summary>
    private static string ByteLevel(byte[] bytes)
    {
        StringBuilder text = new();
        foreach (byte b in bytes)
        {
            text.Append(ByteChar[b]);
        }
        return text.ToString();
    }

    private static readonly char[] ByteChar = BuildByteChars();

    private static char[] BuildByteChars()
    {
        List<int> keep = [.. Enumerable.Range('!', '~' - '!' + 1), .. Enumerable.Range(0xA1, 0xAC - 0xA1 + 1), .. Enumerable.Range(0xAE, 0xFF - 0xAE + 1)];
        char[] map = new char[256];
        int extra = 0;
        for (int b = 0; b < 256; b++)
        {
            map[b] = (char)(keep.Contains(b) ? b : 256 + extra++);
        }
        return map;
    }
}

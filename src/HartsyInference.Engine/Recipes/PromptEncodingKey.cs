using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;

namespace HartsyInference.Engine.Recipes;

/// <summary>What a MiniMax-H3 text encode depends on, reduced to one SHA-256 digest: the built presentation the encoder
/// reads, the vision inputs it is handed, and the request's knob profile.</summary>
/// <remarks><para>The key is taken from the presentation rather than from request fields, so whatever changes the token
/// ids, tags, vision-block sizes or prompt weights changes the key: the prompt text, the tokenizer, the label template,
/// the weighting syntax, and the kind, order and geometry of every condition. Vision inputs are keyed by dtype, shape and
/// a digest of their bytes, which covers the resize, crop and sampled frames that produced them.</para>
/// <para>Encoder identity is not in the key. A <see cref="PromptEncodingCache"/> belongs to one pipeline instance, and
/// the engine already keys pipelines on their components (text-encoder file, LoRA stack), so one cache only ever sees
/// one checkpoint and one backend.</para>
/// <para>Knob overrides set host-wide (<c>KnobStore.Set</c>, the settings file, a run profile) are not in the key; only
/// the per-request <see cref="KnobProfileScope"/> profile is, because that is the layer that can differ between two
/// requests served by the same pipeline.</para></remarks>
internal sealed class PromptEncodingKey : IEquatable<PromptEncodingKey>
{
    private const string Domain = "minimax-h3-text-encode/v1";

    private readonly byte[] _digest;
    private readonly int _hash;

    private PromptEncodingKey(byte[] digest)
    {
        _digest = digest;
        _hash = BitConverter.ToInt32(digest, 0);
    }

    /// <summary>The key for encoding <paramref name="presentation"/> with <paramref name="visionInputs"/> (one per vision
    /// block, in order) under <paramref name="knobs"/>.</summary>
    internal static PromptEncodingKey For(MiniMaxH3TextEncoding.Encoded presentation, IReadOnlyList<Tensor>? visionInputs,
        KnobProfile? knobs)
    {
        ArgumentNullException.ThrowIfNull(presentation);
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendText(hash, Domain);

        AppendInts(hash, presentation.TokenIds);
        AppendInts(hash, presentation.ModalityTags);
        AppendInt(hash, presentation.TagRuns.Count);
        foreach (MiniMaxH3TextEncoding.TagRun run in presentation.TagRuns)
        {
            AppendInt(hash, run.Start);
            AppendInt(hash, run.Stop);
            AppendInt(hash, run.Tag);
        }
        AppendInt(hash, presentation.VisionBlockTokenCounts.Count);
        foreach (int count in presentation.VisionBlockTokenCounts)
        {
            AppendInt(hash, count);
        }
        AppendInt(hash, presentation.TextSegments.Count);
        foreach (string segment in presentation.TextSegments)
        {
            AppendText(hash, segment);
        }
        if (presentation.PromptWeights is float[] weights)
        {
            AppendInt(hash, 1);
            AppendInt(hash, weights.Length);
            hash.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(weights.AsSpan()));
        }
        else
        {
            AppendInt(hash, 0);
        }

        AppendInt(hash, visionInputs?.Count ?? 0);
        foreach (Tensor input in visionInputs ?? [])
        {
            AppendText(hash, input.DType.Name);
            AppendInt(hash, input.Shape.Rank);
            for (int d = 0; d < input.Shape.Rank; d++)
            {
                AppendLong(hash, input.Shape[d]);
            }
            ReadOnlySpan<byte> bytes = input.AsReadOnlySpan<byte>();
            AppendLong(hash, bytes.Length);
            hash.AppendData(bytes);
        }

        if (knobs is null)
        {
            AppendInt(hash, 0);
        }
        else
        {
            AppendInt(hash, 1);
            AppendInt(hash, knobs.Values.Count);
            foreach (KeyValuePair<string, object?> pin in knobs.Values.OrderBy(p => p.Key, StringComparer.Ordinal))
            {
                AppendText(hash, pin.Key);
                AppendText(hash, pin.Value?.GetType().FullName ?? "null");
                AppendText(hash, Convert.ToString(pin.Value, CultureInfo.InvariantCulture) ?? string.Empty);
            }
        }

        return new PromptEncodingKey(hash.GetHashAndReset());
    }

    public bool Equals(PromptEncodingKey? other) =>
        other is not null && _digest.AsSpan().SequenceEqual(other._digest);

    public override bool Equals(object? obj) => Equals(obj as PromptEncodingKey);

    public override int GetHashCode() => _hash;

    public override string ToString() => Convert.ToHexString(_digest);

    private static void AppendInt(IncrementalHash hash, int value)
    {
        Span<byte> buffer = stackalloc byte[sizeof(int)];
        BitConverter.TryWriteBytes(buffer, value);
        hash.AppendData(buffer);
    }

    private static void AppendLong(IncrementalHash hash, long value)
    {
        Span<byte> buffer = stackalloc byte[sizeof(long)];
        BitConverter.TryWriteBytes(buffer, value);
        hash.AppendData(buffer);
    }

    private static void AppendInts(IncrementalHash hash, int[] values)
    {
        AppendInt(hash, values.Length);
        hash.AppendData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(values.AsSpan()));
    }

    private static void AppendText(IncrementalHash hash, string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        AppendInt(hash, bytes.Length);
        hash.AppendData(bytes);
    }
}

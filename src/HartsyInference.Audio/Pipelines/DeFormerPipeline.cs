using System.Security.Cryptography;
using HartsyInference.Audio.Models.DeFormer;
using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;

namespace HartsyInference.Audio.Pipelines;

/// <summary>Local-only inference for the original DeFormer S and M release checkpoints (CC BY-NC 4.0).</summary>
public sealed class DeFormerPipeline : IDisposable
{
    /// <summary>Required input and output rate in Hz.</summary>
    public const int SampleRate = DeFormerSpectrum.SampleRate;

    /// <summary>Source order shared by S and M.</summary>
    public static IReadOnlyList<string> Sources { get; } = Array.AsReadOnly(new[]
    {
        "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"
    });

    private readonly IReadOnlyDictionary<string, Tensor> _weights;
    private readonly IDisposable _owner;
    private bool _disposed;

    /// <summary>Check the original file before passing its tensors to native kernels. Never downloads a checkpoint.</summary>
    public DeFormerPipeline(string path, string variant)
    {
        (long bytes, string sha) = variant switch
        {
            "deformer_s" => (184163829, "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718"),
            "deformer_m" => (610106807, "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae"),
            _ => throw new ArgumentException("Choose deformer_s or deformer_m.", nameof(variant))
        };
        using FileStream file = File.OpenRead(path);
        if (file.Length != bytes || !Convert.ToHexString(SHA256.HashData(file)).Equals(sha, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException($"Expected the original facebook/DeFormer {variant}.pt checkpoint.");
        }
        (_weights, _owner) = PytorchEnvelopeReader.Read(path, "model", "", DType.F32);
    }

    /// <summary>Separate stereo float samples in source order, using four-second windows and a floored periodic Hann blend.</summary>
    public (float[] Left, float[] Right)[] Separate(IBackend backend, float[] left, float[] right, double overlap = 0.5,
        CancellationToken cancel = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        if (left.Length == 0 || left.Length != right.Length)
            throw new ArgumentException("Expected two non-empty channels of the same length.");
        if (!double.IsFinite(overlap) || overlap < 0 || overlap >= 1)
            throw new ArgumentOutOfRangeException(nameof(overlap));
        DeFormerNetwork model = new(backend, _weights);
        return Blend(left.Length, Sources.Count, DeFormerSpectrum.Segment, overlap, (start, count) =>
            model.Separate(DeFormerSpectrum.Encode(left.AsSpan(start, count), right.AsSpan(start, count)), cancel), cancel);
    }

    /// <summary>Place the last window flush with the tail. Irregular overlaps use the sum of weights that actually landed.</summary>
    internal static (float[] Left, float[] Right)[] Blend(int length, int sources, int segment, double overlap,
        Func<int, int, (float[] Left, float[] Right)[]> run, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        int stride = Math.Max(1, (int)Math.Round(segment * (1 - overlap)));
        int last = Math.Max(0, length - segment);
        int count = Math.Min(length, segment);
        float[] window = HannWindow.Get(segment);
        float[] coverage = new float[length];
        (float[] Left, float[] Right)[] output = new (float[], float[])[sources];
        for (int s = 0; s < sources; s++) output[s] = (new float[length], new float[length]);
        int start = 0;
        while (true)
        {
            cancel.ThrowIfCancellationRequested();
            (float[] Left, float[] Right)[] stems = run(start, count);
            cancel.ThrowIfCancellationRequested();
            for (int i = 0; i < count; i++)
            {
                float weight = Math.Max(0.01f, window[i]);
                coverage[start + i] += weight;
                for (int s = 0; s < sources; s++)
                {
                    output[s].Left[start + i] += weight * stems[s].Left[i];
                    output[s].Right[start + i] += weight * stems[s].Right[i];
                }
            }
            if (start == last) break;
            start += Math.Min(last - start, stride);
        }
        foreach ((float[] l, float[] r) in output)
        {
            cancel.ThrowIfCancellationRequested();
            for (int i = 0; i < length; i++)
            {
                l[i] /= coverage[i];
                r[i] /= coverage[i];
            }
        }
        return output;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _owner.Dispose();
    }
}

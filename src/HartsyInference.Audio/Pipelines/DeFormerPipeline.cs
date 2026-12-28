using System.Security.Cryptography;
using HartsyInference.Audio.Models.DeFormer;
using HartsyInference.Audio.Preprocessing;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Audio.Pipelines;

/// <summary>Twelve-stem inference for the DeFormer S and M release checkpoints (CC BY-NC 4.0).</summary>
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

    /// <summary>Check the file before passing its tensors to native kernels. Never downloads a checkpoint.</summary>
    public DeFormerPipeline(string path, string variant)
    {
        using VerifiedCheckpoint checkpoint = new(path, variant);
        (_weights, _owner) = Load(checkpoint);
    }

    /// <summary>Share the closed set of known releases with header-only planning. A size match never authorizes loading.</summary>
    internal static (string Sha, bool Exported) Release(string variant, long bytes) =>
        (variant, bytes) switch
        {
            ("deformer_s", 184081160) => ("5f714a325c6203063590fa7da1ca8a4fbf872c2c594c7abdf2fd4d68d9068855", true),
            ("deformer_s", 184163829) => ("b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718", false),
            ("deformer_m", 609997256) => ("90bcc58bb99b35badee981a64f4ead06ebdcf261f164adbf1733e3557a777be3", true),
            ("deformer_m", 610106807) => ("71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae", false),
            ("deformer_s" or "deformer_m", _) => throw new InvalidDataException($"Unexpected {variant} checkpoint size."),
            _ => throw new ArgumentException("Choose deformer_s or deformer_m.", nameof(variant))
        };

    /// <summary>Keep the same open file across hash verification, cold admission and loading, even
    /// if another file replaces its directory entry. A warm runner needs no new digest.</summary>
    internal sealed class VerifiedCheckpoint : IDisposable
    {
        private FileStream? _file;
        internal bool Exported { get; }
        internal FileStream File => _file ?? throw new ObjectDisposedException(nameof(VerifiedCheckpoint));

        internal VerifiedCheckpoint(string path, string variant)
        {
            FileStream source = System.IO.File.OpenRead(path);
            try
            {
                (string sha, bool exported) = Release(variant, source.Length);
                if (!Convert.ToHexString(SHA256.HashData(source)).Equals(sha, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"Unexpected {variant} checkpoint SHA-256.");
                source.Position = 0;
                _file = source;
                Exported = exported;
            }
            catch
            {
                source.Dispose();
                throw;
            }
        }

        // The safetensors mapping needs the handle for its whole lifetime. The archive reader
        // instead finishes all copies before this checkpoint is disposed.
        internal FileStream TakeFile() => Interlocked.Exchange(ref _file, null)
            ?? throw new ObjectDisposedException(nameof(VerifiedCheckpoint));

        public void Dispose() => Interlocked.Exchange(ref _file, null)?.Dispose();
    }

    internal DeFormerPipeline(VerifiedCheckpoint checkpoint) => (_weights, _owner) = Load(checkpoint);

    private static (IReadOnlyDictionary<string, Tensor>, IDisposable) Load(VerifiedCheckpoint checkpoint)
    {
        if (!checkpoint.Exported)
            return PytorchEnvelopeReader.Read(checkpoint.File, "model", "", DType.F32);
        SafeTensorsLoader loader = new();
        try
        {
            loader.LoadOwned(checkpoint.TakeFile());
            return (loader.GetAllTensors(), loader);
        }
        catch
        {
            loader.Dispose();
            throw;
        }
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

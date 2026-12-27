using System.IO.Compression;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning;

namespace HartsyInference.Engine.Services;

/// <summary>One inspected local Loxi snapshot. Keep the read handles open until the clip finishes.</summary>
internal sealed class LoxiEditFiles : IDisposable
{
    private readonly Dictionary<string, FileStream> _streams = [];
    private readonly Dictionary<string, string> _paths;
    private readonly IReadOnlyDictionary<string, VideoArtifactFileStamp> _stamps;

    internal LoxiEditFiles(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        string root = Path.GetFullPath(directory);
        _paths = new Dictionary<string, string>
        {
            ["high"] = Path.Combine(root, "high_noise_model", "diffusion_pytorch_model.safetensors"),
            ["low"] = Path.Combine(root, "low_noise_model", "diffusion_pytorch_model.safetensors"),
            ["vae"] = Path.Combine(root, "Wan2.1_VAE.pth"),
            ["context"] = Path.Combine(root, "replace.npz"),
        };
        _stamps = VideoArtifactFileBinding.Capture(_paths);
        try
        {
            foreach ((string role, string path) in _paths)
            {
                _streams.Add(role, File.OpenRead(path));
            }
            RequireUnchanged();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    internal string High => _stamps["high"].CanonicalPath;
    internal string Low => _stamps["low"].CanonicalPath;
    internal string Vae => _stamps["vae"].CanonicalPath;

    internal async Task<LoxiEditHashes> InspectAsync(CancellationToken cancel)
    {
        string high = await VideoCheckpointHashCache.GetSha256Async(High, cancel).ConfigureAwait(false);
        string low = await VideoCheckpointHashCache.GetSha256Async(Low, cancel).ConfigureAwait(false);
        string vae = await VideoCheckpointHashCache.GetSha256Async(Vae, cancel).ConfigureAwait(false);
        FileStream context = _streams["context"];
        context.Position = 0;
        byte[] digest = await SHA256.HashDataAsync(context, cancel).ConfigureAwait(false);
        RequireUnchanged();
        return new LoxiEditHashes(high, low, vae, Convert.ToHexString(digest));
    }

    internal void RequireUnchanged()
    {
        IReadOnlyDictionary<string, VideoArtifactFileStamp> current = VideoArtifactFileBinding.Capture(_paths);
        foreach (string role in _paths.Keys)
        {
            if (!_stamps.TryGetValue(role, out VideoArtifactFileStamp stamp) ||
                !current.TryGetValue(role, out VideoArtifactFileStamp found) || found != stamp)
            {
                throw new InvalidOperationException($"Loxi {role} changed during inspection.");
            }
        }
    }

    /// <summary>Only called after the exact archive SHA-256 has passed LoxiEditPlan.Resolve.</summary>
    internal Tensor ReadContext()
    {
        using ZipArchive archive = new(_streams["context"], ZipArchiveMode.Read, leaveOpen: true);
        ZipArchiveEntry entry = archive.GetEntry("context.npy") ?? throw new InvalidDataException("No Loxi context.");
        // The pinned v1 NPY is little-endian, contiguous F32 with a 128-byte header.
        const int Header = 128;
        if (!BitConverter.IsLittleEndian || entry.Length != Header + 28 * 4096 * sizeof(float))
            throw new InvalidDataException("Expected a little-endian Loxi context of shape [1,28,4096].");
        using Stream data = entry.Open();
        Span<byte> header = stackalloc byte[Header];
        data.ReadExactly(header);
        Tensor result = new(new TensorShape(1, 28, 4096), DType.F32);
        try
        {
            data.ReadExactly(MemoryMarshal.AsBytes(result.AsSpan<float>()));
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        foreach (FileStream stream in _streams.Values)
        {
            stream.Dispose();
        }
    }
}

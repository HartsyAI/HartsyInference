using System.Security.Cryptography;
using System.Text;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Services;

/// <summary>Atomically saves the host tensors and next step of a deterministic sampling schedule.</summary>
internal sealed class SamplingCheckpoint : IDisposable
{
    private readonly FileStream _lease;
    private readonly string _path;
    private readonly string _identity;
    private readonly int _steps;
    private readonly Dictionary<string, Tensor> _state;

    internal SamplingCheckpoint(string directory, string identity, int steps, Dictionary<string, Tensor> state)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(steps);
        _path = Path.Combine(Directory.CreateDirectory(directory).FullName, "sampling.safetensors");
        _identity = identity;
        _steps = steps;
        _state = state;
        _lease = new FileStream(_path + ".lock", FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
    }

    /// <summary>Return zero for a new run. Reject an incompatible or damaged file before modifying any destination.</summary>
    internal int Restore()
    {
        if (!File.Exists(_path))
            return 0;
        using SafeTensorsLoader loader = new();
        loader.Load(_path);
        if (loader.Metadata is not { } metadata || metadata.GetValueOrDefault("identity") != _identity ||
            !int.TryParse(metadata.GetValueOrDefault("step"), out int step) || step < 1 || step > _steps ||
            loader.Descriptors.Count != _state.Count)
            throw new InvalidDataException("Sampling checkpoint does not match the request.");
        Dictionary<string, Tensor> saved = [];
        try
        {
            foreach ((string name, Tensor target) in _state)
            {
                if (!loader.Descriptors.TryGetValue(name, out SafeTensorDescriptor? source) ||
                    source.DType != target.DType || source.Shape != target.Shape ||
                    source.ByteLength != Tensor.ComputeByteSize(target.Shape, target.DType) || source.ByteLength > int.MaxValue)
                    throw new InvalidDataException($"Unexpected checkpoint tensor {name}.");
                saved.Add(name, loader.GetTensor(name));
            }
            if (metadata.GetValueOrDefault("digest") != Digest(step, saved))
                throw new InvalidDataException("Sampling checkpoint checksum failed.");
            foreach ((string name, Tensor tensor) in saved)
                tensor.AsReadOnlySpan<byte>().CopyTo(_state[name].AsSpan<byte>());
            return step;
        }
        finally
        {
            foreach (Tensor tensor in saved.Values)
                tensor.Dispose();
        }
    }

    /// <summary>Publish one complete step while retaining the previous one on write failure.</summary>
    internal void Save(int step)
    {
        if (step < 1 || step > _steps)
            throw new ArgumentOutOfRangeException(nameof(step));
        string temp = _path + "." + Guid.NewGuid().ToString("N");
        try
        {
            SafeTensorsWriter.Save(temp, _state, new Dictionary<string, string>
            {
                ["identity"] = _identity,
                ["step"] = step.ToString(System.Globalization.CultureInfo.InvariantCulture),
                ["digest"] = Digest(step, _state)
            });
            AtomicFileReplace.Move(temp, _path);
        }
        finally
        {
            File.Delete(temp);
        }
    }

    private string Digest(int step, Dictionary<string, Tensor> tensors)
    {
        string payload = SafeTensorsWriter.ComputeTensorDataSha256(tensors);
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(FormattableString.Invariant($"{_identity}:{step}:{payload}"))));
    }

    public void Dispose() => _lease.Dispose();
}

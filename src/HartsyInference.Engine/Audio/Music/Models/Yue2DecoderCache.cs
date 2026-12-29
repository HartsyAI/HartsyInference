using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Audio;

/// <summary>Holds the one alternate VAE decoder a YuE2 runner may have loaded: read from a local file the first time a request names it, kept while requests name the same file, and freed when another is named
/// or the runner goes. Only the decoder is swapped; the language model and the acoustic stack stay as they are.</summary>
internal sealed class Yue2DecoderCache(Yue2Pipeline pipeline, IReadOnlyDictionary<string, Tensor> standard) : IDisposable
{
    private readonly object _gate = new();
    private string? _path;
    private OobleckVae? _vae;
    private CheckpointSource? _source;

    /// <summary>The decoder for <paramref name="path"/>, loading it when it is not the one held.</summary>
    /// <exception cref="ArgumentException">The file's tensors are not the ones the checkpoint's own VAE has, by name and shape; the message names the file and the first differences.</exception>
    internal OobleckVae Get(IBackend backend, string path)
    {
        lock (_gate)
        {
            if (_vae is not null && string.Equals(_path, path, StringComparison.Ordinal))
            {
                return _vae;
            }
            Drop(backend);
            CheckpointSource source = CheckpointSource.Open(path);
            OobleckVae? vae = null;
            try
            {
                string? problem = Compare(path, standard, source.Weights);
                if (problem is not null)
                {
                    throw new ArgumentException(problem, "Decoder");
                }
                vae = new OobleckVae(OobleckConfig.Yue2);
                vae.LoadWeights(source.Weights);
            }
            catch
            {
                vae?.Dispose();
                source.Dispose();
                throw;
            }
            (_path, _vae, _source) = (path, vae, source);
            return vae;
        }
    }

    /// <summary>Names the differences between a decoder file and the standard decoder's tensors, or null when they have the same names and shapes.</summary>
    internal static string? Compare(string path, IReadOnlyDictionary<string, Tensor> expected, IReadOnlyDictionary<string, Tensor> actual)
    {
        List<string> problems = [];
        foreach ((string name, Tensor tensor) in expected)
        {
            if (!actual.TryGetValue(name, out Tensor? found))
            {
                problems.Add($"missing '{name}'");
            }
            else if (!found.Shape.Equals(tensor.Shape))
            {
                problems.Add($"'{name}' is {found.Shape}, not {tensor.Shape}");
            }
        }
        foreach (string name in actual.Keys)
        {
            if (!expected.ContainsKey(name))
            {
                problems.Add($"has an extra '{name}'");
            }
        }
        return problems.Count == 0 ? null
            : $"The decoder file '{MusicRequestFields.DecoderName(path)}' is not a YuE2 VAE: "
                + $"{problems.Count} difference(s), first: {string.Join("; ", problems.Take(3))}.";
    }

    private void Drop(IBackend backend)
    {
        if (_vae is null)
        {
            return;
        }
        pipeline.DropAlternate(backend, _vae);
        _vae.Dispose();
        _source?.Dispose();
        (_path, _vae, _source) = (null, null, null);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_gate)
        {
            _vae?.Dispose();
            _source?.Dispose();
            (_path, _vae, _source) = (null, null, null);
        }
    }
}

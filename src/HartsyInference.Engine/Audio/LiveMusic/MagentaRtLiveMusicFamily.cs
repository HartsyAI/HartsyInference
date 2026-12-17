using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;

namespace HartsyInference.Engine.Audio.LiveMusic;

/// <summary>Magenta RealTime 3 on <see cref="Services.LiveMusicService"/>: a folder in the layout of <c>google/magenta-realtime-3</c>, read
/// from <c>checkpoints/mrt3_base.safetensors</c>, <c>resources/spectrostream/decoder.safetensors</c> and, for text styles,
/// <c>resources/musiccoca</c>.</summary>
internal sealed class MagentaRtLiveMusicFamily : ILiveMusicModelFamily
{
    private const string Checkpoint = "checkpoints/mrt3_base.safetensors";
    private const string Decoder = "resources/spectrostream/decoder.safetensors";
    private const string MusicCoca = "resources/musiccoca";

    /// <inheritdoc/>
    public bool Handles(ModelSpec spec) =>
        spec.Catalog is null || string.Equals(spec.Catalog.Id, Registry.MagentaRtCatalog.Id, StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public string ResolveFolder(ModelSpec spec)
    {
        ArgumentNullException.ThrowIfNull(spec);
        string? path = spec.LocalPath;
        if (string.IsNullOrEmpty(path))
        {
            throw new HartsyInferenceException($"No files found for model '{spec.Requested}'. Pass the google/magenta-realtime-3 folder with "
                + "--model-path, or fetch it with 'hartsy pull magenta-rt3'.");
        }
        // The catalog resolves to the checkpoint file; the folder is two levels up.
        string folder = File.Exists(path) ? Path.GetDirectoryName(Path.GetDirectoryName(Path.GetFullPath(path)))! : Path.GetFullPath(path);
        foreach (string file in new[] { Checkpoint, Decoder })
        {
            string full = Path.Combine(folder, file);
            if (!File.Exists(full))
            {
                throw new HartsyInferenceException($"'{full}' does not exist. The model folder needs the layout of google/magenta-realtime-3.");
            }
        }
        return folder;
    }

    /// <inheritdoc/>
    public long EstimateWeightBytes(string folder) =>
        new FileInfo(Path.Combine(folder, Checkpoint)).Length + new FileInfo(Path.Combine(folder, Decoder)).Length;

    /// <inheritdoc/>
    public ILiveMusicRunner Load(string folder, IBackend backend)
    {
        ArgumentNullException.ThrowIfNull(backend);
        MagentaDepthformer model = MagentaDepthformer.Open(Path.Combine(folder, Checkpoint));
        SpectroStreamDecoder? decoder = null;
        try
        {
            decoder = SpectroStreamDecoder.Load(SpectroStreamConfig.MagentaRt3, Path.Combine(folder, Decoder));
            backend.PreloadWeights([.. model.EnumerateWeights(), .. decoder.EnumerateWeights()]);
            return new MagentaRtLiveMusicRunner(model, decoder, Path.Combine(folder, MusicCoca));
        }
        catch
        {
            decoder?.Dispose();
            model.Dispose();
            throw;
        }
    }
}

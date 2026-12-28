using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Audio.LiveMusic;

/// <summary>Magenta RealTime 3 on <see cref="Services.LiveMusicService"/>: a folder in the layout of <c>google/magenta-realtime-3</c>, read
/// from <c>checkpoints/mrt3_base.safetensors</c>, <c>resources/spectrostream/decoder.safetensors</c> and, for text styles,
/// <c>resources/musiccoca</c>.</summary>
internal sealed class MagentaRtLiveMusicFamily(MagentaDepthformerConfig trunkConfig, SpectroStreamConfig decoderConfig,
    MagentaRtSessionOptions? sessionDefaults = null) : ILiveMusicModelFamily
{
    public MagentaRtLiveMusicFamily() : this(MagentaDepthformerConfig.Base, SpectroStreamConfig.MagentaRt3) { }

    private const string Checkpoint = "checkpoints/mrt3_base.safetensors";
    private const string Decoder = "resources/spectrostream/decoder.safetensors";
    private const string MusicCoca = "resources/musiccoca";

    /// <inheritdoc/>
    public bool Handles(ModelSpec spec) =>
        spec.Catalog is null || string.Equals(spec.Catalog.Id, Registry.MagentaRtCatalog.Id, StringComparison.OrdinalIgnoreCase);

    /// <inheritdoc/>
    public void ValidateControls(LiveMusicRequest request)
    {
        MagentaRtSessionOptions options = MagentaRtLiveMusicRunner.Options(trunkConfig, sessionDefaults, request, request.StyleTokens);
        MagentaRtSession.ValidateControls(trunkConfig, options);
    }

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
        return Path.TrimEndingDirectorySeparator(folder);
    }

    /// <inheritdoc/>
    public long EstimateWeightBytes(string folder) =>
        new FileInfo(Path.Combine(folder, Checkpoint)).Length + new FileInfo(Path.Combine(folder, Decoder)).Length;

    /// <inheritdoc/>
    public AudioLoadProfile ReadProfile(string folder)
    {
        SafeTensorHeader trunk = SafeTensorHeaderReader.Read(Path.Combine(folder, Checkpoint));
        SafeTensorHeader codec = SafeTensorHeaderReader.Read(Path.Combine(folder, Decoder));
        (long owned, long preload) = MagentaDepthformerCheckpoint.WeightBytes(trunkConfig, trunk.Tensors);
        return Inventory(trunk.FileLength, owned, preload, codec.FileLength, codec.Tensors);
    }

    private AudioLoadProfile Inventory(long trunkLength, long owned, long preload,
        long codecLength, IReadOnlyDictionary<string, SafeTensorDescriptor> codec)
    {
        (long decoder, long uploads) = SpectroStreamDecoder.WeightBytes(decoderConfig, codec, out long peak);
        long history = SpectroStreamDecoder.HistoryBytes(decoderConfig);
        return new AudioLoadProfile(checked(trunkLength + codecLength), checked(owned + decoder), checked(preload + uploads), 0)
        {
            LoadScratchBytes = checked(peak - decoder),
            ForwardWorkspaceBytes = checked(MagentaDepthformerSession.GateBytes(trunkConfig) + history),
            DeviceHistoryReserveBytes = history,
            FirstFrameCacheBytes = MagentaDepthformerSession.WindowBytes(trunkConfig),
        };
    }

    /// <inheritdoc/>
    public ILiveMusicRunner Load(string folder, IBackend backend, AudioHostWindow window, LiveMusicDeviceWindow? device = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        MagentaDepthformer? model = null;
        SpectroStreamDecoder? decoder = null;
        MagentaRtLiveMusicRunner? runner = null;
        try
        {
            using (SafeTensorsLoader codec = new())
            {
                codec.Load(Path.Combine(folder, Decoder));
                model = MagentaDepthformer.Open(Path.Combine(folder, Checkpoint), trunkConfig,
                    (length, owned, preload) =>
                    {
                        AudioLoadProfile actual = Inventory(length, owned, preload, codec.MappedBytes, codec.Descriptors);
                        if (window.Weights is { } expected && actual != expected)
                            throw new InvalidDataException("The live music tensor inventory changed during admission. Retry with stable model files.");
                        window.BeforeLoad(actual);
                    });
                decoder = SpectroStreamDecoder.Load(decoderConfig, codec);
            }
            runner = new MagentaRtLiveMusicRunner(model, decoder, Path.Combine(folder, MusicCoca), sessionDefaults);
            runner.Preload(backend, device);
            return runner;
        }
        catch
        {
            if (runner is not null) runner.Dispose();
            else
            {
                decoder?.Dispose();
                model?.Dispose();
            }
            throw;
        }
    }
}

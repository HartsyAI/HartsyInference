using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

public sealed partial class FxService
{
    private static StemSeparatorInfo? DeFormerVariant(ModelSpec spec, AudioModelSelector selector, FxSeparateRequest request)
    {
        string model = string.IsNullOrWhiteSpace(request.Model)
            ? spec.Variant ?? ModelSelector.Parse(spec.Requested).Variant ?? selector.Variant
            : request.Model;
        bool family = selector.Id.Equals("deformer", StringComparison.OrdinalIgnoreCase);
        if (!family && !model.StartsWith("deformer", StringComparison.OrdinalIgnoreCase)) return null;
        if (model.Equals("deformer", StringComparison.OrdinalIgnoreCase))
        {
            model = Path.GetFileNameWithoutExtension(selector.LocalPath) ?? "";
        }
        return FxCatalog.StemSeparators.FirstOrDefault(item =>
            item.Family == "deformer" && item.Id.Equals(model, StringComparison.OrdinalIgnoreCase))
            ?? throw new ArgumentException("Select deformer_s or deformer_m and supply its local checkpoint.", nameof(request));
    }

    private async Task<StemsResult> SeparateDeFormerClipAsync(StemSeparatorInfo variant, string? path, FxSeparateRequest request,
        CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        RejectDemucsOnlyKnobs(request);
        if (request.LookaheadFrames is not null)
            throw new ArgumentException("LookaheadFrames applies to voice-isolator-realtime only.", nameof(request));
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            throw new FileNotFoundException("DeFormer requires a local .safetensors or .pt checkpoint (CC BY-NC 4.0).", path);
        }
        (float[] left, float[] right) = AudioClipCodec.DecodeStereo(request.Audio, variant.SampleRate);
        if (left.Length == 0) throw new ArgumentException("The audio to separate decoded to no samples.", nameof(request));
        (float[] Left, float[] Right)[] stems = await SeparateDeFormerAsync(variant, path, left, right, request.Overlap ?? 0.5, cancel)
            .ConfigureAwait(false);
        Dictionary<string, byte[]> encoded = new(StringComparer.Ordinal);
        for (int i = 0; i < stems.Length; i++)
        {
            cancel.ThrowIfCancellationRequested();
            encoded.Add(variant.Sources[i], AudioClipCodec.EncodeWav(stems[i].Left, stems[i].Right, variant.SampleRate));
        }
        return new StemsResult { Stems = encoded, Format = "wav", SampleRate = variant.SampleRate };
    }

    private Task<(float[] Left, float[] Right)[]> SeparateDeFormerAsync(StemSeparatorInfo variant, string checkpoint,
        float[] left, float[] right, double overlap, CancellationToken cancel)
    {
        string path = Path.GetFullPath(checkpoint);
        FileInfo file = new(path);
        if (!file.Exists) throw new FileNotFoundException("Missing local DeFormer checkpoint.", path);
        string key = $"{variant.Id}:{file.Length}:{file.LastWriteTimeUtc.Ticks}:{path}";
        AudioRunnerCache<DeFormerPipeline> cache = _engine.AudioRuntime.DeFormer;
        return WithCpuFallbackAsync(_engine.Backend, _cpuBackend.Value, Run, cancel, _engine.MemoryPolicy);

        Task<(float[] Left, float[] Right)[]> Run(IBackend backend) =>
            _engine.AudioRuntime.RunAsync(backend, new AudioJob(cache, key), async ct =>
            {
                ct.ThrowIfCancellationRequested();
                DeFormerPipeline runner = await cache.GetOrLoadAsync(key,
                    _ => Task.FromResult(new DeFormerPipeline(path, variant.Id)), ct).ConfigureAwait(false);
                return runner.Separate(backend, left, right, overlap, ct);
            }, cancel, callerFallsBackFromOutOfVram: HasCpuFallback(backend, _engine.MemoryPolicy));
    }
}

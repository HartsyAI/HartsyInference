using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Runtime;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

public sealed partial class FxService
{
    private static StemSeparatorInfo? DeFormerVariant(ModelSpec spec, AudioModelSelector selector, FxSeparateRequest? request)
    {
        string? requested = request?.Model;
        string model = string.IsNullOrWhiteSpace(requested)
            ? spec.Variant ?? ModelSelector.Parse(spec.Requested).Variant ?? selector.Variant
            : requested;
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
        (float[] Left, float[] Right)[] stems = await SeparateDeFormerAsync(variant, path, left, right, request.Overlap ?? 0.5, cancel, encode: true)
            .ConfigureAwait(false);
        // The outputs are now materialized. Only the encoded WAV files and encoder scratch remain.
        using MemoryReservation encoding = MemoryReservation.AcquireHost(_engine.HostMemoryProbe,
            DeFormerWeightInventory.EncodingBytes(left.Length), cancel);
        Dictionary<string, byte[]> encoded = new(StringComparer.Ordinal);
        for (int i = 0; i < stems.Length; i++)
        {
            cancel.ThrowIfCancellationRequested();
            encoding.RecheckHost(_engine.HostMemoryProbe, cancel);
            byte[] wav = AudioClipCodec.EncodeWav(stems[i].Left, stems[i].Right, variant.SampleRate);
            encoded.Add(variant.Sources[i], wav);
            encoding.Materialized("host", wav.LongLength);
            encoding.Materialized("commit", wav.LongLength);
        }
        return new StemsResult { Stems = encoded, Format = "wav", SampleRate = variant.SampleRate };
    }

    /// <summary>The same runner identity and projection for preview, both entry points and CPU fallback.
    /// Only execution verifies the release hash before inspecting a cold checkpoint.</summary>
    internal AudioJob DeFormerJob(StemSeparatorInfo variant, string checkpoint, MemoryPolicy? memory, bool cpu,
        int samples, Func<string, FileStream>? verify, bool encode = false)
    {
        string path = FileSystemPathIdentity.Canonicalize(checkpoint);
        FileInfo file = new(path);
        if (!file.Exists) throw new FileNotFoundException("Missing local DeFormer checkpoint.", path);
        string key = $"{variant.Id}:{file.Length}:{file.LastWriteTimeUtc.Ticks}:{path}";
        AudioLoadProfile Inspect(FileStream source)
        {
            if (source.Length != file.Length || File.GetLastWriteTimeUtc(source.SafeFileHandle) != file.LastWriteTimeUtc)
                throw new InvalidDataException("The DeFormer checkpoint changed before admission. Retry with a stable local file.");
            return DeFormerWeightInventory.Read(source, variant.Id);
        }

        return new AudioJob(_engine.AudioRuntime.DeFormer, key)
        {
            Memory = memory,
            ReadProfile = () =>
            {
                // Execution retains the verified handle for the loader. Preview owns a short-lived handle.
                if (verify is not null) return Inspect(verify(path));
                using FileStream preview = File.OpenRead(path);
                return Inspect(preview);
            },
            HostWindow = new AudioHostWindow(_engine.HostMemoryProbe, weights => weights with
            {
                ForwardWorkspaceBytes = DeFormerWeightInventory.WorkspaceBytes(variant.Id, samples, cpu, encode),
            }, supportsGpu: !cpu),
        };
    }

    private Task<(float[] Left, float[] Right)[]> SeparateDeFormerAsync(StemSeparatorInfo variant, string checkpoint,
        float[] left, float[] right, double overlap, CancellationToken cancel, bool encode = false)
    {
        MemoryPolicy memory = _engine.ResolvePrimaryMemory(null);
        AudioPlacement.Validate(_engine, memory, supportsLayerSharding: false);
        return WithCpuFallbackAsync(_engine.Backend, _cpuBackend.Value, Run, cancel, memory);

        async Task<(float[] Left, float[] Right)[]> Run(IBackend backend)
        {
            DeFormerPipeline.VerifiedCheckpoint? verified = null;
            try
            {
                AudioJob job = DeFormerJob(variant, checkpoint, null, backend.Device.IsCpu, left.Length,
                    path => (verified = new DeFormerPipeline.VerifiedCheckpoint(path, variant.Id)).File, encode);
                AudioRuntime runtime = _engine.AudioRuntime;
                return await runtime.RunWithLoadAsync(backend, job, async (ct, weightsLoaded) =>
                {
                    ct.ThrowIfCancellationRequested();
                    DeFormerPipeline runner = await runtime.DeFormer.GetOrLoadAsync(job.Key, _ =>
                    {
                        using DeFormerPipeline.VerifiedCheckpoint source = verified
                            ?? throw new InvalidOperationException("DeFormer was not verified.");
                        verified = null;
                        DeFormerPipeline loaded = new(source);
                        return Task.FromResult(job.HostWindow?.BeforePublish(loaded) ?? loaded);
                    }, ct).ConfigureAwait(false);
                    weightsLoaded();
                    return runner.Separate(backend, left, right, overlap, ct);
                }, cancel, callerFallsBackFromOutOfVram: HasCpuFallback(backend, memory)).ConfigureAwait(false);
            }
            finally
            {
                verified?.Dispose();
            }
        }
    }
}

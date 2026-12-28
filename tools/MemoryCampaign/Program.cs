using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using HartsyInference.Engine.Requests;
using System.Text.Json;
using System.Text.Json.Serialization;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Registry;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Onnx;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tflite;
using Microsoft.VisualBasic.FileIO;

namespace HartsyInference.MemoryCampaign;

/// <summary>Checks catalog resolution and the engine's actual header readers without downloading or loading weights.</summary>
internal static class Program
{
    private static async Task<int> Main(string[] args)
    {
        if (args is ["warm-music", string musicRoot])
            return await WarmMusicAsync(musicRoot);
        if (args is ["warm-asr", string selector, string audioRoot, string audio, string device])
            return await WarmTranscriptionAsync(selector, audioRoot, audio, device);
        if (args is ["switch-cpu", string first, string second])
            return await WarmAsync(first, "cpu", stream: true, replacement: second);
        if (args is ["warm" or "warm-stream", string checkpoint, string backend])
            return await WarmAsync(checkpoint, backend, args[0] == "warm-stream");
        if (args is ["warm" or "warm-stream", string cappedPath, string cappedBackend, "--ram-limit", string limit])
            return await WarmAsync(cappedPath, cappedBackend, args[0] == "warm-stream", ramLimit: limit);
        if (args is ["run", string executable, string manifest, string output])
        {
            using CancellationTokenSource interruption = new();
            Console.CancelKeyPress += (_, eventArgs) =>
            {
                eventArgs.Cancel = true;
                interruption.Cancel();
            };
            try
            {
                return await CaseRunner.RunAsync(executable, manifest, output, interruption.Token);
            }
            catch (OperationCanceledException) when (interruption.IsCancellationRequested)
            {
                Console.Error.WriteLine("Campaign interrupted. Resume with the same manifest and results directory.");
                return 130;
            }
            catch (Exception error) when (error is InvalidDataException or JsonException)
            {
                Console.Error.WriteLine($"Invalid campaign data. {error.Message}");
                return 2;
            }
        }
        if (args.Length < 3 || args[0] is "run" or "warm" or "warm-stream" or "warm-asr" or "warm-music" or "switch-cpu" ||
            (args[0] == "preview" && args.Length is not (4 or 5)))
        {
            Console.Error.WriteLine("usage: MemoryCampaign <inventory.csv> <results-dir> <model-root> [model-root ...]");
            Console.Error.WriteLine("       MemoryCampaign preview <paths.csv> <output.jsonl> <model-root> [backend]");
            Console.Error.WriteLine("       MemoryCampaign warm|warm-stream <local.gguf> <backend> [--ram-limit <size>]");
            Console.Error.WriteLine("       MemoryCampaign switch-cpu <first.gguf> <second.gguf>");
            Console.Error.WriteLine("       MemoryCampaign warm-music <model-root>");
            Console.Error.WriteLine("       MemoryCampaign warm-asr <selector> <model-root> <audio> <backend>");
            Console.Error.WriteLine("       MemoryCampaign run <cli> <cases.json> <results-dir>");
            return 2;
        }
        if (args is ["preview", string paths, string destination, string modelRoot, ..])
            return await PreviewAsync(paths, destination, modelRoot, args.Length == 5 ? args[4] : "cpu");

        Directory.CreateDirectory(args[1]);
        using IDisposable offline = KnobProfile.Create("offline").With(EngineKnobs.AllowDownloads, false).Push();
        using InferenceEngine engine = new("cpu");
        int catalogFailures = 0;
        using (StreamWriter catalog = new(Path.Combine(args[1], "catalog.jsonl")) { AutoFlush = true })
        {
            foreach (string root in args[2..])
            {
                if (!Directory.Exists(root)) throw new DirectoryNotFoundException(root);
                using IDisposable scope = KnobProfile.Create("root").With(EngineKnobs.ModelsRoot, Path.GetFullPath(root)).Push();
                foreach (CatalogEntry entry in ModelCatalog.All)
                {
                    if (!await CheckEntryAsync(engine, catalog, entry, null)) catalogFailures++;
                    foreach (CatalogVariant variant in entry.Variants)
                        if (!await CheckEntryAsync(engine, catalog, entry, variant)) catalogFailures++;
                }
            }
        }

        int headers = InspectFiles(args[0], Path.Combine(args[1], "headers.jsonl"));
        return headers == 0 && catalogFailures == 0 ? 0 : 1;
    }

    /// <summary>Check one local MusicGen checkpoint across an initial load, a warm call with unload
    /// and a cold reload. The fixture is a nonmusical click. No waveform is persisted.</summary>
    private static async Task<int> WarmMusicAsync(string root)
    {
        if (!Directory.Exists(root)) throw new DirectoryNotFoundException("An installed music model root is required.");
        using IDisposable offline = KnobProfile.Create("offline").With(EngineKnobs.AllowDownloads, false)
            .With(EngineKnobs.ModelsRoot, Path.GetFullPath(root)).Push();
        using InferenceEngine engine = new("cpu");
        ModelSpec spec = ModelResolver.Resolve("musicgen", null, Modality.Music);
        MusicRequest request = new() { Prompt = "A single wooden click in a quiet room", Duration = 1, Seed = 42 };
        MemoryEstimateRequest work = new(1, 1) { Duration = request.Duration, CfgScale = request.CfgScale };
        byte[]? reference = null;
        using Process process = Process.GetCurrentProcess();
        Console.WriteLine("Pass,Cached,Batch,Capacity,WorkspaceBytes,RequiredBytes,FreeRam,FreeCommit,ElapsedMs,WorkingSet,PrivateBytes,ProcessPeakWorkingSet,WaveBytes");
        for (int pass = 0; pass < 3; pass++)
        {
            MemoryPolicy policy = new() { Retention = pass == 0 ? "keep" : "unload", MultiGpu = "off" };
            MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, work with { Memory = policy });
            if (fit.Verdict == MemoryFitVerdict.Infeasible || fit.Host?.Music is not { } plan)
                throw new InvalidOperationException(fit.Reason);
            if (plan.Cached != (pass == 1)) throw new InvalidOperationException("Unexpected music runner reuse.");
            long? free = HostMemoryInfo.AvailableBytes(), commit = HostMemoryInfo.AvailableCommitBytes();
            Stopwatch watch = Stopwatch.StartNew();
            AudioResult result = await engine.Music.GenerateAsync(spec, request with { Memory = policy });
            watch.Stop();
            reference ??= result.Data;
            if (result.DurationSeconds <= 0 || result.Data.Length <= 44 || !reference.AsSpan().SequenceEqual(result.Data))
                throw new InvalidOperationException("Empty or changed waveform across runs.");
            process.Refresh();
            Console.WriteLine(FormattableString.Invariant($"{pass},{plan.Cached},{plan.Batch},{plan.Capacity},{plan.WorkspaceBytes},{plan.RequiredBytes},{free},{commit},{watch.ElapsedMilliseconds},{process.WorkingSet64},{process.PrivateMemorySize64},{process.PeakWorkingSet64},{result.Data.Length}"));
        }
        MemoryFit final = await engine.MemoryEstimation.AssessAsync(spec, work);
        if (final.Host?.Music?.Cached != false) throw new InvalidOperationException("The music runner did not unload.");
        return 0;
    }

    /// <summary>Force two cold loads and two cache hits. Record process readings and equality only.
    /// Neither transcript text nor a digest of private speech belongs in the report.</summary>
    private static async Task<int> WarmTranscriptionAsync(string selector, string root, string audio, string backend)
    {
        using IDisposable offline = KnobProfile.Create("offline").With(EngineKnobs.AllowDownloads, false)
            .With(EngineKnobs.ModelsRoot, Path.GetFullPath(root)).Push();
        using InferenceEngine engine = new(backend);
        ModelSpec spec = ModelResolver.Resolve(selector, null, Modality.Transcribe);
        AudioClip clip = new() { Data = await File.ReadAllBytesAsync(audio), Format = Path.GetExtension(audio).TrimStart('.') };
        string? reference = null;
        Console.WriteLine("Cycle,Pass,Device,Cached,HostNeed,DeviceNeed,HostFree,CommitFree,DeviceFree,ElapsedMs,WorkingSet,PrivateBytes,ProcessPeakWorkingSet");
        for (int cycle = 0; cycle < 2; cycle++)
        {
            for (int pass = 0; pass < 2; pass++)
            {
                MemoryPolicy policy = new() { Retention = pass == 0 ? "keep" : "unload" };
                MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(1, 1) { Memory = policy });
                if (fit.Verdict == MemoryFitVerdict.Infeasible || fit.Audio is not { } plan)
                    throw new InvalidOperationException(fit.Reason);
                if (plan.Cached != (pass == 1)) throw new InvalidOperationException("Unexpected audio runner reuse.");
                Stopwatch watch = Stopwatch.StartNew();
                TranscriptResult result = await engine.Transcribe.RunAsync(spec, new AudioRequest { Audio = clip, Language = "en", Memory = policy });
                watch.Stop();
                reference ??= result.Text;
                if (string.IsNullOrWhiteSpace(reference) || reference != result.Text)
                    throw new InvalidOperationException("Empty or changed transcription across runs.");
                using Process process = Process.GetCurrentProcess();
                Console.WriteLine(FormattableString.Invariant($"{cycle},{pass},{plan.Device},{plan.Cached},{plan.RequiredHostBytes},{plan.RequiredDeviceBytes},{plan.AvailableHostBytes},{plan.AvailableCommitBytes},{plan.AvailableDeviceBytes},{watch.ElapsedMilliseconds},{process.WorkingSet64},{process.PrivateMemorySize64},{process.PeakWorkingSet64}"));
            }
            MemoryFit closed = await engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(1, 1));
            if (closed.Audio?.Cached != false) throw new InvalidOperationException("The audio runner did not unload.");
        }
        return 0;
    }

    private static async Task<int> WarmAsync(string checkpoint, string backend, bool stream, string? replacement = null, string? ramLimit = null)
    {
        if (!File.Exists(checkpoint)) throw new FileNotFoundException("Local GGUF required.", checkpoint);
        using IDisposable offline = KnobProfile.Create("offline").With(EngineKnobs.AllowDownloads, false).Push();
        using InferenceEngine engine = new(backend);
        ModelSpec Resolve(string path) => ModelResolver.Resolve(Path.GetFileName(path), Path.GetFullPath(path), Modality.Text);
        ModelSpec initial = Resolve(checkpoint);
        if (replacement is not null && !File.Exists(replacement)) throw new FileNotFoundException("Local GGUF required.", replacement);
        ModelSpec alternate = replacement is null ? initial : Resolve(replacement);
        if (replacement is not null && initial.LocalPath == alternate.LocalPath)
            throw new ArgumentException("Select two distinct local models for replacement.");
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "The capital of France is" }],
            MaxTokens = 12, Temperature = 0, Seed = 42, EnableThinking = false,
            Memory = new MemoryPolicy { Retention = "keep", RamLimit = ramLimit },
        };
        string?[] digests = new string?[2];
        Console.WriteLine("Cycle,Pass,Mode,Device,ForecastHost,ForecastDevice,ForecastCommit,ElapsedMs,PrefillMs,DecodeMs,Tokens,Cached,WorkingSet,PrivateBytes,Digest,FirstChunkMs,DecodeTokensPerSecond,ReplaceableHostBytes,ProjectionCopyBytesAvoided");
        for (int cycle = 0; cycle < 2; cycle++)
        {
            for (int pass = 0; pass < 2; pass++)
            {
                ModelSpec spec = pass == 0 ? initial : alternate;
                MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(1, 1) { Text = request });
                if (fit.Placement is not { Feasible: true } plan)
                    throw new InvalidOperationException(fit.Reason);
                Stopwatch watch = Stopwatch.StartNew();
                long? firstChunk = null;
                string raw;
                TextUsage usage;
                if (stream)
                {
                    string? completion = null;
                    TextUsage? accounting = null;
                    await foreach (TextChunk item in engine.Text.StreamAsync(spec, request))
                    {
                        if (item.Fault is Exception failure)
                            throw new InvalidOperationException("The text stream failed.", failure);
                        if (item.Stop is StopReason.Cancelled or StopReason.Error)
                            throw new InvalidOperationException($"The text stream stopped with {item.Stop}.");
                        if (item.Kind == TextChunkKind.Chunk && !string.IsNullOrEmpty(item.Text))
                            firstChunk ??= watch.ElapsedMilliseconds;
                        if (item.Kind == TextChunkKind.Result) completion = item.RawText ?? item.Text;
                        if (item.Usage is { } stats) accounting = stats;
                    }
                    raw = completion ?? throw new InvalidOperationException("No final reply in the stream.");
                    usage = accounting ?? throw new InvalidOperationException("No token usage in the stream.");
                }
                else
                {
                    TextResult result = await engine.Text.GenerateAsync(spec, request);
                    usage = result.Usage;
                    raw = result.RawText ?? result.Text;
                }
                watch.Stop();
                LoadedModelPlacement loaded = engine.Text.LoadedPlacements.Single();
                if (plan.Mode != loaded.Placement.Mode || plan.DeviceKey != loaded.Placement.DeviceKey
                    || plan.ProjectionCopyBytesAvoided != loaded.Placement.ProjectionCopyBytesAvoided)
                    throw new InvalidOperationException("Placement disagrees with the preview.");
                string digest = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(raw)));
                if (replacement is not null && (loaded.ModelPath != spec.LocalPath || loaded.Placement.ReplaceableHostBytes != 0))
                    throw new InvalidOperationException("The replacement did not finish on a fresh admission.");
                int index = replacement is null ? 0 : pass;
                digests[index] ??= digest;
                using Process process = Process.GetCurrentProcess();
                Console.WriteLine(FormattableString.Invariant($"{cycle},{pass},{plan.Mode},{plan.DeviceKey},{plan.HostRequiredBytes},{plan.RequiredBytes},{plan.CommitBytes},{watch.ElapsedMilliseconds},{usage.PrefillMilliseconds:F2},{usage.DecodeMilliseconds:F2},{usage.CompletionTokens},{usage.CachedPromptTokens},{process.WorkingSet64},{process.PrivateMemorySize64},{digest},{firstChunk},{usage.DecodeTokensPerSecond:F2},{plan.ReplaceableHostBytes},{loaded.Placement.ProjectionCopyBytesAvoided}"));
                if (digest != digests[index]) throw new InvalidOperationException("Repeated greedy output changed.");
            }
            if (replacement is not null && cycle == 0) continue;
            if (!engine.Text.Unload() || engine.Text.LoadedPlacements.Count != 0)
                throw new InvalidOperationException("The model is still listed after unload.");
        }
        return 0;
    }

    private static async Task<int> PreviewAsync(string paths, string destination, string modelRoot, string backend)
    {
        using IDisposable scope = KnobProfile.Create("offline")
            .With(EngineKnobs.AllowDownloads, false).With(EngineKnobs.ModelsRoot, Path.GetFullPath(modelRoot)).Push();
        using InferenceEngine engine = new(backend);
        using TextFieldParser reader = new(paths);
        reader.SetDelimiters(",");
        if (reader.ReadFields() is not ["Modality", "Model", "Variant", "Path"])
            throw new InvalidDataException("Expected Modality,Model,Variant,Path for explicit previews.");
        using StreamWriter writer = new(destination) { AutoFlush = true };
        int errors = 0;
        while (!reader.EndOfData)
        {
            if (reader.ReadFields() is not [string kind, string model, string variant, string path] ||
                !Enum.TryParse(kind, out Modality modality) || !Enum.IsDefined(modality) || string.IsNullOrWhiteSpace(path))
                throw new InvalidDataException("Expected a known modality and explicit model path.");
            CatalogObservation row = new(RepoPaths.ModelsRoot(), kind, model, variant.Length == 0 ? null : variant) { Path = path, Backend = backend };
            try
            {
                ModelSpec spec = ModelResolver.Resolve(model, Path.GetFullPath(path), modality);
                if (row.Variant is not null) spec = spec with { Variant = row.Variant };
                row = row with { Status = "resolved", Path = spec.LocalPath };
                if (modality is Modality.Image or Modality.Video or Modality.Mesh or Modality.Text or Modality.Vision or Modality.Embedding)
                {
                    MemoryFit fit = await engine.MemoryEstimation.AssessAsync(spec, new MemoryEstimateRequest(512, 512));
                    row = row with
                    {
                        Status = "preview", Verdict = fit.Verdict.ToString(), Reason = fit.Reason,
                        PeakBytes = fit.Placement?.RequiredBytes ?? fit.Estimate?.PeakResidentBytes, Accuracy = fit.Estimate?.Accuracy.ToString(),
                        HostBytes = fit.Placement?.HostRequiredBytes ?? fit.Host?.Estimate.OwnedBytes,
                        Device = fit.Placement?.DeviceKey ?? backend, Mode = fit.Placement?.Mode.ToString(),
                    };
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException and not OperationCanceledException)
            {
                string status = error is NotSupportedException or UnsupportedModelException ? "unsupported" : "error";
                row = row with { Status = status, Error = $"{error.GetType().Name}: {error.Message}" };
                errors++;
            }
            writer.WriteLine(JsonSerializer.Serialize(row, CampaignJson.Default.CatalogObservation));
        }
        return errors == 0 ? 0 : 1;
    }

    private static async Task<bool> CheckEntryAsync(InferenceEngine engine, StreamWriter writer, CatalogEntry entry,
        CatalogVariant? variant)
    {
        CatalogObservation row = new(RepoPaths.ModelsRoot(), entry.Modality.ToString(), entry.Id, variant?.Id);
        try
        {
            IReadOnlyList<ModelAsset> assets = variant is null ? entry.Assets : ModelDownloader.VariantAssets(entry, variant.Id);
            string[] files = [.. assets.Select(ModelDownloader.TargetPath)];
            string[] missing = [.. files.Where(path => !File.Exists(path))];
            string? path = variant is null ? ModelResolver.Resolve(entry.Id, null, entry.Modality).LocalPath
                : ModelDownloader.VariantFolder(entry, variant.Id) ?? files.FirstOrDefault(File.Exists);
            row = row with { Path = path, Assets = files, Missing = missing };
            if (path is null)
                row = row with { Status = "unresolved" };
            else if (missing.Length != 0)
                row = row with { Status = "incomplete-assets" };
            else if (entry.Modality is Modality.Image or Modality.Video or Modality.Mesh)
            {
                ModelSpec spec = ModelResolver.Resolve(entry.Id, path, entry.Modality) with { Variant = variant?.Id };
                MemoryEstimate estimate = await engine.MemoryEstimation.EstimateAsync(spec, new MemoryEstimateRequest(512, 512));
                long peak = estimate.PeakResidentBytes;
                long floor = estimate.FloorBytes(true, static _ => true);
                if (peak <= 0 || floor < 0 || floor > peak) throw new InvalidDataException("Invalid phase peak or streaming floor.");
                row = row with { Status = "estimate", PeakBytes = peak, FloorBytes = floor, Accuracy = estimate.Accuracy.ToString() };
            }
            else
                row = row with { Status = "resolved" };
        }
        catch (Exception error) when (error is not OutOfMemoryException and not OperationCanceledException)
        {
            string status = error is NotSupportedException or UnsupportedModelException ? "unsupported" : "error";
            row = row with { Status = status, Error = $"{error.GetType().Name}: {error.Message}" };
        }
        writer.WriteLine(JsonSerializer.Serialize(row, CampaignJson.Default.CatalogObservation));
        return row.Status != "error";
    }

    private static int InspectFiles(string inventory, string report)
    {
        Dictionary<string, HeaderObservation> previous = new(StringComparer.Ordinal);
        if (File.Exists(report))
        {
            foreach (string line in File.ReadLines(report))
            {
                if (string.IsNullOrWhiteSpace(line)) continue;
                HeaderObservation row = JsonSerializer.Deserialize(line, CampaignJson.Default.HeaderObservation)!;
                previous[row.Identity] = row;
            }
        }
        using TextFieldParser reader = new(inventory);
        reader.SetDelimiters(",");
        if (reader.ReadFields() is not ["Path", "Bytes", "PhysicalId"])
            throw new InvalidDataException("Expected Path,Bytes,PhysicalId inventory columns.");
        using StreamWriter writer = new(report, append: true) { AutoFlush = true };
        HashSet<string> seen = new(StringComparer.Ordinal);
        int failed = 0;
        while (!reader.EndOfData)
        {
            if (reader.ReadFields() is not [string path, string size, string id] || string.IsNullOrWhiteSpace(id))
                throw new InvalidDataException("Incomplete inventory row.");
            if (!seen.Add(id)) continue;
            HeaderObservation row = new(id, path, long.Parse(size, CultureInfo.InvariantCulture));
            try
            {
                FileInfo info = new(path);
                if (info.Length != row.Bytes) throw new InvalidDataException("Length changed since inventory.");
                row = row with
                {
                    ModifiedTicks = info.LastWriteTimeUtc.Ticks,
                    SparseFile = OperatingSystem.IsWindows() ? info.Attributes.HasFlag(FileAttributes.SparseFile) : null,
                };
                if (previous.TryGetValue(id, out HeaderObservation? cached) && cached.Path == path &&
                    cached.ModifiedTicks == row.ModifiedTicks && cached.Bytes == row.Bytes && cached.Status == "header" &&
                    cached.SparseFile == row.SparseFile &&
                    !path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)) continue;
                row = Inspect(row);
            }
            catch (Exception error) when (error is not OutOfMemoryException and not OperationCanceledException)
            {
                string status = error is NotSupportedException or UnsupportedModelException ? "unsupported" : "error";
                row = row with { Status = status, Error = $"{error.GetType().Name}: {error.Message}" };
                failed++;
            }
            writer.WriteLine(JsonSerializer.Serialize(row, CampaignJson.Default.HeaderObservation));
        }
        Console.WriteLine($"{seen.Count} distinct files, {failed} inspection errors.");
        return failed == 0 ? 0 : 1;
    }

    private static unsafe HeaderObservation Inspect(HeaderObservation row)
    {
        if (row.Path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || AnyFormatCheckpointLoader.IsSafeTensors(row.Path))
        {
            SafeTensorHeader header = SafeTensorHeaderReader.Read(row.Path);
            return row with { Status = "header", Tensors = header.Tensors.Count, TensorBytes = header.Tensors.Values.Sum(t => t.ByteLength) };
        }
        if (row.Path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
        {
            using GgufLoader model = new();
            model.Load(row.Path);
            long bytes = model.Descriptors.Values.Sum(t => Tensor.ComputeByteSize(t.Shape, t.DType));
            return row with
            {
                Status = "header", Tensors = model.Descriptors.Count, TensorBytes = bytes,
                Architecture = model.Metadata.GetString("general.architecture"),
                DeclaresCacheSource = model.Metadata.ContainsKey("hartsy.cache.source"),
                HasTokenTable = model.Metadata.ContainsKey("tokenizer.ggml.tokens"),
            };
        }
        if (row.Path.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase))
        {
            using MmapHandle mapping = MmapHandle.OpenRead(row.Path);
            if (mapping.ByteLength > int.MaxValue) throw new NotSupportedException("ONNX file exceeds the reader's span limit.");
            OnnxModel graph = OnnxModel.Parse(new ReadOnlySpan<byte>(mapping.PointerAt(0), (int)mapping.ByteLength));
            if (graph.Nodes.Count == 0 && graph.Initializers.Count == 0) throw new InvalidDataException("Empty or unrecognized ONNX graph.");
            return row with { Status = "header", Tensors = graph.Initializers.Count };
        }
        if (row.Path.EndsWith(".tflite", StringComparison.OrdinalIgnoreCase))
        {
            using TfliteModel model = TfliteModel.Open(row.Path);
            return row with { Status = "header", Tensors = model.Subgraphs.Sum(graph => graph.Tensors.Count) };
        }
        if (PytorchPickleLoader.IsZipCheckpoint(row.Path))
        {
            using PytorchPickleLoader model = new();
            model.OpenLazy(row.Path, recursiveFlatten: true);
            if (model.Descriptors.Count == 0) throw new NotSupportedException("No recognized state dictionary in ZIP.");
            return row with { Status = "header", Tensors = model.Descriptors.Count };
        }
        return row with { Status = "uninspected-format" };
    }
}

/// <summary>Per-root catalog outcome. A resolved path alone is not inference evidence.</summary>
internal sealed record CatalogObservation(string Root, string Modality, string Model, string? Variant)
{
    public string? Status { get; init; }
    public string? Path { get; init; }
    public string[] Assets { get; init; } = [];
    public string[] Missing { get; init; } = [];
    public string? Backend { get; init; }
    public string? Device { get; init; }
    public string? Mode { get; init; }
    public long? HostBytes { get; init; }
    public long? PeakBytes { get; init; }
    public long? FloorBytes { get; init; }
    public string? Accuracy { get; init; }
    public string? Verdict { get; init; }
    public string? Reason { get; init; }
    public string? Error { get; init; }
}

/// <summary>One physical checkpoint file. A GGUF row includes all shards in its logical checkpoint.</summary>
internal sealed record HeaderObservation(string Identity, string Path, long Bytes)
{
    public long ModifiedTicks { get; init; }
    public string? Status { get; init; }
    public string? Architecture { get; init; }
    public bool? DeclaresCacheSource { get; init; }
    public bool? HasTokenTable { get; init; }
    public bool? SparseFile { get; init; }
    public int? Tensors { get; init; }
    public long? TensorBytes { get; init; }
    public string? Error { get; init; }
}

[JsonSerializable(typeof(CatalogObservation))]
[JsonSerializable(typeof(HeaderObservation))]
internal sealed partial class CampaignJson : JsonSerializerContext;

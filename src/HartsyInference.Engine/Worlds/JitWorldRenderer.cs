using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Utilities;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
using HartsyInference.World.Memory;

namespace HartsyInference.Engine.Worlds;

/// <summary>Recorded JiT-World renderer. Annotation and camera planning are independent of the
/// checkpoint. Only the generated patch rows, never a decoded and re-encoded image, enter history.</summary>
internal static class JitWorldRenderer
{
    private const int Frames = JitWorldHistorySelector.FramesPerBlock;
    private const int Width = JitWorldGrounding.Width;
    private const int Height = JitWorldGrounding.Height;
    private const int FrameBytes = Width * Height * 3;
    private const int AudioSteps = 207;

    internal static void Validate(JitWorldRequest request, CancellationToken cancel)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(request.Ref2VaDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.MergedDirectory);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.Prompt);
        if (request.ReferenceRgb is not { Length: FrameBytes })
            throw new ArgumentException("Expected a single 832 by 480 RGB24 reference.");
        if (request.Tracks is null || request.Tracks.Count is < 1 or > 512)
            throw new ArgumentException("Expected 1 to 512 tracks.");
        HashSet<string> ids = new(StringComparer.Ordinal);
        foreach (JitWorldTrack track in request.Tracks)
        {
            if (track is null || string.IsNullOrWhiteSpace(track.Id) || string.IsNullOrWhiteSpace(track.Description)
                || !ids.Add(track.Id))
                throw new ArgumentException("Every track needs a distinct ID and a description.");
        }
        if (request.Blocks is null || request.Blocks.Count == 0
            || request.Blocks.Any(b => b?.Frames?.Count != Frames))
            throw new ArgumentException("Expected one or more complete blocks of 17 frames.");
        if (request.CameraToWorld is null || request.CameraToWorld.Length != (long)request.Blocks.Count * Frames * 16)
            throw new ArgumentException("Supply one camera pose per frame.");
        JitWorldHistorySelector.Select(request.CameraToWorld, request.Blocks.Count - 1, cancellationToken: cancel);
    }

    internal static void Render(IBackend backend, JitWorldRequest request, Action<JitWorldOutput> publish,
        WorldPhaseLedger ledger, CancellationToken cancel)
    {
        // The streamed H3 weights must leave space for attention and the video decoder on every pass.
        using IDisposable streaming = (KnobProfileScope.Current ?? KnobProfile.Create("jit-world"))
            .With(EngineKnobs.NoAutopromote, true).Push();
        GpuLaunchLimits limits = backend.LaunchLimits
            ?? throw new NotSupportedException("Recorded JiT-World requires CUDA noise geometry.");
        string root = request.Ref2VaDirectory;
        IReadOnlyList<string> backbone = HfCheckpointDirectory.WeightFiles(request.MergedDirectory);
        IReadOnlyList<string> text = HfCheckpointDirectory.WeightFiles(Path.Combine(root, "text_encoder"));
        string video = Path.Combine(root, "video_vae", "source", "model.safetensors");
        string audio = Path.Combine(root, "audio_vae", "model.safetensors");
        if (!File.Exists(video) || !File.Exists(audio))
            throw new FileNotFoundException("The Ref2VA video and audio codecs are required.");
        if (Path.GetFullPath(Path.Combine(root, "transformer")).Equals(
            Path.TrimEndingDirectorySeparator(Path.GetFullPath(request.MergedDirectory)), StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Supply the merged JiT-World transformer, not the original H3 base.");

        using WorldPhase run = new WorldPhase("JiT-World recording", ledger);
        Qwen2Tokenizer tokenizer = MiniMaxH3Components.LoadTokenizer(Path.Combine(root, "tokenizer"));
        using CheckpointSource source = CheckpointSource.OpenShards(backbone);
        using MiniMaxH3Transformer model = MiniMaxH3Components.BuildTransformer(source, DType.F32,
            out MiniMaxH3Config config, out Dictionary<string, Tensor> weights);
        if (!config.HasAudio || config.UseAdalnCurves || config.VideoPatchDim != 96 || config.NumLayers != 50)
            throw new InvalidDataException("Expected the full JiT-World H3 Ref2VA transformer.");
        model.LoadWeights(weights);
        backend.TrimMemoryPool();
        using Tensor silence = Silence(backend, audio, config);
        using WorldPhase codecs = new WorldPhase("JiT-World video", ledger);
        List<IDisposable> loaders = [];
        codecs.OwnRelease("video mappings", () => loaders.ForEach(item => item.Dispose()));
        (MiniMaxH3VideoVaeDecoder decoder, MiniMaxH3VideoVaeEncoder? encoder) =
            MiniMaxH3Recipe.LoadVideoVae(video, loaders, Path.Combine(root, "video_vae"));
        codecs.Own(decoder);
        if (encoder is null) throw new InvalidDataException("Missing the video encoder.");
        using WorldPhase encoding = new WorldPhase("JiT-World controls", ledger);
        encoding.Own(encoder);
        codecs.OwnRelease("decoder weights", () => backend.FreeWeights(decoder.EnumerateWeights()));
        encoding.OwnRelease("encoder weights", () => backend.FreeWeights(encoder.EnumerateWeights()));
        using Tensor first = JitWorldGrounding.EncodeReferenceRows(backend, encoder, request.ReferenceRgb, cancel);
        string[] tracks = request.Tracks.Select(t => t.Id).ToArray();
        List<Tensor> boxes = [];
        List<bool[]> masks = [];
        List<(byte[] First, byte[] Second)> pairs = [];
        IReadOnlyList<int> sample = MiniMaxH3Geometry.RefVideoSampleIndices(Frames);
        foreach (JitWorldControl block in request.Blocks)
        {
            JitWorldGrounding control = JitWorldGrounding.Encode(tracks, block.Frames, cancel);
            masks.Add(control.Regions);
            boxes.Add(run.Own(control.EncodeBoxRows(backend, encoder, cancel)));
            byte[] Frame(int index) => control.Rgb.AsSpan(index * FrameBytes, FrameBytes).ToArray();
            pairs.Add((Frame(sample[0]), Frame(sample[1])));
        }
        encoding.Release();
        List<Condition> conditions = EncodePrompts(backend, request, text, tokenizer, masks, pairs, run, cancel);
        pairs.Clear();
        backend.TrimMemoryPool();
        TorchCudaNoise.Stream rng = new TorchCudaNoise.Stream(request.Seed,
            new TorchCudaNoise.Geometry(limits.MultiprocessorCount, limits.MaxThreadsPerMultiprocessor));
        List<Tensor> archive = [];
        List<int[]> selections = [];
        try
        {
            using MiniMaxH3Transformer.JitSession session = new(model, backend);
            for (int i = 0; i < conditions.Count; i++)
            {
                cancel.ThrowIfCancellationRequested();
                int[] selected = JitWorldHistorySelector.Select(request.CameraToWorld, i, cancellationToken: cancel);
                selections.Add(selected);
                Tensor generated = run.Own(Sample(backend, model, config, rng, conditions, boxes, silence, first,
                    archive, selected, session, cancel));
                foreach (float value in generated.AsReadOnlySpan<float>())
                    if (!float.IsFinite(value)) throw new InvalidDataException($"Nonfinite JiT-World sample at block {i}.");
                archive.Add(generated);
            }
        }
        finally
        {
            backend.FreeWeights(model.EnumerateWeights());
        }

        backend.TrimMemoryPool();
        using DuoVideoStreamDecoder stream = new DuoVideoStreamDecoder(backend,
            window => decoder.Decode(backend, window, cancel: cancel));
        foreach (Tensor rows in archive)
        {
            cancel.ThrowIfCancellationRequested();
            using Tensor latent = MiniMaxH3Latents.UnpackVideo(rows, 5, 30, 52, config);
            Publish(stream.OnChunk(latent));
        }
        Publish(stream.End());

        void Publish(IReadOnlyList<DuoDecodedBlock> blocks)
        {
            foreach (DuoDecodedBlock block in blocks)
            {
                cancel.ThrowIfCancellationRequested();
                publish(new JitWorldOutput(block.Block, block.Rgb, selections[block.Block]));
            }
        }
    }

    private static Tensor Silence(IBackend backend, string file, MiniMaxH3Config config)
    {
        using CheckpointSource source = CheckpointSource.Open(file);
        using MiniMaxH3AudioVaeEncoder encoder = new MiniMaxH3AudioVaeEncoder();
        encoder.LoadWeights(source.Weights);
        try
        {
            using Tensor wave = new Tensor(new TensorShape(1, 2, 800 * AudioSteps), DType.F32);
            wave.AsSpan<float>().Clear();
            using Tensor latent = encoder.Encode(backend, wave);
            return MiniMaxH3Latents.PackAudio(latent, config);
        }
        finally
        {
            backend.FreeWeights(encoder.EnumerateWeights());
        }
    }

    private sealed record Condition(JitWorldBlock Layout, Tensor Text);

    private static List<Condition> EncodePrompts(IBackend backend, JitWorldRequest request,
        IReadOnlyList<string> files, Qwen2Tokenizer tokenizer, List<bool[]> masks,
        List<(byte[] First, byte[] Second)> pairs, WorldPhase run, CancellationToken cancel)
    {
        using CheckpointSource source = CheckpointSource.OpenShards(files);
        using MiniMaxH3TextEncoder encoder = new MiniMaxH3TextEncoder();
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        foreach ((string key, Tensor value) in source.Weights)
        {
            if (key.StartsWith("model.visual.", StringComparison.Ordinal)) weights.Add(key[6..], value);
            if (key.StartsWith("model.language_model.", StringComparison.Ordinal))
                weights.Add("model." + key["model.language_model.".Length..], value);
        }
        encoder.LoadWeights(weights);
        try
        {
            int tokens = encoder.VisionTokenCount(Height, Width);
            IReadOnlyList<int> sample = MiniMaxH3Geometry.RefVideoSampleIndices(Frames);
            MiniMaxH3TextEncoding.Encoded scene = MiniMaxH3TextEncoding.Build(tokenizer, request.Prompt,
                [MiniMaxH3TextEncoding.Video(sample.Count, tokens)], false);
            MiniMaxH3TextEncoding.Encoded[] labels = request.Tracks.Select(track =>
                MiniMaxH3TextEncoding.Build(tokenizer, track.Description, null, false)).ToArray();
            int[] lengths = [scene.Length, .. labels.Select(label => label.Length)];
            int[] tags = [.. scene.ModalityTags, .. labels.SelectMany(label => label.ModalityTags)];
            using WorldPhase batches = new WorldPhase("JiT-World labels");
            List<Tensor> parts = [];
            foreach (MiniMaxH3TextEncoding.Encoded[] batch in labels.Chunk(16))
                parts.Add(batches.Own(encoder.EncodeLabels(backend, batch.Select(label => label.TokenIds).ToArray(), cancel)));

            List<Condition> result = [];
            for (int i = 0; i < masks.Count; i++)
            {
                cancel.ThrowIfCancellationRequested();
                using Tensor pair = MiniMaxH3RecipePipeline.RgbPairToTensor(
                    pairs[i].First, pairs[i].Second, Width, Height);
                using Tensor prompt = encoder.Encode(backend, scene, [pair], cancel).HiddenStates;
                Tensor text = run.Own(Concat(backend, [prompt, .. parts]));
                result.Add(new Condition(new JitWorldBlock(lengths, tags, masks[i], AudioSteps, true), text));
            }
            return result;
        }
        finally
        {
            backend.FreeWeights(encoder.EnumerateWeights());
        }
    }

    private static Tensor Sample(IBackend backend, MiniMaxH3Transformer model, MiniMaxH3Config config,
        TorchCudaNoise.Stream rng, List<Condition> conditions, List<Tensor> boxes, Tensor silence,
        Tensor first, List<Tensor> archive, int[] selected, MiniMaxH3Transformer.JitSession session, CancellationToken cancel)
    {
        int i = archive.Count;
        Condition current = conditions[i];
        Condition? previous = i == 0 ? null : conditions[i - 1];
        JitWorldBlock window = previous is null ? current.Layout
            : new JitWorldBlock(previous.Layout, current.Layout, selected.Length);
        using Tensor? text = previous is null ? null : Concat(backend, [previous.Text, current.Text]);
        using Tensor? audio = previous is null ? null : Concat(backend, [silence, silence]);
        using WorldPhase draws = new WorldPhase("JiT-World noise");
        Tensor[] noise = new Tensor[4];
        for (int step = 0; step < noise.Length; step++)
        {
            using Tensor latent = rng.Randn(new TensorShape([1, 24, 5, 30, 52]));
            noise[step] = draws.Own(MiniMaxH3Latents.PackVideo(latent, config));
        }
        return JitWorldSampler.Sample(backend, model, window, text ?? current.Text, boxes[i], audio ?? silence,
            first, noise, cancel, i == 0 ? null : boxes[i - 1], i == 0 ? null : archive[^1],
            selected.Select(index => archive[index]).ToArray(), session);
    }

    private static Tensor Concat(IBackend backend, Tensor[] parts)
    {
        Tensor result = new Tensor(new TensorShape(parts.Sum(t => t.Shape[0]), parts[0].Shape[1]), DType.F32);
        try
        {
            backend.Concat(result, parts, 0);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }
}

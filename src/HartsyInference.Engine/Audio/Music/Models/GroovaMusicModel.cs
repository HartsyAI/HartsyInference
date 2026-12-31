using System.Text.Json;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Audio;

/// <summary>Local academic evaluation of inclusionAI/GroovaMusic. Both files stay in their published directory layout.</summary>
internal static class GroovaMusicModel
{
    private const int SampleRate = 48000;

    internal static MusicModelDescriptor Descriptor { get; } = new()
    {
        ManagesOwnWeights = false,
        CacheKey = selector => $"groovamusic|{ProducerPath(selector.LocalPath)}",
        LoadAsync = (_, selector, cancel) => Task.FromResult(Load(ProducerPath(selector.LocalPath), cancel)),
        Stages = _ => [(MusicStageNames.Acoustic, 95), (MusicStageNames.Decode, 5)],
    };

    internal static string ProducerPath(string? local)
    {
        string path = string.IsNullOrWhiteSpace(local) ? AudioModelRoot.WeightsDirectory("music", "groovamusic") : local;
        if (Path.GetExtension(path).Equals(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            return Path.GetFullPath(path);
        }
        string folder = File.Exists(Path.Combine(path, "model.safetensors")) ? path : Path.Combine(path, "groova");
        return Path.GetFullPath(Path.Combine(folder, "model.safetensors"));
    }

    private static IMusicRunner Load(string path, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        string folder = Path.GetDirectoryName(path)!;
        string decoderPath = Path.GetFullPath(Path.Combine(folder, "..", "msvae", "model.safetensors"));
        string tokenizerPath = Path.Combine(folder, "tokenizer.json");
        string tokensPath = Path.Combine(folder, "tokenizer_config.json");
        string configPath = Path.Combine(folder, "config.json");
        foreach (string file in new[] { path, decoderPath, tokenizerPath, tokensPath, configPath })
        {
            if (!File.Exists(file))
            {
                throw new FileNotFoundException($"GroovaMusic requires the local academic research checkpoint. Missing {file}.", file);
            }
        }

        using JsonDocument config = JsonDocument.Parse(File.ReadAllBytes(configPath));
        JsonElement flow = config.RootElement.GetProperty("dit_config").GetProperty("cfm_config");
        float[] mean = Statistics(flow, "history_noise_mean");
        float[] std = Statistics(flow, "history_noise_std");
        using JsonDocument tokens = JsonDocument.Parse(File.ReadAllBytes(tokensPath));
        JsonElement special = tokens.RootElement.GetProperty("groova_special_tokens").Clone();
        using FileStream stream = File.OpenRead(tokenizerPath);
        GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(stream);

        LoadScope parts = new();
        try
        {
            Dictionary<string, Tensor> weights = Open(parts, path, decoder: false, cancel);
            Dictionary<string, Tensor> codec = Open(parts, decoderPath, decoder: true, cancel);
            GroovaMusicDecoder decoder = parts.Add(new GroovaMusicDecoder(codec));
            GroovaMusicProducer producer = parts.Add(new GroovaMusicProducer(weights, mean, std) { VocoderWeights = decoder.Weights });

            MusicAudio Synth(IBackend backend, MusicRequest request, StagedProgress? progress, CancellationToken ct)
            {
                ct.ThrowIfCancellationRequested();
                int[] prefix = Prefix(special, request.Genre, request.Prompt, text => tokenizer.Encode(text, addSpecial: true));
                double seconds = request.Duration.Filled();
                using Tensor audio = producer.Generate(backend, prefix, seconds, request.InferSteps.Filled(),
                    (float)request.CfgScale.Filled(), request.Seed ?? 0,
                    (done, total) => progress?.Report(MusicStageNames.Acoustic, done, total), ct);
                progress?.Report(MusicStageNames.Decode, 0, 1);
                (float[] left, float[] right) = decoder.Decode(backend, audio, ct);
                int limit = (int)Math.Ceiling(seconds * SampleRate);
                if (left.Length > limit)
                {
                    Array.Resize(ref left, limit);
                    Array.Resize(ref right, limit);
                }
                progress?.Report(MusicStageNames.Decode, 1, 1);
                return MusicAudio.Stereo(left, right);
            }

            return new MusicRunner(SampleRate, Synth, parts);
        }
        catch
        {
            parts.Dispose();
            throw;
        }
    }

    /// <summary>Places style and lyric spans before the first audio marker, without a chat template.</summary>
    internal static int[] Prefix(JsonElement special, string? style, string lyrics, Func<string, int[]> encode)
    {
        int Id(string name) => special.GetProperty(name + "_token").GetInt32();
        int start = Id("lyrics_start"), end = Id("lyrics_end");
        int[] words = encode(string.IsNullOrWhiteSpace(lyrics) ? "[Instrumental]" : lyrics);
        List<int> prefix = [Id("style_start"), .. encode(style ?? ""), Id("style_end")];
        if (words.Length == 0 || words[0] != start) prefix.Add(start);
        prefix.AddRange(words);
        if (words.Length == 0 || words[^1] != end) prefix.Add(end);
        prefix.Add(Id("audio_start"));
        return [.. prefix];
    }

    private static float[] Statistics(JsonElement flow, string name)
    {
        float[] values = flow.GetProperty(name).EnumerateArray().Select(v => v.GetSingle()).ToArray();
        if (values.Length != 64 || !values.All(float.IsFinite))
        {
            throw new InvalidDataException($"Expected 64 finite values for {name}.");
        }
        return values;
    }

    private static Dictionary<string, Tensor> Open(LoadScope parts, string path, bool decoder, CancellationToken cancel)
    {
        SafeTensorsLoader loader = parts.Add(new SafeTensorsLoader());
        loader.Load(path);
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        foreach ((string key, Tensor tensor) in loader.GetAllTensors())
        {
            parts.Add(tensor);
            cancel.ThrowIfCancellationRequested();
            string name = key;
            if (decoder)
            {
                int start = key.IndexOf("decoder.", StringComparison.Ordinal);
                if (start < 0 || (start > 0 && key[start - 1] != '.'))
                {
                    continue;
                }
                name = key[start..];
            }
            else if (key.StartsWith("abc_head.", StringComparison.Ordinal))
            {
                continue;
            }

            // The shared transformer accepts the native packed linear weights. Only the acoustic stack and codec need F32.
            bool lm = name.StartsWith("base_lm.", StringComparison.Ordinal) || name.StartsWith("residual_lm.", StringComparison.Ordinal);
            weights.Add(name, lm || tensor.DType == DType.F32 ? tensor : parts.Add(tensor.CastTo(DType.F32)));
        }
        return weights;
    }
}

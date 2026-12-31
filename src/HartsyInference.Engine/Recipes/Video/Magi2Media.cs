using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using VideoRgbFrames = HartsyInference.Video.VideoRgbFrames;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Materialize only one decoder at a time. The Wan decoder handles its own latent normalization.</summary>
internal static class Magi2Media
{
    internal static VideoGenerationResult Decode(IBackend host, IBackend videoBackend, Tensor video, Tensor audio,
        string wanPath, string earPath, string statsPath, CancellationToken cancel)
    {
        List<VideoFrame> frames = DecodeVideo(videoBackend, video, wanPath, cancel);
        using DecoderWeights ear = new(earPath, "transformers.", cancel);
        using ShardedSafeTensorSet stats = ShardedSafeTensorSet.OpenFiles([statsPath]);
        using Tensor mean = stats.ReadTensor("mean");
        using Tensor std = stats.ReadTensor("std");
        using Tensor pcm = EarVae.Decode(host, audio, mean, std, ear.Weights, cancel);
        int samples = checked(frames.Count * (44100 / 25));
        if (pcm.Shape[1] != 2 || pcm.Shape[2] < samples)
            throw new InvalidDataException($"Expected stereo audio covering {frames.Count} frames, received {pcm.Shape}.");
        ReadOnlySpan<float> data = pcm.AsReadOnlySpan<float>();
        float[][] channels = [data[..samples].ToArray(), data.Slice((int)pcm.Shape[2], samples).ToArray()];
        return new VideoGenerationResult { Frames = frames, Fps = 25, Audio = AudioBuffer.FromChannels(channels, 44100) };
    }

    internal static List<VideoFrame> DecodeVideo(IBackend backend, Tensor video, string wanPath, CancellationToken cancel)
    {
        List<VideoFrame> frames = [];
        using (DecoderWeights wan = new(wanPath, "conv2.", cancel))
        {
            Wan22VaeDecoder decoder = new(computeDtype: VaePrecisionHelper.PreferredVaeDtype(backend)) { OffloadHistory = true };
            decoder.LoadWeights(wan.Weights);
            try
            {
                backend.PreloadWeights(decoder.EnumerateWeights());
                foreach (Tensor group in decoder.DecodeStreaming(backend, video))
                {
                    using (group)
                    {
                        cancel.ThrowIfCancellationRequested();
                        foreach (byte[] rgb in VideoRgbFrames.ExtractAllFrames(group))
                            frames.Add(new VideoFrame { Index = frames.Count, Width = (int)group.Shape[4], Height = (int)group.Shape[3], Rgb = rgb });
                    }
                }
            }
            finally
            {
                // CausalConv3d may replace its 5-D weight with temporal slices on the first forward.
                Tensor[] weights = decoder.EnumerateWeights().ToArray();
                backend.FreeWeights(weights);
                foreach (Tensor weight in weights)
                    weight.Dispose();
            }
        }
        frames.Add(frames[^1] with { Index = frames.Count, Rgb = frames[^1].Rgb.ToArray() });
        return frames;
    }

    private sealed class DecoderWeights : IDisposable
    {
        internal readonly Dictionary<string, Tensor> Weights = new(StringComparer.Ordinal);

        internal DecoderWeights(string path, string extra, CancellationToken cancel)
        {
            using PytorchPickleLoader loader = new();
            loader.OpenLazy(path);
            try
            {
                foreach (string key in loader.Descriptors.Keys)
                {
                    cancel.ThrowIfCancellationRequested();
                    if (key.StartsWith("decoder.", StringComparison.Ordinal) || key.StartsWith(extra, StringComparison.Ordinal))
                        Weights.Add(key, loader.ReadTensor(key, DType.F32));
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            foreach (Tensor tensor in Weights.Values)
                tensor.Dispose();
        }
    }
}

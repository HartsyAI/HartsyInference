using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Heads;
using HartsyInference.Diffusion.Streaming;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Replays the model calls of upstream's own rollout, recorded by <c>tests/python-reference/pixvid/dump_pixvid_world.py</c>, on a backend.
/// Every call gets upstream's input frames, so what can differ is the model and what the window and the head's history carry over.</summary>
internal sealed class PixVidWorldReference : IDisposable
{
    private const float SigmaFloor = 0.05f;
    private readonly PixVidReference _model;
    private readonly JsonDocument _meta;

    public PixVidWorldReference()
    {
        string directory = Path.Combine(AppContext.BaseDirectory, "Fixtures", "PixVidWorld");
        _model = new PixVidReference(Path.Combine(directory, "weights.safetensors"), Path.Combine(directory, "reference.safetensors"));
        _meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(directory, "meta.json")));
    }

    public WanVideoConfig Config => _model.Config;

    /// <summary>The largest relative RMS error of each stage over the calls of <paramref name="rollout"/> (<c>clean</c> or <c>noisy</c>).</summary>
    /// <param name="stages">Compares the blocks too, through the stage dumps, which turn off a shortcut of the Wan block.</param>
    /// <param name="storage">What the window keeps its keys and values in.</param>
    public Dictionary<string, double> Replay(IBackend backend, string rollout, bool stages, DType? storage = null)
    {
        Call[] calls = [.. _meta.RootElement.GetProperty("calls").GetProperty(rollout).EnumerateArray().Select(Call.Read)];
        JsonElement config = _meta.RootElement.GetProperty("config");
        FrameCamera[] cameras = Cameras();
        string dumpDir = Path.Combine(Path.GetTempPath(), $"hartsy-pixvid-world-{Guid.NewGuid():N}");
        using IDisposable? dumps = stages ? KnobProfile.Create("pixvid-world-layer-diff").With(EngineKnobs.WanDebugDir, dumpDir).Push() : null;
        using Tensor text = _model.TextRows();
        using ConvPixelHead head = new(Config.InnerDim, ConvPixelHeadWeights.FromCheckpoint(_model.Weights));
        using WanVideoTransformer transformer = new(Config) { OutputHead = head };
        transformer.LoadWeights(_model.Weights);
        List<Tensor> loaded = [.. transformer.EnumerateWeights()];
        backend.PreloadWeights(loaded);
        Dictionary<string, double> errors = [];
        try
        {
            using CameraFrameWindow window = new(backend, Config.NumLayers, config.GetProperty("local_attn_frames").GetInt32(),
                config.GetProperty("sink_frames").GetInt32(), storage);
            using CausalStreamCache history = new(backend, frameAxis: 2);
            for (int i = 0; i < calls.Length; i++)
            {
                Call call = calls[i];
                string at = $"{rollout}.{i}.";
                using Tensor sample = _model.Get(at + "x"), velocity = _model.Get(at + "v");
                using Tensor input = _model.ModelInput(sample, call.Timesteps);
                using Tensor x0 = transformer.ForwardCameraWindow(backend, input, text, [.. call.Timesteps.Select(t => _model.Calibration.Sigma(t / 1000f) * 1000f)],
                    call.Frame, cameras[call.Frame..(call.Frame + call.Timesteps.Length)], window, history, call.HeadEnd);
                if (window.Length != call.Window) throw new InvalidOperationException($"Call {i}: the window holds {window.Length} frames; upstream's holds {call.Window}.");
                Keep(errors, "v", PixVidReference.RelativeRms(velocity.AsReadOnlySpan<float>(), Velocity(sample, PixVidReference.FramesFirst(x0), call.Timesteps)));
                for (int b = 0; stages && b < Config.NumLayers; b++)
                {
                    using Tensor block = _model.Get($"{at}block.{b}");
                    Keep(errors, $"block.{b}", PixVidReference.RelativeRms(block.AsReadOnlySpan<float>(), PixVidReference.ReadDump(dumpDir, $"blocks_{b}")));
                }
                // Upstream commits the head's history when a frame is final: the next call no longer runs it.
                int final = call.Frame + (call.HeadEnd ?? call.Timesteps.Length);
                if (i + 1 < calls.Length && calls[i + 1].Frame >= final) history.Commit();
            }
        }
        finally
        {
            backend.FreeWeights([.. loaded.Union(transformer.EnumerateWeights())]);
            if (Directory.Exists(dumpDir)) Directory.Delete(dumpDir, recursive: true);
        }
        return errors;
    }

    public void Dispose()
    {
        _model.Dispose();
        _meta.Dispose();
    }

    private FrameCamera[] Cameras()
    {
        using Tensor views = _model.Get("viewmats"), lenses = _model.Get("intrinsics");
        FrameCamera[] cameras = new FrameCamera[views.Shape[1]];
        for (int f = 0; f < cameras.Length; f++)
        {
            ReadOnlySpan<float> lens = lenses.AsReadOnlySpan<float>().Slice(9 * f, 9);
            cameras[f] = new FrameCamera(views.AsReadOnlySpan<float>().Slice(16 * f, 16), lens[0], lens[4], lens[2], lens[5]);
        }
        return cameras;
    }

    // Upstream's (x - x0) / max(sigma, floor), each frame at its own sigma.
    private static float[] Velocity(Tensor sample, float[] x0, float[] timesteps)
    {
        ReadOnlySpan<float> x = sample.AsReadOnlySpan<float>();
        float[] velocity = new float[x0.Length];
        int perFrame = x0.Length / timesteps.Length;
        for (int i = 0; i < x0.Length; i++) velocity[i] = (x[i] - x0[i]) / MathF.Max(timesteps[i / perFrame] / 1000f, SigmaFloor);
        return velocity;
    }

    private static void Keep(Dictionary<string, double> errors, string stage, double error) =>
        errors[stage] = Math.Max(errors.GetValueOrDefault(stage), error);

    private sealed record Call(int Frame, float[] Timesteps, int? HeadEnd, int Window)
    {
        public static Call Read(JsonElement call) => new(call.GetProperty("frame").GetInt32(),
            [.. call.GetProperty("timesteps").EnumerateArray().Select(t => t.GetSingle())],
            call.GetProperty("head_end") is { ValueKind: JsonValueKind.Number } end ? end.GetInt32() : null, call.GetProperty("window").GetInt32());
    }
}

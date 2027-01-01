using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>GroovaMusic's acoustic patch feedback, stop classifier and guided conditional flow.</summary>
internal sealed class GroovaMusicAcoustics : IDisposable
{
    private const int Channels = 64;
    private const int Patch = 4;
    private const int History = 16;
    private const int Prefix = 3;
    private const int Tokens = Prefix + History + Patch;
    private const string Estimator = "feat_decoder.estimator.";
    private readonly IBackend _backend;
    private readonly IReadOnlyDictionary<string, Tensor> _weights;
    private readonly GroovaMusicStack _encoder, _decoder;
    private readonly float[] _mean, _std;
    private readonly int _width;
    private readonly Tensor _mask, _time, _main, _auxiliary, _empty, _past, _patch, _velocity;
    private readonly float[] _velocities = new float[2 * Patch * Channels];
    private readonly StepGraphFailureBudget _budget = new();
    private Tensor[] _resident = [];
    private readonly bool _half;
    private readonly Dictionary<float, Tensor> _times = [];
    private bool _capture;
    private int _calls;
    private object? _graph;

    internal GroovaMusicAcoustics(IBackend backend, IReadOnlyDictionary<string, Tensor> weights, float[] historyMean, float[] historyStd)
    {
        if (historyMean.Length != Channels || historyStd.Length != Channels)
            throw new ArgumentException("GroovaMusic requires one noise mean and deviation per channel.");
        _backend = backend;
        _weights = weights;
        _mean = historyMean;
        _std = historyStd;
        _encoder = new GroovaMusicStack(weights, "feat_encoder.encoder", 12, Patch + 1);
        _decoder = new GroovaMusicStack(weights, Estimator + "decoder", 16, Tokens);
        _width = checked((int)weights[Estimator + "in_proj.weight"].Shape[0]);
        _half = backend.Device.IsCuda && weights.ContainsKey(Estimator + "decoder.layers.0.self_attn.qkv_proj.weight")
            && weights[Estimator + "decoder.layers.0.self_attn.o_proj.weight"].DType == DType.F16;

        _past = Matrix(History, Channels);
        _patch = Matrix(Patch, Channels);
        _velocity = Matrix(2 * Patch, Channels);
        _time = Matrix(1, _width);
        _main = Matrix(1, _width);
        _auxiliary = Matrix(1, _width);
        _empty = Matrix(2, _width);
        _empty.AsSpan<float>().Clear();
        _mask = Matrix(Tokens, Tokens);
        WriteMask(_mask.AsSpan<float>());
    }

    public void Dispose()
    {
        if (_graph is not null) _backend.DisposeGraph(_graph);
        if (_resident.Length > 0) _backend.FreeWeights(_resident);
        foreach (Tensor time in _times.Values) time.Dispose();
        _time.Dispose();
        _main.Dispose();
        _auxiliary.Dispose();
        _empty.Dispose();
        _past.Dispose();
        _patch.Dispose();
        _velocity.Dispose();
        _mask.Dispose();
        _encoder.Dispose();
        _decoder.Dispose();
    }

    // The velocity estimator runs at every flow step. Reserve its weights before the much less frequent LM.
    internal void Prepare(IEnumerable<Tensor> vocoderWeights, IEnumerable<Tensor> languageWeights)
    {
        if (!_half) return;
        _resident = _weights.Where(pair => pair.Key.StartsWith(Estimator, StringComparison.Ordinal))
            .Select(pair => pair.Value).Concat(_decoder.Tables).Append(_mask).Append(_empty)
            .Where(t => !_backend.IsWeightResident(t)).OrderBy(t => t.ElementCount).ToArray();
        // Windows counts the previous vocoder's idle pool against preload headroom.
        if (OperatingSystem.IsWindows()) _backend.TrimMemoryPool();
        _backend.PreloadWeights(_resident);
        // Prefer weights used on every solver step over LM weights used once per patch.
        if (!_resident.All(_backend.IsWeightResident))
        {
            Tensor[] missing = _resident.Where(t => !_backend.IsWeightResident(t)).ToArray();
            long headroom = OperatingSystem.IsWindows() ? EngineKnobs.PreloadHeadroomMb.Value << 20 : 0;
            long needed = missing.Sum(Bytes) + Math.Max(0, headroom - _backend.GetDeviceMemoryUsage().FreeBytes);
            List<Tensor> release = SelectEvictions(vocoderWeights.Where(_backend.IsWeightResident),
                languageWeights.Where(_backend.IsWeightResident), needed);
            if (release.Count > 0)
            {
                _backend.FreeWeights(release);
                _backend.TrimMemoryPool();
                _backend.PreloadWeights(missing);
            }
        }
        // Stage profiling synchronizes inside attention. A streamed layer also cannot be replayed safely.
        _capture = !StageProfiler.Enabled && !EngineKnobs.Profile.Value && EngineKnobs.DitGraphDefaultOn.Value
            && _resident.All(_backend.IsWeightResident);
    }

    private static long Bytes(Tensor tensor) => Tensor.ComputeByteSize(tensor.Shape, tensor.DType);

    /// <summary>Release idle vocoder weights before displacing any active language projections.</summary>
    internal static List<Tensor> SelectEvictions(IEnumerable<Tensor> vocoder, IEnumerable<Tensor> language, long needed)
    {
        List<Tensor> release = vocoder.ToList();
        needed -= release.Sum(Bytes);
        if (needed <= 0) return release;
        foreach (Tensor weight in language.OrderByDescending(Bytes))
        {
            release.Add(weight);
            needed -= Bytes(weight);
            if (needed <= 0) break;
        }
        return release;
    }

    private void Estimate(CancellationToken cancel)
    {
        // Add replaces its destination allocation, so use a graph-local residual stream.
        // Keep the input and projected velocity at fixed addresses across replays.
        void Forward()
        {
            using Tensor conditions = Linear(_past, Estimator + "cond_proj");
            using Tensor current = Linear(_patch, Estimator + "in_proj");
            using Tensor input = Matrix(2 * Tokens, _width);
            _backend.Concat(input, [_main, _auxiliary, _time, conditions, current, _empty, _time, conditions, current], 0);
            using Tensor? half = _half ? new(input.Shape, DType.F16) : null;
            if (half is not null) _backend.CastToF16(half, input);
            Tensor rows = half ?? input;
            _decoder.Forward(_backend, rows, Tokens, _mask, cancel);
            Project(rows);
        }
        if (_capture && _graph is null && _calls++ >= 3 && !_budget.Exhausted)
        {
            _graph = StepGraphCapture.TryCapture(_backend, Forward, _budget, "GroovaMusic");
        }
        if (_graph is null) Forward();
        else _backend.LaunchGraph(_graph);
    }

    // Project only the patch rows. ReadResidentInto keeps the destination bound for the next replay.
    private void Project(Tensor rows)
    {
        using Tensor conditional = new(new TensorShape(Patch, _width), rows.DType);
        using Tensor unconditional = new(conditional.Shape, rows.DType);
        _backend.SliceRows(conditional, rows, Tokens - Patch);
        _backend.SliceRows(unconditional, rows, 2 * Tokens - Patch);
        using Tensor targets = new(new TensorShape(2 * Patch, _width), rows.DType);
        _backend.Concat(targets, [conditional, unconditional], 0);
        using Tensor? floats = _half ? Matrix(2 * Patch, _width) : null;
        if (floats is not null) _backend.CastToF32(floats, targets);
        using Tensor result = Linear(floats ?? targets, Estimator + "out_proj");
        _backend.CopyInto(_velocity, result);
    }

    /// <summary>Returns the learned summary token of a four-frame patch projected to LM width.</summary>
    internal Tensor Encode(Tensor patch, CancellationToken cancel = default)
    {
        using Tensor frames = Linear(patch, "feat_encoder.in_proj");
        int width = (int)frames.Shape[1];
        using Tensor first = _weights["feat_encoder.special_token"].Reshape(new TensorShape(1, width));
        using Tensor sequence = Matrix(Patch + 1, width);
        _backend.Concat(sequence, [first, frames], 0);
        _encoder.Forward(_backend, sequence, Patch + 1, null, cancel);
        using Tensor summary = Matrix(1, width);
        _backend.SliceRows(summary, sequence, 0);
        return Linear(summary, "enc_to_lm_proj");
    }

    /// <summary>Rounds the bounded latent to one of 19 levels before the output projection.</summary>
    internal Tensor Quantize(Tensor hidden)
    {
        using Tensor latent = Linear(hidden, "fsq_layer.in_proj");
        foreach (ref float x in latent.AsSpan<float>()) x = MathF.Round(9 * MathF.Tanh(x)) / 9;
        return Linear(latent, "fsq_layer.out_proj");
    }

    /// <summary>The first logit wins a tie, so only a strictly larger second logit stops generation.</summary>
    internal bool ShouldStop(Tensor hidden)
    {
        using Tensor state = Linear(hidden, "stop_proj");
        _backend.Silu(state, state);
        using Tensor logits = Linear(state, "stop_head");
        ReadOnlySpan<float> scores = logits.AsReadOnlySpan<float>();
        return scores[1] > scores[0];
    }

    /// <summary>Integrates an owned [4,64] patch against up to four previous patches, left padded to [16,64].</summary>
    internal Tensor GeneratePatch(Tensor hidden, Tensor residual, Tensor history, int historyPatches, int steps, float guidance,
        Random random, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(steps);
        if ((uint)historyPatches > History / Patch) throw new ArgumentOutOfRangeException(nameof(historyPatches));
        using Tensor main = Linear(hidden, "lm_to_dit_proj");
        using Tensor auxiliary = Linear(residual, "res_to_dit_proj");
        _backend.CopyInto(_main, main);
        _backend.CopyInto(_auxiliary, auxiliary);
        using Tensor delta = Time(0, Estimator + "delta_time_mlp.linear_1", Estimator + "delta_time_mlp.linear_2");
        using Tensor past = Matrix(History, Channels);
        using Tensor noise = Matrix(History, Channels);
        using Tensor momentum = Matrix(Patch, Channels);
        momentum.AsSpan<float>().Clear();
        Tensor patch = Matrix(Patch, Channels);
        try
        {
            NumpyRandomState gaussian = new((uint)random.Next());
            gaussian.FillStandardNormal(patch.AsSpan<float>());
            gaussian.FillStandardNormal(noise.AsSpan<float>());
            // CFG-Zero* leaves the initial velocity zero. The released non-mean estimator always sees delta time zero.
            int skip = Math.Max(1, (int)((steps + 1L) * 0.04));
            for (int i = skip; i < steps; i++)
            {
                cancel.ThrowIfCancellationRequested();
                float t = Schedule(i, steps);
                Condition(past.AsSpan<float>(), history.AsReadOnlySpan<float>(), noise.AsReadOnlySpan<float>(), historyPatches, t);
                // Time conditioning is identical across patches. Limit the cache for unusually long schedules.
                bool cached = _times.TryGetValue(t, out Tensor? time);
                time ??= Time(t, Estimator + "time_mlp.linear_1", Estimator + "time_mlp.linear_2");
                using Tensor? transient = !cached && _times.Count >= 128 ? time : null;
                if (!cached)
                {
                    if (transient is null) _times.Add(t, time);
                    _backend.Add(time, time, delta);
                }
                _backend.CopyInto(_past, past);
                _backend.CopyInto(_patch, patch);
                _backend.CopyInto(_time, time);
                Estimate(cancel);
                _backend.ReadResidentInto(_velocity, _velocities);
                Advance(patch.AsSpan<float>(), _velocities, momentum.AsSpan<float>(),
                    t - Schedule(i + 1, steps), guidance, i >= steps / 2);
            }
            return patch;
        }
        catch
        {
            patch.Dispose();
            throw;
        }
    }

    private static float Schedule(int index, int steps)
    {
        float t = 1f - (float)index / steps;
        return t + (MathF.Cos(MathF.PI * 0.5f * t) - 1 + t);
    }

    private Tensor Time(float t, string first, string second)
    {
        using Tensor embedding = Matrix(1, _width);
        Span<float> values = embedding.AsSpan<float>();
        int half = _width / 2;
        float rate = -MathF.Log(10000) / (half - 1);
        for (int i = 0; i < half; i++)
            (values[i], values[i + half]) = MathF.SinCos(t * 1000 * MathF.Exp(i * rate));
        using Tensor inner = Linear(embedding, first);
        _backend.Silu(inner, inner);
        return Linear(inner, second);
    }

    /// <summary>During the first five layers only history queries can see history keys.</summary>
    internal static void WriteMask(Span<float> mask)
    {
        mask.Clear();
        for (int i = 0; i < Tokens; i++)
        {
            if (i < Prefix || i >= Prefix + History)
                mask.Slice(i * Tokens + Prefix, History).Fill(float.NegativeInfinity);
        }
    }

    private void Condition(Span<float> output, ReadOnlySpan<float> history, ReadOnlySpan<float> noise, int patches, float t)
    {
        int padding = (History - patches * Patch) * Channels;
        output[..padding].Clear();
        float a = 0.5f * t;
        float scale = MathF.Sqrt(1 - a * a) - 1;
        for (int i = padding; i < output.Length; i++)
        {
            int c = i % Channels;
            output[i] = history[i] + scale * (history[i] - _mean[c]) + a * _std[c] * noise[i];
        }
    }

    /// <summary>Switches from projected CFG to adaptive guidance with momentum at the midpoint.</summary>
    internal static void Advance(Span<float> x, ReadOnlySpan<float> velocities, Span<float> momentum, float dt, float cfg, bool adaptive)
    {
        ReadOnlySpan<float> positive = velocities[..x.Length], negative = velocities[x.Length..];
        float dot = 0, squared = 0;
        for (int i = 0; i < x.Length; i++)
        {
            float p = positive[i], n = negative[i];
            if (adaptive) momentum[i] = p - n - 0.5f * momentum[i];
            dot += adaptive ? p * momentum[i] : p * n;
            squared += adaptive ? p * p : n * n;
        }
        float norm = MathF.Sqrt(squared) + 1e-8f;
        float scale = dot / (adaptive ? norm * norm : squared + 1e-8f);
        for (int i = 0; i < x.Length; i++)
        {
            float difference = adaptive ? momentum[i] - scale * positive[i] : positive[i] - scale * negative[i];
            x[i] -= dt * (positive[i] + (cfg - 1) * difference);
        }
    }

    private static Tensor Matrix(int rows, int width) => new(new TensorShape(rows, width), DType.F32);

    private Tensor Linear(Tensor input, string name)
    {
        Tensor weight = _weights[name + ".weight"];
        Tensor output = Matrix((int)input.Shape[0], (int)weight.Shape[0]);
        try
        {
            _backend.Linear(output, input, weight, _weights.GetValueOrDefault(name + ".bias"));
            return output;
        }
        catch
        {
            output.Dispose();
            throw;
        }
    }
}

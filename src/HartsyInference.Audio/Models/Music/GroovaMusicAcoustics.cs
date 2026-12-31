using HartsyInference.Core.Backends;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>GroovaMusic's acoustic patch feedback, stop classifier and guided conditional flow.</summary>
internal sealed class GroovaMusicAcoustics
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

    internal GroovaMusicAcoustics(IBackend backend, IReadOnlyDictionary<string, Tensor> weights, float[] historyMean, float[] historyStd)
    {
        if (historyMean.Length != Channels || historyStd.Length != Channels)
            throw new ArgumentException("GroovaMusic requires one noise mean and deviation per channel.");
        _backend = backend;
        _weights = weights;
        _mean = historyMean;
        _std = historyStd;
        _encoder = new GroovaMusicStack(weights, "feat_encoder.encoder", 12);
        _decoder = new GroovaMusicStack(weights, Estimator + "decoder", 16);
        _width = checked((int)weights[Estimator + "in_proj.weight"].Shape[0]);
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
        using Tensor empty = Matrix(2, _width);
        empty.AsSpan<float>().Clear();
        using Tensor mask = Matrix(Tokens, Tokens);
        WriteMask(mask.AsSpan<float>());
        using Tensor delta = Time(0, Estimator + "delta_time_mlp.linear_1", Estimator + "delta_time_mlp.linear_2");
        using Tensor past = Matrix(History, Channels);
        using Tensor noise = Matrix(History, Channels);
        using Tensor momentum = Matrix(Patch, Channels);
        momentum.AsSpan<float>().Clear();
        using Tensor rows = Matrix(2 * Tokens, _width);
        using Tensor targets = Matrix(2 * Patch, _width);
        using Tensor conditional = Matrix(Patch, _width);
        using Tensor unconditional = Matrix(Patch, _width);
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
                using Tensor time = Time(t, Estimator + "time_mlp.linear_1", Estimator + "time_mlp.linear_2");
                _backend.Add(time, time, delta);
                using Tensor conditions = Linear(past, Estimator + "cond_proj");
                using Tensor current = Linear(patch, Estimator + "in_proj");
                _backend.Concat(rows, [main, auxiliary, time, conditions, current, empty, time, conditions, current], 0);
                _decoder.Forward(_backend, rows, Tokens, mask, cancel);
                _backend.SliceRows(conditional, rows, Tokens - Patch);
                _backend.SliceRows(unconditional, rows, 2 * Tokens - Patch);
                _backend.Concat(targets, [conditional, unconditional], 0);
                using Tensor velocities = Linear(targets, Estimator + "out_proj");
                Advance(patch.AsSpan<float>(), velocities.AsReadOnlySpan<float>(), momentum.AsSpan<float>(),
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

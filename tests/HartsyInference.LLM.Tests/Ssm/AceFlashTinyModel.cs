using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.LLM.Tests.Ssm;

/// <summary>The tiny random ACE Music V1 Flash language model of <c>tests/python-reference/dump_ace_flash_lm_tiny.py</c> and upstream's logits for it.</summary>
internal sealed unsafe class AceFlashTinyModel : IDisposable
{
    private readonly SafeTensorsLoader _weights = new(), _expected = new();
    private readonly Qwen35HfConfig _config;

    public AceFlashTinyModel()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "AceFlash");
        _weights.Load(Path.Combine(dir, "ace_flash_lm_tiny.safetensors"));
        _expected.Load(Path.Combine(dir, "ace_flash_lm_tiny_expected.safetensors"));
        _config = Qwen35HfConfig.FromJson(File.ReadAllText(Path.Combine(dir, "ace_flash_lm_tiny_config.json")));
    }

    public Tensor Weight(string name) => _weights.GetTensor(name);

    /// <summary>The looped model with the repeated block run <paramref name="depth"/> times.</summary>
    /// <param name="context">The longest context, or null for all positions the initial state covers.</param>
    public Qwen35Model Build(int depth, int? context = null)
    {
        Dictionary<string, Tensor> weights = [];
        foreach (string name in _weights.Descriptors.Keys) weights[name] = _weights.GetTensor(name);
        LoopInjection injection = new(new LoopLayerPlan(8, 16, depth, _config.NumLayers), weights["loop.projection.weight"], weights["loop.scale"],
            weights["loop.decay"], weights["loop.initial_state"], 1e-6f);
        return Qwen35Model.FromHuggingFace(weights, _config, maxSequenceLength: context ?? injection.Positions, injection: injection);
    }

    /// <summary>relRMS against upstream's logits: every position of one pass, and the worst position of a prefill followed by single-token steps, with
    /// the prefill in one chunk and in two.</summary>
    public (double Pass, double Cached) Compare(IBackend backend, Qwen35Model model, int depth)
    {
        Tensor idTensor = _expected.GetTensor("input_ids");
        int[] ids = new ReadOnlySpan<int>((void*)idTensor.DataPointer, (int)idTensor.ElementCount).ToArray();
        float[] hidden = model.ForwardHiddenStates(backend, ids);
        using Tensor rows = new(new TensorShape(1, ids.Length, model.DModel), DType.F32);
        hidden.AsSpan().CopyTo(rows.AsSpan<float>());
        using Tensor logits = model.ProjectLogits(backend, rows, ids.Length);
        backend.Sync();
        double pass = RelativeRms(_expected.GetTensor($"logits_depth{depth}").AsReadOnlySpan<float>(), logits.AsReadOnlySpan<float>());

        return (pass, Math.Max(Cached(backend, model, depth, ids, 15), Cached(backend, model, depth, ids, 6, 9)));
    }

    /// <summary>The worst position of a prefill in <paramref name="chunks"/> followed by single-token steps; the end of every chunk is compared too.</summary>
    private double Cached(IBackend backend, Qwen35Model model, int depth, int[] ids, params int[] chunks)
    {
        ReadOnlySpan<float> expected = _expected.GetTensor($"cached_depth{depth}").AsReadOnlySpan<float>();
        model.ResetState();
        double worst = 0;
        for (int t = 0, step = 0; t < ids.Length; step++)
        {
            int next = t + (step < chunks.Length ? chunks[step] : 1);
            float[] last = model.ForwardLastLogits(backend, ids[t..next]);
            worst = Math.Max(worst, RelativeRms(expected.Slice((next - 1) * model.VocabSize, model.VocabSize), last));
            t = next;
        }
        return worst;
    }

    public void Dispose()
    {
        _weights.Dispose();
        _expected.Dispose();
    }

    private static double RelativeRms(ReadOnlySpan<float> want, ReadOnlySpan<float> got)
    {
        Assert.Equal(want.Length, got.Length);
        double num = 0, den = 0;
        for (int i = 0; i < want.Length; i++)
        {
            num += (want[i] - (double)got[i]) * (want[i] - (double)got[i]);
            den += (double)want[i] * want[i];
        }
        return Math.Sqrt(num / den);
    }
}

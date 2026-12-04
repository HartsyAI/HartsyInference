using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The protocol oracle's stand-in model: a row is (token id, cache position); the next token is <c>Script[min(Step, end)]</c>, one
/// step per forward.</summary>
internal sealed class DuoScriptedForward : IDuoIntentForward
{
    private int _length;

    public int[] Script { get; set; } = [0];

    public int Step { get; set; }

    public List<(int[] Ids, int Start, int Visuals)> Calls { get; } = [];

    public int HiddenSize => 2;

    public DuoIntentForwardResult Forward(int[] ids, IReadOnlyList<DuoIntentVisual> visuals, IReadOnlyList<int> selected)
    {
        int start = _length;
        float[] rows = [.. selected.SelectMany(s => new[] { (float)ids[s], start + s })];
        _length += ids.Length;
        int token = Script[Math.Min(Step, Script.Length - 1)];
        Step++;
        Calls.Add((ids, start, visuals.Count));
        return new DuoIntentForwardResult(rows, token);
    }

    public Qwen3VlSessionMark Mark() => new(_length, _length);

    public void Rewind(Qwen3VlSessionMark mark) => _length = mark.Length;

    public void Reset() => _length = 0;
}

using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Tests;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>A stand-in Intent whose rows have the tiny DiT's text width: a row is a function of its token id and cache position, and each chunk's
/// reply comes from <see cref="Script"/> by the chunk's number (counted by its user-prompt forward). Can fail on a given chunk.</summary>
internal sealed class DuoConversationForward(int width) : IDuoIntentForward
{
    private int _length;
    private int[] _reply = [];
    private int _at;

    public Func<int, int[]> Script { get; set; } = _ => [];

    public int Chunks { get; private set; }

    public int Resets { get; private set; }

    /// <summary>The prompt forward of this chunk throws.</summary>
    public int? FailAtChunk { get; set; }

    public int HiddenSize => width;

    public DuoIntentForwardResult Forward(int[] ids, IReadOnlyList<DuoIntentVisual> visuals, IReadOnlyList<int> selected)
    {
        int start = _length;
        if (selected.Count == 0 && ids.Length > 1)
        {
            if (FailAtChunk == Chunks)
            {
                throw new InvalidOperationException("injected Intent failure");
            }
            _reply = Script(Chunks++);
            _at = 0;
        }
        float[] rows = new float[selected.Count * width];
        for (int r = 0; r < selected.Count; r++)
        {
            int s = selected[r];
            for (int c = 0; c < width; c++)
            {
                rows[(r * width) + c] = MathF.Sin((ids[s] % 101 * 0.37f) + ((start + s) * 0.011f) + c) * 0.5f;
            }
        }
        _length += ids.Length;
        int next = _at < _reply.Length ? _reply[_at++] : DuoConversationFakes.Eos;
        return new DuoIntentForwardResult(rows, next);
    }

    public Qwen3VlSessionMark Mark() => new(_length, _length);

    public void Rewind(Qwen3VlSessionMark mark) => _length = mark.Length;

    public void Reset()
    {
        _length = 0;
        Resets++;
    }
}

/// <summary>A recogniser that hears scripted words: each word is reported final in the step of the chunk it ends in.</summary>
internal sealed class DuoScriptedTranscriber(IReadOnlyList<(string Text, double Start, double End)> words) : IDuoUserSpeechTranscriber
{
    private long _samples;
    private int _chunk;
    private readonly HashSet<int> _sent = [];

    public int Steps { get; private set; }

    public bool Disposed { get; private set; }

    public DuoUserSpeechChunk Step(ReadOnlySpan<float> chunkPcm)
    {
        double start = _samples / (double)IDuoUserSpeechTranscriber.SampleRate;
        _samples += chunkPcm.Length;
        double end = _samples / (double)IDuoUserSpeechTranscriber.SampleRate;
        List<DuoUserSpeechWord> final = [];
        for (int i = 0; i < words.Count; i++)
        {
            if (words[i].End <= end && _sent.Add(i))
            {
                final.Add(Word(i));
            }
        }
        Steps++;
        return new DuoUserSpeechChunk
        {
            ChunkIndex = _chunk++, StartSeconds = start, EndSeconds = end, Text = string.Join(' ', final.Select(w => w.Text)), Words = final,
            NewlyFinal = final, DecodeSkipped = false, ElapsedMilliseconds = 5, IsStandIn = true, Source = "scripted", Model = "scripted",
        };
    }

    public IReadOnlyList<DuoUserSpeechWord> Flush() => [.. Enumerable.Range(0, words.Count).Where(_sent.Add).Select(Word)];

    public void Reset()
    {
        _samples = 0;
        _chunk = 0;
        _sent.Clear();
    }

    public void Dispose() => Disposed = true;

    private DuoUserSpeechWord Word(int i) => new(words[i].Text, words[i].Start, words[i].End, (int)(words[i].Start / 0.708), true);
}

/// <summary>Shared ids, tokenizer and devices of the conversation tests.</summary>
internal static class DuoConversationFakes
{
    public const int Wait = 151676, Speak = 151680, Eos = 151645;

    public static readonly Dictionary<string, int> Specials = new()
    {
        ["<|endoftext|>"] = 151643, ["<|im_start|>"] = 151644, ["<|im_end|>"] = Eos, ["<|vision_start|>"] = 151652, ["<|vision_end|>"] = 151653,
        ["<|video_pad|>"] = 151656, ["<wait>"] = Wait, ["<blank>"] = 151677, ["<chunk_708>"] = 151679, ["<speak>"] = Speak,
    };

    public static DuoIntentTokens Tokens() => new(new DuoIntentTestTokenizer(Specials, new Dictionary<string, int>()));

    /// <summary>A reply of <c>&lt;speak&gt;</c> and <paramref name="words"/> (one token per character), ended.</summary>
    public static int[] Say(string words) => [Speak, .. words.Select(c => (int)c), Eos];

    public static int[] Listen() => [Wait, Eos];
}

/// <summary>A device whose memory books the test keeps over the CPU backend's compute: placed weights count against the capacity, and a free sends
/// their bytes to the pool until it is trimmed. With a <see cref="Kind"/> its backends report that device (a second card) instead of the CPU.</summary>
internal sealed class DuoTrackingDevice
{
    private readonly Dictionary<Tensor, long> _placed = new(ReferenceEqualityComparer.Instance);

    public DuoTrackingDevice(CpuBackend inner, DeviceKind? kind = null)
    {
        Kind = kind;
        Backend = Attach(inner);
    }

    /// <summary>The device its backends report; null keeps the CPU's.</summary>
    public DeviceKind? Kind { get; }

    /// <summary>Another backend over <paramref name="inner"/> that books its placed weights on this same device, as a second model sharing one
    /// card would; disposing it disposes only <paramref name="inner"/>. <paramref name="onLinear"/>, when given, is called before each Linear (every
    /// forward through a decoder runs some), which then runs on <paramref name="inner"/>.</summary>
    public IBackend Attach(CpuBackend inner, Action? onLinear = null)
    {
        IBackend books = DispatchProxy.Create<IBackend, Proxy>();
        Proxy proxy = (Proxy)(object)books;
        proxy.Device = this;
        proxy.Inner = inner;
        proxy.OnLinear = onLinear;
        HashSet<string> intercepted = new(Proxy.Members, StringComparer.Ordinal);
        if (onLinear is not null)
        {
            intercepted.Add("Linear");
        }
        if (Kind is not null)
        {
            intercepted.Add("get_Device");
        }
        return ForwardingBackend.Create(inner, intercept: books, intercepted: intercepted);
    }

    public IBackend Backend { get; }

    public long Capacity { get; set; } = 1L << 40;

    public long ResidentBytes { get; private set; }

    public long PoolBytes { get; private set; }

    public int Placements { get; private set; }

    public long FreeBytes => Capacity - ResidentBytes - PoolBytes;

    /// <summary>Every weight placed at some point.</summary>
    public HashSet<Tensor> EverPlaced { get; } = new(ReferenceEqualityComparer.Instance);

    /// <summary>Whether <paramref name="weight"/> is placed now.</summary>
    public bool Holds(Tensor weight) => _placed.ContainsKey(weight);

    private void Place(IEnumerable<Tensor> weights)
    {
        Placements++;
        foreach (Tensor w in weights)
        {
            EverPlaced.Add(w);
            long bytes = w.DType.ComputeByteCount(w.ElementCount);
            if (_placed.TryAdd(w, bytes))
            {
                ResidentBytes += bytes;
            }
        }
    }

    private void Free(IEnumerable<Tensor> weights)
    {
        foreach (Tensor w in weights)
        {
            if (_placed.Remove(w, out long bytes))
            {
                ResidentBytes -= bytes;
                PoolBytes += bytes;
            }
        }
    }

    public class Proxy : DispatchProxy
    {
        internal static readonly IReadOnlySet<string> Members = new HashSet<string>(StringComparer.Ordinal)
        {
            "GetVramInfo", "GetDeviceMemoryUsage", "PreloadWeights", "FreeWeights", "TrimMemoryPool",
        };

        internal object? Device { get; set; }

        internal IBackend? Inner { get; set; }

        internal Action? OnLinear { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            DuoTrackingDevice device = (DuoTrackingDevice)Device!;
            switch (targetMethod!.Name)
            {
                case "GetVramInfo":
                    return (device.FreeBytes, device.Capacity);
                case "GetDeviceMemoryUsage":
                    return new DeviceMemoryUsage(device.FreeBytes, device.Capacity, device.PoolBytes, 0, device.ResidentBytes, 0);
                case "PreloadWeights":
                    device.Place((IEnumerable<Tensor>)args![0]!);
                    return null;
                case "FreeWeights":
                    device.Free((IEnumerable<Tensor>)args![0]!);
                    return null;
                case "TrimMemoryPool":
                    device.PoolBytes = 0;
                    return null;
                case "Linear":
                    OnLinear!();
                    return targetMethod.Invoke(Inner, args);
                case "get_Device":
                    return device.Kind!.Value;
                default:
                    throw new NotSupportedException($"{targetMethod.Name} is forwarded to the CPU backend.");
            }
        }
    }
}

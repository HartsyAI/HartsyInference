namespace HartsyInference.Audio.Streaming;

/// <summary>One continuous mono signal delivered in arbitrary chunks. Complete once at end of stream.
/// Discard the instance on interruption so no audio crosses turn boundaries.</summary>
public sealed class ChunkResampler
{
    private readonly StreamingResampler _converter;
    private readonly float[] _input;
    private readonly float[] _output;
    private int _count;
    private bool _primed;
    private bool _completed;

    /// <summary>Creates a converter with a bounded frame size for the two rates.</summary>
    public ChunkResampler(int sourceRate, int targetRate)
    {
        if (!StreamingResampler.TryComputeFrameSize(sourceRate, targetRate, 64, 20, 8192, out int size, out string? error))
        {
            throw new ArgumentException(error);
        }
        _converter = new StreamingResampler(sourceRate, targetRate, size);
        _input = new float[size];
        _output = new float[_converter.OutputFrameSize];
    }

    /// <summary>Number of output samples in a complete converted frame.</summary>
    public int OutputFrameSize => _output.Length;

    /// <summary>Returns the converted samples whose right-hand filter context is available.</summary>
    public float[] Push(ReadOnlySpan<float> input)
    {
        if (_completed) throw new InvalidOperationException("This stream is complete.");
        int frames = checked(input.Length + _count) / _input.Length;
        int ready = _primed ? frames : Math.Max(0, frames - 1);
        float[] result = ready == 0 ? [] : new float[checked(ready * _output.Length)];
        int offset = 0;
        while (!input.IsEmpty)
        {
            int take = Math.Min(input.Length, _input.Length - _count);
            input[..take].CopyTo(_input.AsSpan(_count));
            input = input[take..];
            _count += take;
            if (_count != _input.Length) continue;
            _converter.Process(_input, _output);
            if (_primed)
            {
                _output.CopyTo(result, offset);
                offset += _output.Length;
            }
            _primed = true;
            _count = 0;
        }
        return result;
    }

    /// <summary>Supplies silence for the missing context without appending that silence to the result.</summary>
    public float[] Complete()
    {
        if (_completed) return [];
        _completed = true;
        int tail = (int)(((long)_count * _output.Length + _input.Length - 1) / _input.Length);
        int full = _primed ? _output.Length : 0;
        if (full + tail == 0) return [];
        float[] result = new float[checked(full + tail)];
        _input.AsSpan(_count).Clear();
        _converter.Process(_input, _output);
        if (_primed) _output.CopyTo(result, 0);
        if (tail > 0)
        {
            Array.Clear(_input);
            _converter.Process(_input, _output);
            _output.AsSpan(0, tail).CopyTo(result.AsSpan(full));
        }
        return result;
    }
}

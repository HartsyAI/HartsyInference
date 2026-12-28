using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Models.Mistral5;

/// <summary>Applies learned read and write coefficients to the Mistral 5 wide residual streams.</summary>
public sealed class Mistral5WideResidual
{
    private readonly float[] _read, _write, _retain;

    private Mistral5WideResidual(float[] read, float[] write, float[] retain)
    {
        _read = read;
        _write = write;
        _retain = retain;
    }

    /// <summary>Loads learned coefficients for an attention or feed-forward connection.</summary>
    public static Mistral5WideResidual Load(Mistral5Checkpoint checkpoint, string prefix)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        ArgumentException.ThrowIfNullOrWhiteSpace(prefix);
        int count = checkpoint.Config.ResidualStreams;
        float maxForget = checkpoint.Config.ResidualMaxForget;
        float[] read = LoadCoefficients(checkpoint, prefix + ".reader.read_logit", count);
        float[] write = LoadCoefficients(checkpoint, prefix + ".writer.write_logit", count);
        float[] retain = LoadCoefficients(checkpoint, prefix + ".writer.discount.retention_logit", count);
        for (int i = 0; i < count; i++)
        {
            read[i] = Sigmoid(read[i]);
            write[i] = 2f * Sigmoid(write[i]);
            retain[i] = 1f - maxForget * Sigmoid(-retain[i]);
        }
        return new(read, write, retain);
    }

    /// <summary>Loads a residual readout, including shortcut and final reads without a writer.</summary>
    public static Mistral5WideResidual LoadReadout(Mistral5Checkpoint checkpoint, string key)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        float[] read = LoadCoefficients(checkpoint, key, checkpoint.Config.ResidualStreams);
        for (int i = 0; i < read.Length; i++)
            read[i] = Sigmoid(read[i]);
        return new(read, [], []);
    }

    /// <summary>Reduces streams [stream, tokens, hidden] into [tokens, hidden] using the learned read factors.</summary>
    public void Read(IBackend backend, Tensor output, Tensor streams, Tensor scratch)
    {
        Validate(backend, output, streams, scratch);
        long tokens = output.Shape[0];
        using Tensor flat = streams.Reshape(new TensorShape(_read.Length * tokens, output.Shape[1]));
        using Tensor first = flat.SliceRows(0, tokens);
        backend.Scale(output, first, _read[0]);
        for (int i = 1; i < _read.Length; i++)
        {
            using Tensor row = flat.SliceRows(i * tokens, tokens);
            backend.Scale(scratch, row, _read[i]);
            backend.Add(output, output, scratch);
        }
    }

    /// <summary>Applies one retained residual and per-stream write factor to each stream in place.</summary>
    public void Write(IBackend backend, Tensor streams, Tensor update, Tensor scratch)
    {
        if (_write.Length == 0)
            throw new InvalidOperationException("The selected Mistral 5 readout has no residual writer.");
        Validate(backend, update, streams, scratch);
        long tokens = update.Shape[0];
        using Tensor flat = streams.Reshape(new TensorShape(_write.Length * tokens, update.Shape[1]));
        for (int i = 0; i < _write.Length; i++)
        {
            using Tensor row = flat.SliceRows(i * tokens, tokens);
            backend.AffineMix(scratch, row, update, _retain[i], _write[i]);
            backend.CopyTo(row, scratch);
        }
    }

    private void Validate(IBackend backend, Tensor update, Tensor streams, Tensor scratch)
    {
        if (update.Shape.Rank != 2 || streams.Shape != new TensorShape(_read.Length, update.Shape[0], update.Shape[1])
            || scratch.Shape != update.Shape || streams.DType != DType.F32 || update.DType != DType.F32 || scratch.DType != DType.F32
            || streams.Device != backend.Device || update.Device != backend.Device || scratch.Device != backend.Device)
        {
            throw new ArgumentException("Mistral 5 wide residual shapes or storage do not match.");
        }
    }

    private static float[] LoadCoefficients(Mistral5Checkpoint checkpoint, string key, int count)
    {
        using Tensor tensor = checkpoint.GetTensor(key);
        if (tensor.Shape != new TensorShape(count) || (tensor.DType != DType.F32 && tensor.DType != DType.BF16))
            throw new InvalidDataException($"Mistral 5 residual coefficient '{key}' must be BF16 or F32 [{count}].");
        using Tensor floats = tensor.CastTo(DType.F32);
        return floats.AsReadOnlySpan<float>().ToArray();
    }

    private static float Sigmoid(float value) => 1f / (1f + MathF.Exp(-value));
}

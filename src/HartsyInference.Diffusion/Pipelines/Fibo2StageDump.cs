using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>The stages of one Fibo 2.0 edit, written into the directory of <c>diagnostics.fibo2StageDump</c> as float32 <c>.npy</c> so a matte that disagrees with
/// the diffusers reference can be bisected to a stage. Each write reads its tensor back to the host; a run without the setting touches none of this.</summary>
internal sealed class Fibo2StageDump
{
    private readonly string _directory;

    private Fibo2StageDump(string directory)
    {
        _directory = directory;
        Directory.CreateDirectory(directory);
    }

    /// <summary>The dump for <paramref name="directory"/>, or null when the setting is empty.</summary>
    public static Fibo2StageDump? Create(string? directory) => string.IsNullOrWhiteSpace(directory) ? null : new Fibo2StageDump(directory);

    /// <summary>Writes an F32 tensor as <c>{name}.npy</c>.</summary>
    public void Write(string name, Tensor tensor)
    {
        if (tensor.DType != DType.F32)
            throw new ArgumentException($"Stage '{name}' is {tensor.DType}; the dump writes F32.", nameof(tensor));
        int[] shape = new int[tensor.Shape.Rank];
        for (int i = 0; i < shape.Length; i++)
            shape[i] = (int)tensor.Shape[i];
        File.WriteAllBytes(Path.Combine(_directory, name + ".npy"), NpyFile.Float32(tensor.AsReadOnlySpan<float>(), shape));
    }

    /// <summary>Writes a one-dimensional array as <c>{name}.npy</c>.</summary>
    public void Write(string name, ReadOnlySpan<float> values) =>
        File.WriteAllBytes(Path.Combine(_directory, name + ".npy"), NpyFile.Float32(values, [values.Length]));
}

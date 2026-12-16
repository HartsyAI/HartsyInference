using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>A reference safetensors file of <c>Grog3D/Fixtures</c>: its tensors view the mapped file, which stays open until the object is disposed.</summary>
internal sealed class Grog3DFixtureFile : IDisposable
{
    private readonly SafeTensorsLoader _loader = new();

    private Grog3DFixtureFile()
    {
    }

    internal static Grog3DFixtureFile Open(string name)
    {
        Grog3DFixtureFile file = new();
        file._loader.Load(Path.Combine(AppContext.BaseDirectory, "Grog3D", "Fixtures", name));
        return file;
    }

    internal IEnumerable<string> Keys => _loader.Descriptors.Keys;

    internal bool Has(string key) => _loader.Descriptors.ContainsKey(key);

    internal Tensor Tensor(string key) => _loader.GetTensor(key);

    internal float[] Floats(string key)
    {
        using Tensor t = _loader.GetTensor(key);
        return t.AsReadOnlySpan<float>().ToArray();
    }

    internal double[] Doubles(string key)
    {
        using Tensor t = _loader.GetTensor(key);
        return t.AsReadOnlySpan<double>().ToArray();
    }

    internal int[] Ints(string key) => [.. Floats(key).Select(v => (int)v)];

    public void Dispose() => _loader.Dispose();
}

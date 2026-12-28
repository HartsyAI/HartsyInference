using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Hunyuan3D.Part;
using HartsyInference.ThreeD.Tests.Models.Hunyuan3D;

namespace HartsyInference.ThreeD.Tests.Part;

[Collection(nameof(Hunyuan3DHostCounters))]
public sealed class P3SamMlpLoadTests
{
    private const string Prefix = "seg_mlp_1";

    [Theory]
    [InlineData("0.weight", 8, 12, 2)]
    [InlineData("0.bias", 9)]
    [InlineData("2.weight", 8, 7)]
    [InlineData("2.weight", 8, 8, 2)]
    [InlineData("2.bias", 1, 8)]
    [InlineData("4.weight", 1, 7)]
    [InlineData("4.bias", 2)]
    [InlineData("4.bias")]
    public void InvalidOrMissingParametersAreRejectedBeforeAnyCopy(string suffix, params int[] dimensions)
    {
        using Fixture fixture = new();
        string key = $"{Prefix}.{suffix}";
        fixture.Weights[key].Dispose();
        fixture.Weights.Remove(key);
        if (dimensions.Length > 0)
            fixture.Weights[key] = new Tensor(new TensorShape(Array.ConvertAll(dimensions, d => (long)d)), DType.F32);

        // Stop on the first materialization even if a regression reaches the copy.
        using Allocations allocations = new(failAt: 1);
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() => new P3SamMlp(fixture.Weights, Prefix));
        Assert.Contains(key, error.Message);
        Assert.Empty(allocations.Created);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    public void FailureReleasesEveryOwnedCopyIncludingTheInterruptedTensor(int failAt)
    {
        using Fixture fixture = new();
        using Allocations allocations = new(failAt);
        Assert.Throws<OutOfMemoryException>(() => new P3SamMlp(fixture.Weights, Prefix));
        Assert.Equal(failAt, allocations.Created.Count);
        Assert.Equal(allocations.Created.Count, allocations.Released.Count);
        Assert.True(allocations.Created.SetEquals(allocations.Released));
        Assert.Equal(8, fixture.Weights[$"{Prefix}.0.bias"].AsReadOnlySpan<float>().Length);
    }

    [Fact]
    public void LoadedParametersAreIndependentOfTheBorrowedSourceAndRemainFullPrecision()
    {
        using Fixture fixture = new();
        using Allocations allocations = new(failAt: 0);
        using (P3SamMlp mlp = new(fixture.Weights, Prefix))
        {
            Tensor[] copies = [mlp.T0, mlp.TB0, mlp.T1, mlp.TB1, mlp.T2, mlp.TB2];
            string[] names = ["0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias"];
            for (int i = 0; i < copies.Length; i++)
            {
                Tensor original = fixture.Weights[$"{Prefix}.{names[i]}"];
                Assert.NotSame(original, copies[i]);
                Assert.True(copies[i].ForceF32Gemm);
                Assert.Equal(original.Shape, copies[i].Shape);
                Assert.True(original.AsReadOnlySpan<float>().SequenceEqual(copies[i].AsReadOnlySpan<float>()));
            }
        }
        Assert.Equal(6, allocations.Created.Count);
        Assert.Equal(6, allocations.Released.Count);
        Assert.True(allocations.Created.SetEquals(allocations.Released));
    }

    [Fact]
    public void ShortCopiesAndUnexpectedShapesAreRejected()
    {
        using Tensor destination = new(new TensorShape(2, 3), DType.F32);
        Assert.Throws<ArgumentException>(() => P3SamMlp.Copy(new float[5], destination));
        Assert.Throws<ArgumentException>(() => P3SamMlp.Read(destination, new float[5]));
        Assert.Throws<ArgumentException>(() => P3SamMlp.Own(new float[5], 2, 3));
        Assert.Throws<ArgumentException>(() => P3SamMlp.CopyRows(new float[2], 1, new float[2], 1, 2, destination));
        Assert.Throws<ArgumentException>(() => P3SamMlp.MaxRows(destination, 3, 2));
    }

    private sealed class Fixture : IDisposable
    {
        public Dictionary<string, Tensor> Weights { get; } = P3SamHeadsTests.Weights(seed: 13);

        public void Dispose()
        {
            foreach (Tensor tensor in Weights.Values) tensor.Dispose();
        }
    }

    private sealed class Allocations : TensorLifetimeProbe, IDisposable
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private readonly int _failAt;
        private int _count;

        public HashSet<Tensor> Created { get; } = new(ReferenceEqualityComparer.Instance);
        public List<Tensor> Released { get; } = [];

        public Allocations(int failAt)
        {
            _failAt = failAt;
            Tensor.LifetimeProbe = this;
        }

        public override void OnCreated(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId == _thread) Created.Add(tensor);
        }

        public override void OnMaterializing(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId == _thread && ++_count == _failAt)
                throw new OutOfMemoryException("Injected P3-SAM allocation failure.");
        }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed)
        {
            if (Environment.CurrentManagedThreadId == _thread) Released.Add(tensor);
        }

        public void Dispose() => Tensor.LifetimeProbe = null;
    }
}

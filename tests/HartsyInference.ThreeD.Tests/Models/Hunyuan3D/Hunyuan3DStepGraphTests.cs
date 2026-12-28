using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Hunyuan3D;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Models.Hunyuan3D;

public sealed class Hunyuan3DStepGraphTests
{
    /// <summary>Records graph ownership and emulates full-buffer copies, rejecting a mismatched shape before the copy.</summary>
    public class RecordingBackend : DispatchProxy
    {
        public List<string> Calls { get; } = [];
        public List<Tensor> Destinations { get; } = [];

        public object? Owner { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            string name = targetMethod!.Name;
            Calls.Add(name);
            if (name == "get_StepGraphOwner")
                return Owner;
            if (name == "set_StepGraphOwner")
            {
                Owner = args![0];
                return null;
            }
            if (name == nameof(IBackend.CopyInto))
            {
                Tensor dst = (Tensor)args![0]!, src = (Tensor)args![1]!;
                Assert.Equal(src.Shape, dst.Shape);
                src.AsReadOnlySpan<float>().CopyTo(dst.AsSpan<float>());
                Destinations.Add(dst);
                return null;
            }
            Type returnType = targetMethod.ReturnType;
            return returnType == typeof(void) || !returnType.IsValueType ? null : Activator.CreateInstance(returnType);
        }
    }

    private static (IBackend Backend, RecordingBackend Recorder) Backend()
    {
        IBackend backend = DispatchProxy.Create<IBackend, RecordingBackend>();
        return (backend, (RecordingBackend)backend);
    }

    private static Hunyuan3DDit Dit() => new(Hunyuan3DConfig.Hunyuan3D2 with { DepthDouble = 0, DepthSingle = 0 });

    [Theory]
    [InlineData(4, 1)]
    [InlineData(1, 4)]
    public void ChangingViewCountReplacesFixedInputsBeforeCopyAndInvalidationReleasesThem(int firstViews, int nextViews)
    {
        (IBackend backend, RecordingBackend recorder) = Backend();
        Hunyuan3DDit dit = Dit();
        using Tensor image = new(new TensorShape(1, 2, 8), DType.F32);
        using Tensor vector = new(new TensorShape(1, 8), DType.F32);
        using Tensor first = new(new TensorShape(1, firstViews * 3, 8), DType.F32);
        using Tensor next = new(new TensorShape(1, nextViews * 3, 8), DType.F32);
        try
        {
            dit.RefreshGraphInputs(backend, image, first, vector);
            Assert.Same(dit, recorder.Owner);
            Tensor[] original = recorder.Destinations.ToArray();
            recorder.Calls.Clear();
            recorder.Destinations.Clear();
            first.AsSpan<float>().Fill(3f);
            dit.RefreshGraphInputs(backend, image, first, vector);
            Assert.DoesNotContain("StepGraphReset", recorder.Calls);
            for (int i = 0; i < original.Length; i++) Assert.Same(original[i], recorder.Destinations[i]);
            Assert.Equal(3f, recorder.Destinations[1].AsReadOnlySpan<float>()[^1]);

            recorder.Calls.Clear();
            recorder.Destinations.Clear();
            next.AsSpan<float>().Fill(7f);
            dit.RefreshGraphInputs(backend, image, next, vector);
            int reset = recorder.Calls.IndexOf("StepGraphReset");
            Assert.True(reset >= 0 && reset < recorder.Calls.IndexOf("CopyInto"));
            Assert.All(original, AssertReleased);
            Assert.Equal(7f, recorder.Destinations[1].AsReadOnlySpan<float>()[^1]);
        }
        finally
        {
            dit.InvalidateStepGraph(backend);
        }
        Assert.Null(recorder.Owner);
        Assert.All(recorder.Destinations, AssertReleased);
    }

    private static void AssertReleased(Tensor tensor)
    {
        Assert.Equal(0L, tensor.OwnedHostBytes);
        Assert.Throws<ObjectDisposedException>(() => { _ = tensor.AsReadOnlySpan<float>(); });
    }

    [Fact]
    public void InvalidatingDropsTheGraphTheDitOwns()
    {
        (IBackend backend, RecordingBackend recorder) = Backend();
        Hunyuan3DDit dit = Dit();
        recorder.Owner = dit;

        dit.InvalidateStepGraph(backend);

        Assert.Contains("StepGraphReset", recorder.Calls);
        Assert.Null(recorder.Owner);
    }

    [Fact]
    public void AGraphAnotherOwnerCapturedIsLeftAlone()
    {
        (IBackend backend, RecordingBackend recorder) = Backend();
        object other = new();
        recorder.Owner = other;

        Dit().InvalidateStepGraph(backend);

        Assert.DoesNotContain("StepGraphReset", recorder.Calls);
        Assert.Same(other, recorder.Owner);
    }
}

using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

[Collection(GlobalKnobStore.Name)]
public sealed class LoxiChunkSamplerTests
{
    [Fact]
    public void FirstAndLaterChunksPreserveConditioningAndAdvanceTheSameNoiseStream()
    {
        using CpuBackend backend = new();
        using Tensor reference = Filled(1, -42);
        using Tensor first = Filled(2, 11);
        using Tensor later = Filled(1, 33);
        for (int c = 0; c < 16; c++)
            first.AsSpan<float>().Slice(c * 8 + 4, 4).Fill(22);

        int draws = 0;
        int calls = 0;
        float[] times = [1000f, 937.5f, 833.3333f, 625f];
        float[] generated = [1f, 1.921875f, 2.7421875f, 3.2939453125f, 6f, 6.921875f, 7.7421875f, 8.2939453125f];
        float[] second = [1f, 1.859375f, 2.5755208f, 2.9189453125f];

        void Draw(Tensor target, CancellationToken _) => target.AsSpan<float>().Fill(++draws);

        Tensor Predict(Tensor input, int step, float time, bool high)
        {
            Assert.Equal(calls % 4, step);
            Assert.Equal(times[step], time);
            Assert.Equal(step < 2, high);
            bool initial = calls < 4;
            int slots = initial ? 5 : 2;
            Assert.Equal(new TensorShape([1, 16, slots, 2, 2]), input.Shape);
            float[] expected = initial ? [-42, generated[calls], second[step], 11, 22] : [generated[calls], 33];
            for (int i = 0; i < input.ElementCount; i++)
                Assert.Equal(expected[i / 4 % slots], input.AsReadOnlySpan<float>()[i]);

            Tensor result = Filled(slots, float.NaN);
            for (int c = 0; c < 16; c++)
            {
                int index = (c * slots + (initial ? 1 : 0)) * 4;
                result.AsSpan<float>().Slice(index, 4).Fill(0.25f * (step + 1));
                if (initial)
                    result.AsSpan<float>().Slice(index + 4, 4).Fill(1 + 0.25f * (step + 1));
            }
            calls++;
            return result;
        }

        Tensor High(Tensor x, int i, float t, CancellationToken _) => Predict(x, i, t, true);
        Tensor Low(Tensor x, int i, float t, CancellationToken _) => Predict(x, i, t, false);

        using TensorFaultProbe probe = new();
        using Tensor a = LoxiChunkSampler.Sample(backend, 0, reference, first, Draw, High, Low);
        using Tensor b = LoxiChunkSampler.Sample(backend, 2, null, later, Draw, High, Low);
        Assert.Equal(8, calls);
        Assert.Equal(10, draws);
        Assert.Equal(first.Shape, a.Shape);
        Assert.Equal(later.Shape, b.Shape);
        for (int i = 0; i < a.ElementCount; i++)
            Assert.Equal(i % 8 < 4 ? 2.6689453125f : 1.6689453125f, a.AsReadOnlySpan<float>()[i]);
        Assert.All(b.AsReadOnlySpan<float>().ToArray(), x => Assert.Equal(7.6689453125f, x));
        Assert.Empty(probe.Leaks(a, b));
    }

    [Fact]
    public void CancellationStopsAtEachCallbackAndReleasesEveryIntermediate()
    {
        using CpuBackend backend = new();
        using Tensor driving = Filled(1, 10);
        for (int stop = 0; stop <= 9; stop++)
        {
            using TensorFaultProbe probe = new();
            using CancellationTokenSource source = new();
            int calls = 0;
            if (stop == 0)
                source.Cancel();

            void Draw(Tensor tensor, CancellationToken cancel)
            {
                Assert.Equal(source.Token, cancel);
                tensor.AsSpan<float>().Fill(1);
                if (++calls == stop)
                    source.Cancel();
            }

            Tensor Predict(Tensor input, int step, float time, CancellationToken cancel)
            {
                Assert.Equal(source.Token, cancel);
                if (++calls == stop)
                    source.Cancel();
                return Filled(2, 2);
            }

            Assert.Throws<OperationCanceledException>(() =>
                LoxiChunkSampler.Sample(backend, 2, null, driving, Draw, Predict, Predict, source.Token));
            Assert.Equal(stop, calls);
            Assert.Empty(probe.Leaks());
        }
    }

    [Fact]
    public void InvalidChunkLayoutsFailBeforeConsumingNoise()
    {
        using CpuBackend backend = new();
        using Tensor frame = Filled(1, 1);
        using Tensor pair = Filled(2, 2);
        using Tensor odd = new(new TensorShape([1, 16, 1, 2, 3]), DType.F32);
        using Tensor half = new(frame.Shape, DType.F16);
        using Tensor unbatched = new(new TensorShape(16, 1, 2, 2), DType.F32);
        using Tensor wrongGrid = new(new TensorShape([1, 16, 1, 2, 4]), DType.F32);

        void Run(int start, Tensor? reference, Tensor driving) =>
            LoxiChunkSampler.Sample(backend, start, reference, driving, (_, _) => throw new InvalidOperationException(),
                (_, _, _, _) => throw new InvalidOperationException(), (_, _, _, _) => throw new InvalidOperationException());

        Assert.Throws<ArgumentOutOfRangeException>(() => Run(1, null, frame));
        Assert.Throws<ArgumentOutOfRangeException>(() => Run(-1, null, frame));
        Assert.Throws<ArgumentException>(() => Run(0, null, pair));
        Assert.Throws<ArgumentException>(() => Run(0, half, pair));
        Assert.Throws<ArgumentException>(() => Run(0, wrongGrid, pair));
        Assert.Throws<ArgumentException>(() => Run(0, frame, frame));
        Assert.Throws<ArgumentException>(() => Run(2, frame, frame));
        Assert.Throws<ArgumentException>(() => Run(2, null, pair));
        Assert.Throws<ArgumentException>(() => Run(2, null, half));
        Assert.Throws<ArgumentException>(() => Run(2, null, odd));
        Assert.Throws<ArgumentException>(() => Run(2, null, unbatched));
    }

    [Fact]
    public void BadExpertOutputsCannotConsumeAnotherDrawOrLeakStorage()
    {
        using CpuBackend backend = new();
        using Tensor driving = Filled(1, 3);
        using TensorFaultProbe probe = new();
        int draws = 0;

        void Run(Func<Tensor, int, float, CancellationToken, Tensor> expert) =>
            LoxiChunkSampler.Sample(backend, 3, null, driving, (x, _) => x.AsSpan<float>().Fill(++draws), expert, expert);

        Assert.Throws<ArgumentException>(() => Run((_, _, _, _) => Filled(1, 1)));
        Assert.Throws<ArgumentException>(() => Run((x, _, _, _) => new Tensor(x.Shape, DType.F16)));
        Assert.Throws<InvalidOperationException>(() => Run((x, _, _, _) => x));
        Assert.Throws<InvalidOperationException>(() => Run((_, _, _, _) => throw new InvalidOperationException()));
        Assert.Equal(4, draws);
        Assert.Empty(probe.Leaks());
    }

    private static Tensor Filled(int frames, float value)
    {
        Tensor tensor = new(new TensorShape([1, 16, frames, 2, 2]), DType.F32);
        tensor.AsSpan<float>().Fill(value);
        return tensor;
    }
}

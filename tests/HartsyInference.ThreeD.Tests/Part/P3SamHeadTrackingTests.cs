using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Hunyuan3D.Part;
using HartsyInference.ThreeD.Models.Utonia;
using HartsyInference.ThreeD.Tests.Models.Hunyuan3D;

namespace HartsyInference.ThreeD.Tests.Part;

[Collection(nameof(Hunyuan3DHostCounters))]
public sealed class P3SamHeadTrackingTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void CpuHeadReportsMatchNativeStorageAndEndAfterDisposal(int cancelAfter)
    {
        UtoniaConfig config = P3SamFeaturesTests.TinyNoRope();
        Dictionary<string, Tensor> state = P3SamFeaturesTests.TinyState(config, config.EncChannels.Sum());
        foreach ((string key, Tensor value) in P3SamHeadsTests.Weights(4, featureDim: 8))
            state.Add(key, value);
        try
        {
            using CpuBackend backend = new();
            using P3SamFeatures features = new(backend, state, config);
            using P3SamHeads heads = new(state);
            using CancellationTokenSource stop = new();
            List<(long Reported, long Live)> samples = [];
            long before = 0;
            P3SamAutoMask segmenter = new(backend, features, heads)
            {
                StageLog = stage =>
                {
                    if (stage.StartsWith("sonata features", StringComparison.Ordinal))
                    {
                        GC.Collect();
                        GC.WaitForPendingFinalizers();
                        before = NativeBuffer.LiveBytes;
                    }
                    if (stage.StartsWith("masks for", StringComparison.Ordinal))
                        Assert.Equal(0L, samples[^1].Reported);
                },
                CpuHeadBytes = bytes =>
                {
                    samples.Add((bytes, NativeBuffer.LiveBytes - before));
                    if (samples.Count == cancelAfter)
                        stop.Cancel();
                },
            };
            float[] vertices = [0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 2, 3, 0, 5, 5, 0];
            int[] faces = [0, 1, 2, 3, 4, 5];
            P3SamAutoMask.Options options = new() { PointCount = 300, PromptCount = 8, Seed = 5 };
            if (cancelAfter == 0)
                segmenter.Run(vertices, faces, options, stop.Token);
            else
                Assert.Throws<OperationCanceledException>(() => segmenter.Run(vertices, faces, options, stop.Token));

            Assert.Equal(cancelAfter == 1 ? 2 : 3, samples.Count);
            Assert.True(samples[0].Reported > 0);
            if (cancelAfter != 1)
                Assert.True(samples[1].Reported > samples[0].Reported);
            Assert.Equal((0L, 0L), samples[^1]);
            Assert.All(samples, sample => Assert.Equal(sample.Live, sample.Reported));
        }
        finally
        {
            foreach (Tensor tensor in state.Values)
                tensor.Dispose();
        }
    }
}

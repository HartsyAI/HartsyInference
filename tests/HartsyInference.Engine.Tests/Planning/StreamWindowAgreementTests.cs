using System.Reflection;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.StreamWindows;

/// <summary>The planner's stream floor and the streaming scope's window reserve the same bytes for the same denoiser, so a plan cannot
/// promise a window the placement does not leave room for.</summary>
public sealed class StreamWindowAgreementTests
{
    private const long BlockBytes = 100L << 20;
    private const long SharedBytes = 50L << 20;
    private const int BlockCount = 10;

    [Fact]
    public void ThePlannedStreamFloorReservesTheSameWindowAsTheStreamingScope()
    {
        List<SafeTensorDescriptor> descriptors = [];
        for (int b = 0; b < BlockCount; b++)
        {
            descriptors.Add(Descriptor($"model.diffusion_model.blocks.{b}.attn.weight", BlockBytes));
        }
        descriptors.Add(Descriptor("model.diffusion_model.norm.weight", SharedBytes));

        CheckpointWeightInventory inventory = CheckpointWeightInventory.FromDescriptors(descriptors);
        long floor = inventory.DenoiserStreamFloorBytes(_ => true, CheckpointMemoryProfile.StreamWindowBlocks);

        IStreamableDenoiser denoiser = DispatchProxy.Create<IStreamableDenoiser, FakeDenoiser>();
        ((FakeDenoiser)(object)denoiser).BlockCount = BlockCount;
        ((FakeDenoiser)(object)denoiser).BlockBytes = BlockBytes;
        long window = StreamingWindow.Bytes(denoiser, BlockStreamingOptions.DefaultPrefetchAhead);

        Assert.Equal(BlockCount, inventory.DenoiserBlockCount);
        Assert.Equal(SharedBytes + window, floor);
    }

    private static SafeTensorDescriptor Descriptor(string name, long bytes) => new()
    {
        Name = name,
        DType = DType.BF16,
        Shape = new TensorShape(bytes / 2 / 1024, 1024),
        DataOffset = 0,
        ByteLength = bytes,
    };

    public class FakeDenoiser : DispatchProxy
    {
        public int BlockCount { get; set; }
        public long BlockBytes { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_BlockCount":
                    return BlockCount;
                case "GetBlock":
                    IStreamingBlock block = DispatchProxy.Create<IStreamingBlock, FakeBlock>();
                    ((FakeBlock)(object)block).Bytes = BlockBytes;
                    return block;
                default:
                    return null;
            }
        }
    }

    public class FakeBlock : DispatchProxy
    {
        public long Bytes { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) =>
            targetMethod?.Name == "get_EstimatedWeightBytes" ? Bytes : null;
    }
}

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

    /// <summary>A Flux-style denoiser: double blocks twice the size of the single blocks. The window is sized at the widest block in the
    /// streaming scope, so the planned floor has to be too; sized at the average block it would promise less than the loop holds.</summary>
    [Fact]
    public void WithUnevenBlocksThePlannedStreamFloorReservesTheWidestBlocksLikeTheStreamingScope()
    {
        const int doubleBlocks = 3, singleBlocks = 7;
        List<SafeTensorDescriptor> descriptors = [];
        for (int b = 0; b < doubleBlocks; b++)
        {
            descriptors.Add(Descriptor($"model.diffusion_model.double_blocks.{b}.img_attn.qkv.weight", BlockBytes));
            descriptors.Add(Descriptor($"model.diffusion_model.double_blocks.{b}.txt_attn.qkv.weight", BlockBytes));
        }
        for (int b = 0; b < singleBlocks; b++)
        {
            descriptors.Add(Descriptor($"model.diffusion_model.single_blocks.{b}.linear1.weight", BlockBytes));
        }
        descriptors.Add(Descriptor("model.diffusion_model.norm.weight", SharedBytes));

        CheckpointWeightInventory inventory = CheckpointWeightInventory.FromDescriptors(descriptors);
        long floor = inventory.DenoiserStreamFloorBytes(_ => true, CheckpointMemoryProfile.StreamWindowBlocks);

        IStreamableDenoiser denoiser = DispatchProxy.Create<IStreamableDenoiser, FakeDenoiser>();
        ((FakeDenoiser)(object)denoiser).BlockCount = doubleBlocks + singleBlocks;
        ((FakeDenoiser)(object)denoiser).BlockBytes = BlockBytes;
        ((FakeDenoiser)(object)denoiser).WideBlocks = doubleBlocks;
        long window = StreamingWindow.Bytes(denoiser, BlockStreamingOptions.DefaultPrefetchAhead);

        Assert.Equal(doubleBlocks + singleBlocks, inventory.DenoiserBlockCount);
        Assert.Equal(2 * BlockBytes, inventory.DenoiserWidestBlockBytes);
        Assert.Equal(CheckpointMemoryProfile.StreamWindowBlocks * 2 * BlockBytes, window);
        Assert.Equal(SharedBytes + window, floor);
    }

    /// <summary>A window wider than the blocks there are never plans more than the whole denoiser resident.</summary>
    [Fact]
    public void ThePlannedStreamFloorNeverExceedsTheResidentDenoiser()
    {
        List<SafeTensorDescriptor> descriptors =
        [
            Descriptor("model.diffusion_model.double_blocks.0.img_attn.qkv.weight", 4 * BlockBytes),
            Descriptor("model.diffusion_model.single_blocks.0.linear1.weight", BlockBytes),
            Descriptor("model.diffusion_model.single_blocks.1.linear1.weight", BlockBytes),
            Descriptor("model.diffusion_model.norm.weight", SharedBytes),
        ];

        CheckpointWeightInventory inventory = CheckpointWeightInventory.FromDescriptors(descriptors);

        Assert.Equal(inventory.ResidentBytes(MemoryComponent.Denoiser, _ => true),
            inventory.DenoiserStreamFloorBytes(_ => true, CheckpointMemoryProfile.StreamWindowBlocks));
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

        /// <summary>The leading blocks that are twice <see cref="BlockBytes"/>.</summary>
        public int WideBlocks { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_BlockCount":
                    return BlockCount;
                case "GetBlock":
                    IStreamingBlock block = DispatchProxy.Create<IStreamingBlock, FakeBlock>();
                    ((FakeBlock)(object)block).Bytes = (int)args![0]! < WideBlocks ? 2 * BlockBytes : BlockBytes;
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

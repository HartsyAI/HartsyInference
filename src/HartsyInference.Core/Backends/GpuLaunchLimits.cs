namespace HartsyInference.Core.Backends;

/// <summary>What a GPU's launch geometry depends on for frameworks that size a grid by the card: the number of streaming multiprocessors and the threads each can hold.
/// PyTorch's CUDA random generators lay a large tensor out by these two numbers, so a reproduction of one needs them (see <c>TorchCudaNoise</c>).</summary>
/// <param name="MultiprocessorCount">Streaming multiprocessors on the device (<c>multi_processor_count</c> in torch).</param>
/// <param name="MaxThreadsPerMultiprocessor">Resident threads per multiprocessor (<c>max_threads_per_multi_processor</c> in torch).</param>
public readonly record struct GpuLaunchLimits(int MultiprocessorCount, int MaxThreadsPerMultiprocessor);

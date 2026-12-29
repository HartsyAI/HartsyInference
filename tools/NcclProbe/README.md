# Direct NCCL check

Use an isolated Linux x64 worker with two CUDA devices. Prefer NVLink peers for the direct case.
The worker needs Python 3, nvidia-smi, libcuda.so.1, libnccl.so.2 (NCCL 2.18.3 or newer), cuBLAS and cuBLASLt.
The script appends NVIDIA wheel library directories on Python's path to each child's loader search path.
The release below includes .NET 10, PTX and synthetic tests. No model downloads or CUDA compiler are needed.

From the repository root, publish and transfer the output directory to the worker.

```sh
dotnet publish tools/NcclProbe/NcclProbe.csproj -c Release -r linux-x64 --self-contained true -o artifacts/nccl-linux
```

In the extracted directory on the worker, run the following.

```sh
chmod +x NcclProbe
python3 -u check.py --mode both
```

`--mode direct` (default) requires NCCL P2P channels in both directions. The `shm` control disables
P2P in child processes only and requires shared memory. `both` runs both checks and fails if either fails.
Missing channel evidence, mixed links and Hartsy host staging all fail. Choose visible devices before launch
and keep the same ordinals for every case. Each child has a 45-second limit, adjustable with `--timeout`.
For a cold start, allow `--timeout 90`. On larger hosts, select a pair with `CUDA_VISIBLE_DEVICES` and
match the logged CUDA bus IDs to the `nvidia-smi` topology. Only visible ordinals 0 and 1 participate.

Use `--case native` for two independent blocking AllReduce processes with ordinary driver allocations.
Each reduces 1 and 16 floats. The first uses separate source and destination buffers like Hartsy and
checks the source stays unchanged. The second reduces in place. Logs identify the last operation
entered, including group submission, per-rank stream synchronization and readback.
The `collectives` case runs the existing Hartsy gather, reduction and variable-length all-to-all assertions.
The `kimi` case checks synthetic sharded BF16 and MXFP4 inference against CPU logits within 0.001.
For each transport, the default runs both native processes and Hartsy collectives even if one fails.
It runs Kimi only after all three pass. With `--mode both`, at most eight child processes run sequentially.

If both native and managed P2P fail while shared memory succeeds, investigate that host's peer route
and NCCL installation. If native passes and managed fails, compare stream, allocator and grouped submission
behavior. A working software stack on one pair says nothing about other PCIe topologies.
The native control uses different buffer allocation and initialization. Its result alone cannot identify a root cause.

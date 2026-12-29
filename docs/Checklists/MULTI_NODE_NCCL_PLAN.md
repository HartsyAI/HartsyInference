# Multi-node NCCL

Bootstrap exists. End-to-end generation across processes remains open. Single-node `NcclComm`
uses `ncclCommInitAll`. Multi-node uses one process per rank, with no host fallback.

## Contract

Launchers map rank, world size, master address and port, job token and timeout into
`DistributedRendezvousOptions`. Set NCCL transport variables in the launcher. Use a private
fabric only. The rendezvous uses plaintext TCP and the ID grants communicator membership.

`UniqueIdRendezvous` in Core expects a little-endian 48-byte hello with `HRV1`, version,
rank, world size and SHA-256 of the job token. Rank 0 checks every field, compares digests in
constant time and rejects duplicates. It drops stalled or invalid peers. Clients retry with
backoff. Once all ranks join, rank 0 sends status, length and the 128-byte NCCL ID.
On timeout it names missing ranks.

`NcclRankComm.JoinAsync` calls `ncclCommInitRank` on the local CUDA backend. The
`IRankCollective` operations are `AllReduceSum` and `AllGather`.

## Verification

```bash
dotnet test tests/HartsyInference.Core.Tests --filter "FullyQualifiedName~UniqueIdRendezvousTests"
# Linux, two idle CUDA devices and libnccl
dotnet test tests/HartsyInference.Cuda.Tests --filter "FullyQualifiedName~NcclRankCommTests" \
  --logger "console;verbosity=detailed"
```

Require all seven loopback tests and bit-exact collective results with two threads in one
process. Check for guards and skips. Acceptance requires identical tokens on two real nodes
and a single device. The [rental runner](DSV41_RENTAL_RUNBOOK.md) is absent.

## Remaining work

- Choose launcher, fabric, throughput target and first model. Build a multi-process comparison.
- Load local weight slices and drive only that rank in `TensorParallelTransformer`, reducing
  at both layer boundaries. Add expert all-to-all and pipeline send/receive.
- Bound joins and poll `ncclCommGetAsyncError` with abort on timeout. A rank dying after
  rendezvous can hang all peers.

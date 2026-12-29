# Cloud GPU runs

Use the [benchmark guide](README.md). For model-specific stages see [ERNIE](../docs/Checklists/ERNIE55_POD_RUNBOOK.md)
and [Qwen4](../docs/Checklists/QWEN4_POD_RUNBOOK.md). The old generic `tests/blackwell-run.sh` was removed in `e9474bb06`.

1. Agree on hardware, workload, artifact destination, budget, stop time and authorization. Recheck availability and price.
2. Pin commits, reference dependencies and model hashes. Record driver, compiler, .NET, device topology, power and clock limits.
   Check the emitted PTX ISA against the installed driver (ISA 9.0 needs 580+). Keep emitted headers intact.
3. Build Release and isolate reference dependencies. Stage approved assets. Keep credentials out of logs.
4. Smoke test, check skips, then run each matched workload serially on a quiet GPU. Record contention and thermal limits.
5. Check shape, dtype, execution path, output quality and raw rows. Keep failed attempts and label missing runs unvalidated.
6. Copy artifacts to durable storage and verify hashes before termination. Record date and source on the [scoreboard](scoreboards/).
7. Terminate rented compute, confirm in the provider console and check continuing storage charges.

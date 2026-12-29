# Audit

<review>

Trace one input from Engine to backend and back, including partial construction, cancellation and disposal.
Check package boundaries, path and resource limits, shapes, dtypes, borrowed storage, GPU callbacks and stream order.
Inspect native status handling, SIMD tails, allocations and transfers. Measure performance findings.

For numerical errors, replay identical saved inputs and find the first divergent layer.
INF can suggest F16 overflow and finite garbage can suggest a layout error. Test the hypothesis.

Report each finding with location, trigger, impact, evidence and uncertainty. Separate confirmed bugs from
hypotheses and missing tests. When asked to fix a bug, isolate the cause, preserve tolerances and add regression coverage.

</review>

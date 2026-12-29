# Engine and consumer changes

<feature>

Extend Engine first. Preserve published signatures with options or overloads. Coordinate intentional breaks
with packaging and extension releases. Follow [video planning](ENGINE_PATTERNS.md#video-planning-contract)
for checkpoint identity.

Keep HTTP and SSE in API. Share Engine handlers between native and compatibility endpoints. Preserve bounded
default and long-running queues. Trace shape, dtype, device, ownership and cancellation through cleanup.

Build the CLI and exercise the affected service and endpoints. Check completion, cancellation, faults and
partial setup separately. An ordinary request failure must leave the host running.

</feature>

# Deploying HartsyInference.API

Use external supervision for native faults that terminate the process. Set `ASPNETCORE_URLS` and
[server options](../src/HartsyInference.API/HartsyInferenceServerOptions.cs) via `HartsyInference__<Field>`.

## systemd

Adjust `WorkingDirectory` and `ExecStart` for the published app. When overriding `ExecStart` in a drop-in, clear
its old value first. Review [restart limits](systemd/hartsyinference-server.service) before enabling.

```bash
sudo cp deploy/systemd/hartsyinference-server.service /etc/systemd/system/
sudo systemctl edit hartsyinference-server
sudo systemctl daemon-reload
sudo systemctl enable --now hartsyinference-server
```

## Restart wrapper

Without systemd use [the wrapper](run-with-restart.sh). Controls are `HARTSY_RESTART_DELAY_SECS`,
`HARTSY_CRASH_WINDOW_SECS` and `HARTSY_MAX_CRASHES_IN_WINDOW`.

```bash
./deploy/run-with-restart.sh /path/to/HartsyInference.API.dll
```

## Health checks

[Probe behavior](../src/HartsyInference.API/Endpoints/HealthEndpoints.cs) depends on scope.

- `/health` returns 200 while the process responds.
- `/ready` resolves the backend description. Errors return 503.
- `/ready?model=<id>` returns 200 for a ready text deployment matching the exact deployment ID or model name.
  Otherwise it returns 503, including `not_deployed`. Aliases and alternative paths do not match.
- `/version` reports assembly version, backend selector and description.

A ready response does not exercise generation. The phone gateway lives in [HartsyPhone](https://github.com/HartsyAI/HartsyPhone).

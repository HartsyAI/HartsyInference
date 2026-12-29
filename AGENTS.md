# HartsyInference

<scope>

Pure C# inference. Engine owns model resolution, loading, caching, placement and generation.
Extend its service contract for CLI, HTTP and SwarmUI. Check `IBackend` and shared helpers before adding code.
Read the source before making claims. Implement change requests and check the result.

</scope>

<workflow>

- Work only in your own `.claude/worktrees/<name>` from fresh `origin/main`. Follow
  [shipping](docs/Agents/AGENTS.md#shipping-a-change) from early draft PR through post-merge cleanup.
  Sole author `kalebbroo`. No co-author, session or tool credits.
- Run local edits and checks directly. Get confirmation for hard-to-reverse or externally visible actions.
  This includes posting to PRs or services, force pushes, discarding others' work, deleting unrelated branches
  or worktrees, and restarting shared GPU or Swarm state.
- Remove scratch files. Report the result, checks and limitations briefly. End long answers and research with a TL;DR.

</workflow>

<reading>

Use [code style](docs/CODE_STYLE.md) for changes and the [task router](docs/Agents/AGENTS.md#task-routing)
for specialist rules. Load only matching sections. Search [troubleshooting](docs/Checklists/TROUBLESHOOTING.md)
before debugging errors, output or speed. Check [parity evidence](docs/Checklists/PARITY_VERIFICATION.md)
before claiming verification. See the [docs map](docs/README.md) for other topics and
[maintenance](docs/README.md#maintenance) for agent edits.

</reading>

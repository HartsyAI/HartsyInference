# Documentation map

Search by model, operation or error first. Open the matching section.
`git grep -il -e Qwen4 -- docs/Checklists docs/Research` searches notes as well as status.
Examples use `hartsy` for the CLI. From a checkout, replace it with
`dotnet run -c Release -f net10.0 --project src/HartsyInference.Cli --`.

| Question | Start here |
|---|---|
| How do I make a change? | [Task router and PR rules](Agents/AGENTS.md) · [Code style and tests](CODE_STYLE.md) |
| Can I run this model? | [Catalog](SUPPORTED_MODELS.md) · [Modality status and gaps](Checklists/MODEL_STATUS.md) · [Vulkan runs](Checklists/VULKAN_STATUS.md) |
| What passed? | [Numerical evidence](Checklists/PARITY_VERIFICATION.md) · [Verification tools](VERIFICATION.md) · [Benchmarks](../benchmarks/README.md) |
| What failed? | [Troubleshooting](Checklists/TROUBLESHOOTING.md) |
| How do I integrate or configure the engine? | [Host](HOST_INTEGRATION.md) · [Settings](SETTINGS.md) · [Multi-GPU](MULTI_GPU.md) |
| What are the backend contracts? | [Layout](BACKEND_OPS.md) · [Attention](ATTENTION_CONTRACT.md) · [Coverage](ATTENTION_SUPPORT.md) · [Adapters](ATTENTION_COMPATIBILITY.md) |
| How does LLM execution work? | [MoE](MOE_ARCHITECTURE.md) · [Packing](MOE_PACK.md) · [Cache](EXPERT_CACHE.md) · [Placement](HETEROGENEOUS_EXECUTION.md) · [Speculation](SPECULATIVE_DECODING.md) · [MOSS-VL](MOSS_VL_ARCHITECTURE.md) |
| What's open? | [Roadmap](Checklists/ROADMAP.md) · [Comfy-Org](Checklists/COMFY_ORG_ROLLOUT.md) · [Vulkan MoE](VULKAN_MOE_PLAN.md) |
| Where are upstream pins, formats and runbooks? | [Research by model](Research/) · [Checklists and GPU runbooks](Checklists/) · [3D hosting](../tools/WeightsMirror/README.md) |

## Maintenance

- Keep each fact in one place. Preserve constraints, source revisions, licence limits, format traps,
  reference disagreements and open questions. Retire completed plans and duplicate walkthroughs.
  A research date identifies a snapshot. Check code for current behaviour.
- Link verdicts to evidence with checkpoint, backend, reference, metric, tolerance, date and limits.
  Distinguish synthetic checks, component parity, real output, consumer runs and full parity.
  Compare absolute measurements to external baselines. Label estimates.
- For agent files and skills, state the outcome, relevant constraints and checks. Keep universal rules
  at the root. Use short task triggers, positive instructions and named XML sections where they clarify scope.
  See [GPT Astra](https://developers.openai.com/blog/rethinking-skills-and-prompts-for-gpt-6-astra)
  and [Claude](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices).

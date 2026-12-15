# Tool additions

A host can give an agent more tools while its run is going on. A successful
`ToolExecuteResult` may carry `toolAdditions`, a list of `LCTool` definitions:

```ts
batch.resolve([
  {
    toolCallId: call.id,
    status: 'success',
    content: 'Connected. New tools: search, fetch.',
    toolAdditions: [searchDefinition, fetchDefinition],
  },
]);
```

The model sees them at the agent's next model call. Use this when a call makes
tools available that could not be listed when the run was built.

- **What can be added.** Schema-only definitions, the same as `toolDefinitions`.
  The host runs them through `ON_TOOL_EXECUTE`, so it must be able to resolve
  each added name. Only event-driven agents accept additions. The local tool
  allowlist applies to them as it does to configured tools.
- **What cannot change.** The tools the agent already has. An addition whose name
  is in use is skipped, so returning the same list twice is harmless. An error
  result adds nothing.
- **Order.** Additions go after every tool the agent already had, in the order
  the host returned them, and behind the prompt cache marker. The tools the
  provider has cached stay an exact prefix of the new list. System prompt and
  messages come after the tools, so providers that cache in that order write them
  again once.
- **Deferred and code-only tools.** `defer_loading` and `allowed_callers` work as
  they do for configured definitions: a deferred addition stays hidden until tool
  search finds it. Add a tool-search definition too if the agent has none.
- **Scope.** Only the agent whose call returned them gets them. Handoff targets,
  parallel agents, the parent and subagents keep their own lists. If control
  returns to the agent during the run, it still has its additions.
- **Lifetime.** They last until the run ends. A result that arrives after its run
  was stopped adds nothing to the next one. Resuming a paused run on the same
  `Run` keeps them. They are not checkpointed: a run rebuilt elsewhere has the
  definitions its host passes in, so a stored list cannot bring back access that
  has since been removed.
- **Host tool bindings.** `createHostToolBindings` fixes its callable tools when
  it is created, so it drops additions.
- **Protected results.** A tool selected by `toolResultProtection` cannot return
  additions, as with artifacts. Their text would reach the model uninspected, so
  the batch fails as unsupported.

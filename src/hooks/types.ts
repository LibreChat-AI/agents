// src/hooks/types.ts
import type { BaseMessage } from '@langchain/core/messages';
import type { SubagentExecutionContext } from '@/types/graph';
import type { InjectedMessage } from '@/types/tools';

/**
 * Closed set of hook lifecycle events supported by the hooks system.
 *
 * These mirror the subset of Claude Code's event surface that makes sense
 * for a library context (no filesystem/CLI-specific events). See
 * `docs/hooks-design-report.md` §3.2 for the mapping to existing
 * `@librechat/agents` emission points.
 */
export const HOOK_EVENTS = [
  'RunStart',
  'UserPromptSubmit',
  'PreToolUse',
  'PostToolUse',
  'PostToolUseFailure',
  'PostToolBatch',
  'PreemptBoundary',
  'PermissionDenied',
  'SubagentStart',
  'SubagentStop',
  'Stop',
  'StopFinalize',
  'StopFailure',
  'PreCompact',
  'PostCompact',
] as const;

/**
 * Host-owned generation identity, stable across every resume and rebuilt Run.
 * A new generation must use a new scope, even when it reuses a thread or response
 * id. Explicit scoping keeps LangGraph task namespaces out of approval owners;
 * the executing agent id remains part of the owner and cannot change on resume.
 */
export const TOOL_APPROVAL_EXECUTION_SCOPE_CONFIG_KEY =
  '__librechat_tool_approval_execution_scope';

export type HookEvent = (typeof HOOK_EVENTS)[number];

/** Tool-gating decision; executeHooks folds with `deny > ask > allow` precedence. */
export type ToolDecision = 'allow' | 'deny' | 'ask';

/** Stop-loop decision; `block` means "do not stop, run another turn". Any `block` wins. */
export type StopDecision = 'continue' | 'block';

/**
 * Fields shared by every `HookInput`. Discriminated by `hook_event_name`.
 *
 * - `runId` identifies the current agent run and is always present.
 * - `threadId` identifies the conversation thread when the host has one.
 * - `agentId` is only set when the hook fires inside a subagent scope.
 * - `executingAgentId` identifies the agent that owns the node emitting the hook,
 *   whenever the graph knows it — including top-level agents in a multi-agent
 *   graph (where `agentId` is intentionally undefined). Use this to attribute a
 *   hook to a specific agent regardless of subagent scope.
 */
export interface BaseHookInput {
  /** SDK-owned child lineage, including distinct identities for concurrent self-spawns. */
  executionContext?: SubagentExecutionContext;
  runId: string;
  threadId?: string;
  agentId?: string;
  executingAgentId?: string;
}

export interface RunStartHookInput extends BaseHookInput {
  hook_event_name: 'RunStart';
  messages: BaseMessage[];
}

export interface UserPromptSubmitHookInput extends BaseHookInput {
  hook_event_name: 'UserPromptSubmit';
  prompt: string;
  attachments?: BaseMessage[];
}

/**
 * Fires before a tool is invoked. Hook may return `deny`/`ask`/`allow` and/or
 * an `updatedInput` that replaces the tool arguments before invocation.
 *
 * `toolInput` is intentionally typed as `Record<string, unknown>` because the
 * SDK is tool-agnostic — concrete tool argument shapes are only known at the
 * call site and are narrowed by the host. This is the one escape hatch in
 * the hook type system.
 */
export interface PreToolUseHookInput extends BaseHookInput {
  hook_event_name: 'PreToolUse';
  toolName: string;
  toolInput: Record<string, unknown>;
  toolUseId: string;
  stepId?: string;
  /**
   * Number of times this tool has been invoked in prior batches within the
   * current run. Within a single batch of parallel calls, all calls to the
   * same tool share the same turn value — per-call discrimination within a
   * batch is not supported in v1.
   */
  turn?: number;
}

export interface PostToolUseHookInput extends BaseHookInput {
  hook_event_name: 'PostToolUse';
  toolName: string;
  toolInput: Record<string, unknown>;
  toolOutput: unknown;
  toolUseId: string;
  stepId?: string;
  turn?: number;
}

export interface PostToolUseFailureHookInput extends BaseHookInput {
  hook_event_name: 'PostToolUseFailure';
  toolName: string;
  toolInput: Record<string, unknown>;
  toolUseId: string;
  error: string;
  stepId?: string;
  turn?: number;
}

/**
 * Per-tool result snapshot included in a `PostToolBatch` event. Mirrors
 * the data PostToolUse / PostToolUseFailure get individually, but the
 * batch view lets a single hook see the whole set so it can inject one
 * consolidated convention/audit message rather than N per-tool ones.
 */
export interface PostToolBatchEntry {
  toolName: string;
  toolInput: Record<string, unknown>;
  toolUseId: string;
  stepId?: string;
  turn?: number;
  /**
   * `'respond'` when the user answered this call's approval card with a
   * comment instead of approving: the tool was NOT executed and
   * `toolOutput` is the user's supplied text, not a tool result. Batch
   * observers must not report such an entry as a completed action.
   */
  approvalDecision?: 'respond';
  /** Successful tool output, present only when `status === 'success'`. */
  toolOutput?: unknown;
  /** Error message, present only when `status === 'error'`. */
  error?: string;
  status: 'success' | 'error';
}

/**
 * Fires once after every tool call in a single batch finishes (including
 * any that were rejected via HITL). Lets a hook react to the batch as a
 * whole — useful for "inject conventions once for the whole batch", batch
 * audit logging, or coordinating cleanup that depends on knowing the full
 * result set rather than streaming each tool's result independently.
 *
 * Order: fires AFTER all per-tool PostToolUse / PostToolUseFailure hooks
 * for the same batch have completed, BEFORE the next model call. Pass an
 * `additionalContext` to inject context for that next model turn, or
 * `injectedMessages` to inject standalone per-message user speech (e.g.
 * mid-run steering) that must not be consolidated with hook context.
 */
export interface PostToolBatchHookInput extends BaseHookInput {
  hook_event_name: 'PostToolBatch';
  /** All tool calls (and their outcomes) from this batch, in batch order. */
  entries: PostToolBatchEntry[];
}

/**
 * Fires when a cooperative preemption seals the model stream mid-generation
 * — the second injection boundary, and the only one that exists during a
 * long text answer with no tool calls in it.
 *
 * Order: fires after the model stream is sealed and BEFORE the next model
 * call. The `injectedMessages` a hook returns here are appended verbatim and
 * the agent node self-loops. Returning nothing is a valid outcome (the host's
 * queue was cancelled or already drained): the run stops honestly rather than
 * self-looping into an empty turn.
 *
 * The sealed turn is NOT yet observable from graph state when this fires.
 * Dispatch happens inside the agent node, and only the outer graph's reducer
 * writes `StandardGraph.messages` — which cannot run until the node returns.
 * A hook calling `Run.getRunMessages()` here sees the state as of the last
 * completed superstep, so the sealed text is absent. `PostToolBatch` behaves
 * the same way: a tool-boundary hook cannot see the assistant turn that
 * requested the tool. This is a property of the single-node outer graph, not
 * of preemption, and committing first would mean returning from the node and
 * re-entering — precisely what the self-loop exists to avoid.
 *
 * A hook that needs the sealed text should therefore not go looking for it in
 * graph state. Decide from the host's own queue, or read it after the run.
 *
 * Requires `RunConfig.preemption`. This event is deliberately NOT
 * result-altering, so registering it never disables eager tool execution.
 */
export interface PreemptBoundaryHookInput extends BaseHookInput {
  hook_event_name: 'PreemptBoundary';
  /** 1-based index of this seal within the run. */
  sealCount: number;
}

export interface PermissionDeniedHookInput extends BaseHookInput {
  hook_event_name: 'PermissionDenied';
  toolName: string;
  toolInput: Record<string, unknown>;
  toolUseId: string;
  reason: string;
  /**
   * The `state` of the question this call waited for, when it is refused after the
   * answer. Nothing sends that state again, so a host can end what it kept open.
   */
  inputState?: string;
}

export interface SubagentStartHookInput extends BaseHookInput {
  hook_event_name: 'SubagentStart';
  parentAgentId?: string;
  agentId: string;
  agentType: string;
  inputs: BaseMessage[];
}

export interface SubagentStopHookInput extends BaseHookInput {
  hook_event_name: 'SubagentStop';
  agentId: string;
  agentType: string;
  messages: BaseMessage[];
}

export interface StopHookInput extends BaseHookInput {
  hook_event_name: 'Stop';
  messages: BaseMessage[];
  stopReason?: string;
  /** True after this hook has already kept the current Run warm once. */
  stopHookActive: boolean;
  /** Number of terminal continuations already admitted in this Run. */
  continuationCount: number;
  /**
   * Remaining continuations the SDK can honor. A host that durably claims
   * queued work MUST seal admission instead when this reaches zero.
   */
  continuationBudgetRemaining: number;
}

/**
 * Serialized terminal admission phase. Unlike ordinary `Stop` hooks (which
 * execute in parallel), this fires after their outputs have been folded so a
 * durable host can make one final claim-or-seal decision with full knowledge
 * of whether another hook already kept the Run warm.
 */
export interface StopFinalizeHookInput extends BaseHookInput {
  hook_event_name: 'StopFinalize';
  messages: BaseMessage[];
  stopReason?: string;
  stopHookActive: boolean;
  continuationCount: number;
  continuationBudgetRemaining: number;
  /** A regular Stop hook already supplied a valid warm continuation. */
  continuationPlanned: boolean;
  /** A halt reason or Stop output forbids another graph segment. */
  continuationPrevented: boolean;
}

export interface StopFailureHookInput extends BaseHookInput {
  hook_event_name: 'StopFailure';
  error: string;
  lastAssistantMessage?: BaseMessage;
}

export interface PreCompactHookInput extends BaseHookInput {
  hook_event_name: 'PreCompact';
  messagesBeforeCount: number;
  /**
   * What triggered compaction. Matches `SummarizationTrigger.type` from the
   * agent's summarization config. `'default'` means no trigger was
   * configured and compaction fired because messages were pruned;
   * `'manual'` means the host asked for the summary outright and no trigger
   * was evaluated.
   */
  trigger:
    | 'token_ratio'
    | 'remaining_tokens'
    | 'messages_to_refine'
    | 'default'
    | 'manual'
    | (string & {});
}

export interface PostCompactHookInput extends BaseHookInput {
  hook_event_name: 'PostCompact';
  summary: string;
  /**
   * Number of messages remaining after compaction. The summarize node
   * returns a `removeAll` signal that clears all messages from state;
   * the summary itself is injected into the system prompt, not as a
   * message. This is `0` at the point of hook dispatch.
   */
  messagesAfterCount: number;
}

/** Discriminated union of every hook input shape. */
export type HookInput =
  | RunStartHookInput
  | UserPromptSubmitHookInput
  | PreToolUseHookInput
  | PostToolUseHookInput
  | PostToolUseFailureHookInput
  | PostToolBatchHookInput
  | PreemptBoundaryHookInput
  | PermissionDeniedHookInput
  | SubagentStartHookInput
  | SubagentStopHookInput
  | StopHookInput
  | StopFinalizeHookInput
  | StopFailureHookInput
  | PreCompactHookInput
  | PostCompactHookInput;

/** Compile-time map from event name to its input shape. */
export type HookInputByEvent = {
  RunStart: RunStartHookInput;
  UserPromptSubmit: UserPromptSubmitHookInput;
  PreToolUse: PreToolUseHookInput;
  PostToolUse: PostToolUseHookInput;
  PostToolUseFailure: PostToolUseFailureHookInput;
  PostToolBatch: PostToolBatchHookInput;
  PreemptBoundary: PreemptBoundaryHookInput;
  PermissionDenied: PermissionDeniedHookInput;
  SubagentStart: SubagentStartHookInput;
  SubagentStop: SubagentStopHookInput;
  Stop: StopHookInput;
  StopFinalize: StopFinalizeHookInput;
  StopFailure: StopFailureHookInput;
  PreCompact: PreCompactHookInput;
  PostCompact: PostCompactHookInput;
};

/**
 * Fields common to every hook output. Hooks that have nothing to say simply
 * return `{}` (or omit the fields below).
 */
export interface BaseHookOutput {
  /** Context string to inject into the conversation. Accumulated across hooks. */
  additionalContext?: string;
  /**
   * Messages to inject into graph state, one `HumanMessage` per entry
   * (converted via `convertInjectedMessages`, which preserves
   * `role`/`source`/`isMeta` in `additional_kwargs`). Unlike
   * `additionalContext` — which is consolidated across hooks into a single
   * system-flavored message — each entry keeps its own identity and role,
   * making this the channel for injecting verbatim user speech (e.g. a
   * mid-run steering message). Accumulated across hooks in registration
   * order.
   *
   * Consumed at three dispatch sites, all of which run the same converter so
   * the emitted shapes cannot drift: `PostToolBatch` (the tool boundary),
   * `PreemptBoundary` (a cooperative mid-generation seal), and a blocking
   * `Stop` hook (terminal Run continuation). Every other event ignores the
   * field.
   */
  injectedMessages?: InjectedMessage[];
  /** True to prevent the next model turn. Any hook can set this. */
  preventContinuation?: boolean;
  /** Reason reported alongside `preventContinuation`. */
  stopReason?: string;
  /**
   * Marks this hook output as fire-and-forget for INFLUENCE only.
   * When `true`, the SDK skips every other field on this output —
   * `decision`, `additionalContext`, `updatedInput`,
   * `preventContinuation`, `allowedDecisions`, `updatedOutput` are
   * all ignored. The hook's return value cannot block, modify, or
   * inject context, so it's safe to use for pure side effects
   * (logging, metrics, webhooks).
   *
   * Important caveat: the hook's CALLBACK promise is still awaited
   * by `executeHooks` (subject to the matcher's timeout and the
   * default `DEFAULT_HOOK_TIMEOUT_MS`). The SDK does not
   * speculatively detach hooks based on output shape, because the
   * shape is only known after the promise resolves. For TRUE
   * fire-and-forget where the agent doesn't wait at all, the hook
   * body should detach its side effect itself and return
   * immediately:
   *
   * @example
   * ```ts
   * async (input) => {
   *   // Detach the slow work — the SDK awaits this hook's
   *   // returned promise, which resolves immediately because we
   *   // don't `await` the side effect.
   *   void sendToLoggingService(input).catch(console.error);
   *   return { async: true };
   * };
   * ```
   *
   * @example WRONG — the agent will block on the webhook
   * ```ts
   * async (input) => {
   *   await sendToLoggingService(input);  // ← awaited, blocks
   *   return { async: true };  // returning async:true doesn't undo the await
   * };
   * ```
   *
   * Mirrors Claude Code Agent SDK's `async` output, with the same
   * "detach inside the hook body" pattern.
   */
  async?: boolean;
  /**
   * Optional advisory timeout in milliseconds for the background work
   * a host has detached inside an `async: true` hook body. The SDK
   * does not enforce this (the hook's own AbortSignal handling does)
   * but the field is preserved on the wire so downstream
   * observability can surface long-running side effects. Ignored
   * unless `async` is true.
   */
  asyncTimeout?: number;
}

export type RunStartHookOutput = BaseHookOutput;

export interface UserPromptSubmitHookOutput extends BaseHookOutput {
  decision?: ToolDecision;
  reason?: string;
}

export interface PreToolUseHookOutput extends BaseHookOutput {
  decision?: ToolDecision;
  reason?: string;
  /**
   * Set beside `decision: 'ask'` when the hook could not judge the call and asks for that reason
   * only. A person can still approve the call as shown. After an edit, an ordinary ask counts as
   * answered, but one with `failed` refuses the call, because nothing has checked the new input.
   * Without `ask` it has no effect, so a host that lets calls pass on a failure returns `allow`.
   */
  failed?: boolean;
  /**
   * Replacement tool input. Merged into the pending tool call by the host.
   *
   * When multiple hooks set `updatedInput` within a single `executeHooks`
   * call, the last writer in registration order wins (outer loop: matcher
   * registration order; inner loop: hook position within the matcher). The
   * winner is deterministic — `Promise.all` preserves input-array order.
   * Consumers that need a single authoritative rewrite should still scope
   * `updatedInput` to one hook per matcher to avoid confusing precedence.
   */
  updatedInput?: Record<string, unknown>;
  /**
   * Restricts which decisions the host UI is allowed to surface for this
   * tool call when the hook returns `decision: 'ask'`. Pass to lock a
   * tool down to a subset of `'approve' | 'reject' | 'edit' | 'respond'`
   * — for example, `['approve', 'reject']` to forbid the user from
   * editing the tool's args or substituting a custom response.
   *
   * The values flow into the resulting interrupt's
   * `review_configs[i].allowed_decisions`. Omitting the field keeps the
   * SDK default (all four decisions advertised). Last-writer-wins in
   * registration order, same precedence rules as `updatedInput`.
   */
  allowedDecisions?: ReadonlyArray<'approve' | 'reject' | 'edit' | 'respond'>;
}

/** Stable identity for replaying a consumed one-shot tool approval. */
export interface ToolApprovalReplayKey {
  executionScope: string;
  agentId: string;
  toolUseId: string;
}

/** Checkpoint-safe copy of a consumed one-shot approval contribution. */
export interface ToolApprovalReplaySnapshot {
  key: ToolApprovalReplayKey;
  result: AggregatedHookResult;
}

export interface PostToolUseHookOutput extends BaseHookOutput {
  /**
   * Replacement tool output. Flows through the aggregated result so the
   * host can substitute it before appending the tool result message.
   * Ordering semantics match `PreToolUseHookOutput.updatedInput`:
   * last-writer-wins in registration order.
   */
  updatedOutput?: unknown;
}

export type PostToolUseFailureHookOutput = BaseHookOutput;

export type PostToolBatchHookOutput = BaseHookOutput;

export type PreemptBoundaryHookOutput = BaseHookOutput;

export type PermissionDeniedHookOutput = BaseHookOutput;

export interface SubagentStartHookOutput extends BaseHookOutput {
  decision?: ToolDecision;
  reason?: string;
}

export type SubagentStopHookOutput = BaseHookOutput;

export interface StopHookOutput extends BaseHookOutput {
  /**
   * `block` keeps a naturally terminal Run warm only when the output also
   * supplies non-empty `injectedMessages` or `additionalContext`. The SDK
   * starts another graph segment inside the same `processStream` call; no
   * RunStart/UserPromptSubmit hooks or terminal cleanup occur between them.
   */
  decision?: StopDecision;
  reason?: string;
}

export type StopFinalizeHookOutput = StopHookOutput;

export type StopFailureHookOutput = BaseHookOutput;

export type PreCompactHookOutput = BaseHookOutput;

export type PostCompactHookOutput = BaseHookOutput;

/** Compile-time map from event name to its output shape. */
export type HookOutputByEvent = {
  RunStart: RunStartHookOutput;
  UserPromptSubmit: UserPromptSubmitHookOutput;
  PreToolUse: PreToolUseHookOutput;
  PostToolUse: PostToolUseHookOutput;
  PostToolUseFailure: PostToolUseFailureHookOutput;
  PostToolBatch: PostToolBatchHookOutput;
  PreemptBoundary: PreemptBoundaryHookOutput;
  PermissionDenied: PermissionDeniedHookOutput;
  SubagentStart: SubagentStartHookOutput;
  SubagentStop: SubagentStopHookOutput;
  Stop: StopHookOutput;
  StopFinalize: StopFinalizeHookOutput;
  StopFailure: StopFailureHookOutput;
  PreCompact: PreCompactHookOutput;
  PostCompact: PostCompactHookOutput;
};

/** Superset output shape used by the executor's fold loop. */
export type HookOutput =
  | RunStartHookOutput
  | UserPromptSubmitHookOutput
  | PreToolUseHookOutput
  | PostToolUseHookOutput
  | PostToolUseFailureHookOutput
  | PostToolBatchHookOutput
  | PreemptBoundaryHookOutput
  | PermissionDeniedHookOutput
  | SubagentStartHookOutput
  | SubagentStopHookOutput
  | StopHookOutput
  | StopFinalizeHookOutput
  | StopFailureHookOutput
  | PreCompactHookOutput
  | PostCompactHookOutput;

/**
 * A hook callback is a plain async function registered against a specific
 * event. The `signal` is always supplied by `executeHooks` and combines the
 * batch's parent signal with the per-hook timeout — callbacks that perform
 * long-running work should observe it.
 */
export type HookCallback<E extends HookEvent = HookEvent> = (
  input: HookInputByEvent[E],
  signal: AbortSignal
) => HookOutputByEvent[E] | Promise<HookOutputByEvent[E]>;

/**
 * A matcher groups one or more callbacks under a shared regex filter and
 * shared timeout/once/internal flags. The generic `E` ties the callback
 * types to the event the matcher is registered against.
 */
export interface HookMatcher<E extends HookEvent = HookEvent> {
  /**
   * Regex pattern matched against the event's primary query string (e.g.
   * the tool name for `PreToolUse`, the agent type for `SubagentStart`).
   *
   * Omitted or empty means "always match". For events that do not supply a
   * query string (`RunStart`, `Stop`, etc.), only wildcard matchers fire —
   * a non-empty pattern on such events will never match.
   *
   * Patterns are treated as trusted input: `executeHooks` compiles them
   * with `new RegExp(pattern)` without any sandbox, and a pathological
   * pattern can block the event loop. Host registration code is expected
   * to validate or length-bound patterns that originate from user input.
   */
  pattern?: string;
  /** Callbacks that fire when the matcher hits. Executed in parallel. */
  hooks: HookCallback<E>[];
  /** Per-matcher timeout in ms. Defaults to the executor's batch timeout. */
  timeout?: number;
  /**
   * Atomically remove the matcher before its first dispatch.
   *
   * `executeHooks` claims `once: true` matchers synchronously — between
   * `getMatchers` and its first `await` — so two concurrent calls cannot
   * both dispatch the same matcher. Whichever call runs its sync prefix
   * first wins the matcher; the other sees an empty bucket.
   *
   * Semantics are "at most one dispatch, ever" — if every hook in the
   * matcher throws, the matcher is still gone. Use `once` for
   * fire-and-forget bootstrapping (registration, telemetry, setup). Hosts
   * that need retry semantics should register a normal matcher and
   * self-unregister via the callback returned from `registry.register`.
   */
  once?: boolean;
  /** Internal hooks are excluded from telemetry and non-fatal error logging. */
  internal?: boolean;
  /**
   * Runs this matcher after every other matcher of the event has answered. On `PreToolUse` its
   * hooks receive the input the call would run with, including a rewrite by an earlier hook, so
   * use it for a guard that has to judge the final call. Such a hook cannot rewrite the input
   * itself: its `updatedInput` is ignored, and so are edits to the `toolInput` it was given.
   * It runs even when an earlier hook denied the call. If that input cannot be prepared for it,
   * the call is denied.
   */
  final?: boolean;
}

/** The matchers of an event run in two phases: ordinary ones, then those marked `final`. */
export type HookPhase = 'ordinary' | 'final';

/**
 * Storage shape for matchers keyed by event. Each event's matcher list is
 * a generic array parameterized by that event type, so lookup via
 * `HooksByEvent[E]` preserves type-safe callback signatures.
 */
export type HooksByEvent = {
  [E in HookEvent]?: HookMatcher<E>[];
};

/**
 * Aggregated result of a single `executeHooks` call. Fields are populated
 * according to the fold rules in `executeHooks.ts`.
 */
export interface AggregatedHookResult {
  /** Folded tool-gating decision; `deny > ask > allow`. */
  decision?: ToolDecision;
  /** Folded stop decision; any `block` wins. */
  stopDecision?: StopDecision;
  /** Reason from the hook that set the winning decision. */
  reason?: string;
  /** True when a `PreToolUse` hook asked because it `failed`, whichever hook's reason won. */
  failed?: true;
  /**
   * Replacement tool input from a `PreToolUse` hook.
   *
   * Last-writer-wins in **registration order**: `executeHooks` uses
   * `Promise.all`, which preserves input-array order, so the fold iterates
   * outcomes in the same order they were pushed — outer loop over matchers
   * as they sit in the registry, inner loop over each matcher's `hooks`
   * array. The winner is therefore deterministic but may not match the
   * order in which hooks actually completed. Consumers that want a single
   * authoritative rewrite should still register one `updatedInput`-setting
   * hook per matcher to avoid subtle precedence bugs.
   */
  updatedInput?: Record<string, unknown>;
  /**
   * Restricted decision set from a `PreToolUse` hook. Same last-writer-wins
   * semantics as `updatedInput`. Surfaces to the interrupt payload's
   * `review_configs[i].allowed_decisions`.
   */
  allowedDecisions?: ReadonlyArray<'approve' | 'reject' | 'edit' | 'respond'>;
  /**
   * Replacement tool output from a `PostToolUse` hook.
   *
   * Same last-writer-wins-in-registration-order semantics as
   * `updatedInput`. Present only when at least one hook set it; `undefined`
   * means "use the original tool output".
   */
  updatedOutput?: unknown;
  /** Accumulated `additionalContext` strings from every hook, in order. */
  additionalContexts: string[];
  /** Accumulated `injectedMessages` from every hook, in registration order. */
  injectedMessages: InjectedMessage[];
  /** True if any hook returned `preventContinuation`. */
  preventContinuation?: boolean;
  /**
   * Reason recorded alongside `preventContinuation`. First winner wins:
   * once a hook sets both flags, later hooks that also set
   * `preventContinuation` do not overwrite the reason.
   */
  stopReason?: string;
  /** True when any hook failed, including internal hooks with hidden diagnostics. */
  hasHookFailures?: true;
  /** Error messages from hooks that threw; always present (possibly empty). */
  errors: string[];
}

// src/hooks/executeHooks.ts
import type { Logger } from 'winston';
import type {
  HookInput,
  HookEvent,
  HookPhase,
  HookOutput,
  HookMatcher,
  ToolDecision,
  StopDecision,
  HookCallback,
  PreToolUseHookOutput,
  ToolApprovalReplayKey,
  AggregatedHookResult,
} from './types';
import type { HookRegistry } from './HookRegistry';
import { matchesQuery } from './matchers';

/** Default per-hook timeout when a matcher doesn't set its own. */
export const DEFAULT_HOOK_TIMEOUT_MS = 30_000;

/**
 * Options for a single `executeHooks` call. The `input` drives everything —
 * the event name is read from `input.hook_event_name`, matchers are looked
 * up against that event, and each hook receives `input` directly.
 */
export interface ExecuteHooksOptions {
  registry: HookRegistry;
  input: HookInput;
  /** Scope lookup to this session (in addition to global matchers). */
  sessionId?: string;
  /** Query string matched against each matcher's pattern (tool name, etc.). */
  matchQuery?: string;
  /** Stable tool-call key for replaying consumed one-shot contributions. */
  onceReplayKey?: ToolApprovalReplayKey;
  /** Storage scope for replay state when it must outlive or branch from the hook session. */
  onceReplaySessionId?: string;
  /** Parent AbortSignal — combined with per-hook timeout into the hook signal. */
  signal?: AbortSignal;
  /**
   * `PreToolUse` only: turns a rewrite by the hooks so far (`undefined` when there is none) into
   * the input the call would run with. Without it, `final` matchers receive the rewrite as it is.
   */
  prepareInput?: (
    updatedInput: Record<string, unknown> | undefined
  ) => Record<string, unknown>;
  /** Runs only the matchers of this phase, for a caller that runs the phases itself. */
  phase?: HookPhase;
  /** Default per-hook timeout; overridden by `matcher.timeout` when present. */
  timeoutMs?: number;
  /** Optional winston logger for non-internal hook errors. */
  logger?: Logger;
}

type WideMatcher = HookMatcher<HookEvent>;
type WideCallback = HookCallback<HookEvent>;

interface HookOutcome {
  matcher: WideMatcher;
  output: HookOutput | null;
  error: string | null;
  timedOut: boolean;
}

interface AbortRace {
  promise: Promise<never>;
  cleanup: () => void;
}

function freshResult(): AggregatedHookResult {
  return {
    additionalContexts: [],
    injectedMessages: [],
    errors: [],
  };
}

function combineSignals(
  parent: AbortSignal | undefined,
  timeoutMs: number
): AbortSignal {
  const timeoutSignal = AbortSignal.timeout(timeoutMs);
  if (parent === undefined) {
    return timeoutSignal;
  }
  return AbortSignal.any([parent, timeoutSignal]);
}

/** Never throws: a hook may throw any value, and reading that value may throw as well. */
function describeError(err: unknown): { error: string; timedOut: boolean } {
  try {
    if (!(err instanceof Error)) {
      return { error: String(err), timedOut: false };
    }
    const { name, message } = err;
    return {
      error: String(message !== '' ? message : name),
      timedOut: name === 'TimeoutError' || name === 'AbortError',
    };
  } catch {
    return { error: 'Unreadable error', timedOut: false };
  }
}

function makeAbortPromise(signal: AbortSignal): {
  promise: Promise<never>;
  cleanup: () => void;
} {
  let onAbort: (() => void) | undefined;
  const promise = new Promise<never>((_resolve, reject) => {
    if (signal.aborted) {
      reject(
        signal.reason instanceof Error ? signal.reason : new Error('aborted')
      );
      return;
    }
    onAbort = (): void => {
      reject(
        signal.reason instanceof Error ? signal.reason : new Error('aborted')
      );
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
  const cleanup = (): void => {
    if (onAbort !== undefined) {
      signal.removeEventListener('abort', onAbort);
      onAbort = undefined;
    }
  };
  return { promise, cleanup };
}

async function runHook(
  hook: WideCallback,
  input: HookInput,
  signal: AbortSignal,
  abortPromise: Promise<never>,
  matcher: WideMatcher
): Promise<HookOutcome> {
  const hookPromise = Promise.resolve().then(() => hook(input, signal));
  try {
    const output = await Promise.race([hookPromise, abortPromise]);
    return { matcher, output, error: null, timedOut: false };
  } catch (err) {
    return { matcher, output: null, ...describeError(err) };
  }
}

async function runMatcherHooks(
  matcher: WideMatcher,
  input: HookInput,
  signal: AbortSignal,
  /** One input per hook, in place of `input`. */
  copies?: readonly HookInput[]
): Promise<HookOutcome[]> {
  const abortRace: AbortRace = makeAbortPromise(signal);
  const tasks = matcher.hooks.map((hook, index) =>
    runHook(hook, copies?.[index] ?? input, signal, abortRace.promise, matcher)
  );
  try {
    return await Promise.all(tasks);
  } finally {
    abortRace.cleanup();
  }
}

function reportErrors(
  outcomes: readonly HookOutcome[],
  event: HookEvent,
  logger: Logger | undefined
): void {
  for (const outcome of outcomes) {
    if (outcome.error === null) {
      continue;
    }
    if (outcome.matcher.internal === true) {
      continue;
    }
    const label = outcome.timedOut ? 'timed out' : 'threw an error';
    const message = `Hook for ${event} ${label}: ${outcome.error}`;
    if (logger !== undefined) {
      logger.warn(message);
      continue;
    }
    // eslint-disable-next-line no-console
    console.warn(message);
  }
}

function applyToolDecision(
  agg: AggregatedHookResult,
  decision: ToolDecision,
  reason: string | undefined
): void {
  if (decision === 'deny') {
    if (agg.decision === 'deny') {
      return;
    }
    agg.decision = 'deny';
    agg.reason = reason;
    return;
  }
  if (decision === 'ask') {
    if (agg.decision === 'deny' || agg.decision === 'ask') {
      return;
    }
    agg.decision = 'ask';
    agg.reason = reason;
    return;
  }
  if (agg.decision === undefined) {
    agg.decision = 'allow';
    agg.reason = reason;
  }
}

function applyStopDecision(
  agg: AggregatedHookResult,
  decision: StopDecision,
  reason: string | undefined
): void {
  if (decision === 'block') {
    if (agg.stopDecision === 'block') {
      return;
    }
    agg.stopDecision = 'block';
    agg.reason = reason;
    return;
  }
  if (agg.stopDecision === undefined) {
    agg.stopDecision = 'continue';
    if (agg.reason === undefined) {
      agg.reason = reason;
    }
  }
}

function applyDecision(agg: AggregatedHookResult, output: HookOutput): void {
  if (!('decision' in output) || output.decision === undefined) {
    return;
  }
  const decision = output.decision;
  const reason =
    'reason' in output && typeof output.reason === 'string'
      ? output.reason
      : undefined;
  if (decision === 'deny' || decision === 'ask' || decision === 'allow') {
    applyToolDecision(agg, decision, reason);
    return;
  }
  applyStopDecision(agg, decision, reason);
}

function applyFailedAsk(agg: AggregatedHookResult, output: HookOutput): void {
  if (
    'failed' in output &&
    output.failed === true &&
    output.decision === 'ask'
  ) {
    agg.failed = true;
  }
}

function applyContext(agg: AggregatedHookResult, output: HookOutput): void {
  if (
    typeof output.additionalContext === 'string' &&
    output.additionalContext.length > 0
  ) {
    agg.additionalContexts.push(output.additionalContext);
  }
}

function applyInjectedMessages(
  agg: AggregatedHookResult,
  output: HookOutput
): void {
  if (
    output.injectedMessages === undefined ||
    output.injectedMessages.length === 0
  ) {
    return;
  }
  agg.injectedMessages.push(...output.injectedMessages);
}

function applyStopFlag(agg: AggregatedHookResult, output: HookOutput): void {
  if (output.preventContinuation !== true) {
    return;
  }
  agg.preventContinuation = true;
  if (typeof output.stopReason === 'string' && agg.stopReason === undefined) {
    agg.stopReason = output.stopReason;
  }
}

function applyUpdatedInput(
  agg: AggregatedHookResult,
  output: HookOutput
): void {
  if (!('updatedInput' in output) || output.updatedInput === undefined) {
    return;
  }
  agg.updatedInput = output.updatedInput;
}

function applyUpdatedOutput(
  agg: AggregatedHookResult,
  output: HookOutput
): void {
  if (!('updatedOutput' in output) || output.updatedOutput === undefined) {
    return;
  }
  agg.updatedOutput = output.updatedOutput;
}

function applyAllowedDecisions(
  agg: AggregatedHookResult,
  output: HookOutput
): void {
  if (
    !('allowedDecisions' in output) ||
    output.allowedDecisions === undefined
  ) {
    return;
  }
  agg.allowedDecisions = output.allowedDecisions;
}

function applyAggregatedResult(
  target: AggregatedHookResult,
  source: AggregatedHookResult
): void {
  target.additionalContexts.push(...source.additionalContexts);
  target.injectedMessages.push(...source.injectedMessages);
  target.errors.push(...source.errors);
  if (source.hasHookFailures === true) {
    target.hasHookFailures = true;
  }
  if (source.failed === true) {
    target.failed = true;
  }
  if (source.decision != null) {
    applyToolDecision(target, source.decision, source.reason);
  }
  if (source.stopDecision != null) {
    applyStopDecision(target, source.stopDecision, source.reason);
  }
  if (source.updatedInput != null) {
    target.updatedInput = source.updatedInput;
  }
  if (source.updatedOutput !== undefined) {
    target.updatedOutput = source.updatedOutput;
  }
  if (source.allowedDecisions != null) {
    target.allowedDecisions = source.allowedDecisions;
  }
  if (source.preventContinuation === true) {
    target.preventContinuation = true;
    target.stopReason ??= source.stopReason;
  }
}

function combineAggregatedResults(
  first: AggregatedHookResult | undefined,
  second: AggregatedHookResult
): AggregatedHookResult {
  if (first == null) {
    return second;
  }
  const combined = freshResult();
  applyAggregatedResult(combined, first);
  applyAggregatedResult(combined, second);
  return combined;
}

/** Deterministically fold results from serialized hook phases. */
export function mergeAggregatedHookResults(
  ...results: Array<AggregatedHookResult | undefined>
): AggregatedHookResult | undefined {
  let combined: AggregatedHookResult | undefined;
  for (const result of results) {
    if (result != null) {
      combined = combineAggregatedResults(combined, result);
    }
  }
  return combined;
}

function createPendingApprovalReplay(
  approvalResult: AggregatedHookResult,
  pendingApproval: AggregatedHookResult | undefined,
  onceContribution: AggregatedHookResult
): AggregatedHookResult {
  const replay = freshResult();
  if (pendingApproval != null) {
    applyAggregatedResult(replay, pendingApproval);
  }
  applyAggregatedResult(replay, onceContribution);
  replay.decision = 'ask';
  replay.reason = approvalResult.reason;
  if (approvalResult.allowedDecisions == null) {
    delete replay.allowedDecisions;
  } else {
    replay.allowedDecisions = approvalResult.allowedDecisions;
  }
  return replay;
}

function fold(outcomes: readonly HookOutcome[]): {
  aggregated: AggregatedHookResult;
  onceReplayContribution?: AggregatedHookResult;
} {
  const aggregated = freshResult();
  const onceContribution = freshResult();
  let hasOnceContribution = false;
  for (const outcome of outcomes) {
    const isOnceMatcher = outcome.matcher.once === true;
    if (outcome.error !== null) {
      aggregated.hasHookFailures = true;
      if (outcome.matcher.internal !== true) {
        aggregated.errors.push(outcome.error);
      }
      continue;
    }
    const output = outcome.output;
    if (output === null) {
      continue;
    }
    /**
     * Skip fire-and-forget outputs entirely: the agent has already
     * moved on, so an async hook cannot influence the run. Background
     * work inside the hook body still runs (we don't cancel it), it
     * just doesn't fold into the aggregate result.
     */
    if (output.async === true) {
      continue;
    }
    const targets = isOnceMatcher
      ? [aggregated, onceContribution]
      : [aggregated];
    if (isOnceMatcher) {
      hasOnceContribution = true;
    }
    for (const target of targets) {
      applyContext(target, output);
      applyInjectedMessages(target, output);
      applyStopFlag(target, output);
      applyDecision(target, output);
      applyFailedAsk(target, output);
      applyUpdatedInput(target, output);
      applyUpdatedOutput(target, output);
      applyAllowedDecisions(target, output);
    }
  }
  return {
    aggregated,
    ...(hasOnceContribution
      ? { onceReplayContribution: onceContribution }
      : {}),
  };
}

/**
 * What the `final` hooks of an event are given, once the other hooks have answered: on `PreToolUse`
 * the input the call would run with. Each gets its own copy, because all of them judge the same
 * call, so an edit in place by one must not reach another or the call itself.
 */
function createFinalInputs(
  matchers: readonly HookMatcher[],
  input: HookInput,
  updatedInput: Record<string, unknown> | undefined,
  prepareInput: ExecuteHooksOptions['prepareInput']
): HookInput[][] {
  if (input.hook_event_name !== 'PreToolUse') {
    return matchers.map(({ hooks }) => hooks.map(() => input));
  }
  const toolInput =
    prepareInput?.(updatedInput) ?? updatedInput ?? input.toolInput;
  return matchers.map(({ hooks }) =>
    hooks.map(() => ({ ...input, toolInput: structuredClone(toolInput) }))
  );
}

/** A call that its `final` hooks could not be shown must not run without their answer. */
function refuseUnseen(matcher: HookMatcher, error: unknown): HookOutcome[] {
  const refusal: PreToolUseHookOutput = {
    decision: 'deny',
    reason: 'The final arguments could not be checked',
  };
  return [
    { matcher, output: null, ...describeError(error) },
    { matcher, output: refusal, error: null, timedOut: false },
  ];
}

function withoutRewrite(outcome: HookOutcome): HookOutcome {
  if (outcome.output == null || !('updatedInput' in outcome.output)) {
    return outcome;
  }
  return { ...outcome, output: { ...outcome.output, updatedInput: undefined } };
}

/**
 * Fires every matcher registered against `input.hook_event_name`, folding
 * their results per `deny > ask > allow` precedence and accumulating
 * context/errors.
 *
 * ## Parallelism and determinism
 *
 * All matching hooks fire simultaneously, except those of `final` matchers,
 * which fire together once the others have answered. Each group is awaited via `Promise.all`,
 * which preserves input-array order in its returned results. The fold
 * therefore iterates outcomes in **registration order** — outer loop over
 * matchers as they sit in the registry (global first, then session), inner
 * loop over each matcher's `hooks` array. Last-writer-wins fields
 * (`updatedInput`, `updatedOutput`) are deterministic in that order, even
 * though hooks may complete in arbitrary wall-clock order.
 *
 * Consumers that need a single authoritative rewrite should still scope
 * `updatedInput`/`updatedOutput` to one hook per matcher to avoid subtle
 * precedence bugs when matchers are added in a different order than
 * expected.
 *
 * ## Timeouts and cancellation
 *
 * Each matcher receives **one shared `AbortSignal`** derived from the
 * caller's parent signal combined with `matcher.timeout` (falling back to
 * `opts.timeoutMs`, default {@link DEFAULT_HOOK_TIMEOUT_MS}). Sharing the
 * signal across hooks in a matcher collapses N timer allocations into
 * one, which matters on the PreToolUse hot path where a matcher with
 * several hooks fires on every tool call. Each hook call is raced
 * against the shared signal, so even a hook that ignores the signal is
 * force-unblocked when the timeout fires. Timeout/abort errors are
 * swallowed into the aggregated result's `errors` array (non-fatal by
 * default).
 *
 * ## Internal matchers
 *
 * A matcher with `internal: true` is excluded from both the `errors` array
 * and the logger output. `hasHookFailures` still records that the call was
 * not fully successful, so fail-closed infrastructure boundaries can reject
 * without exposing the suppressed diagnostic.
 *
 * ## Once semantics — atomic at-most-once
 *
 * A matcher with `once: true` is removed from the registry **before any
 * hook runs**, inside the synchronous prefix of `executeHooks` (between
 * `getMatchers` and the first `await`). Because Node's event loop serialises
 * sync work, two concurrent `executeHooks` calls can never both observe
 * and dispatch the same `once` matcher — whichever call runs its sync
 * prefix first consumes it, and the loser sees an empty bucket.
 *
 * Trade-off: if every hook in a `once` matcher throws, the matcher is
 * still gone. "Once" here means "at most one dispatch, ever", not "at
 * most one successful execution with retry on failure". Hosts that need
 * retry semantics should register a normal matcher and self-unregister
 * via the `unregister` callback returned from `registry.register`.
 */
export async function executeHooks(
  opts: ExecuteHooksOptions
): Promise<AggregatedHookResult> {
  const {
    registry,
    input,
    sessionId,
    matchQuery,
    onceReplayKey,
    onceReplaySessionId,
    prepareInput,
    phase,
    signal,
    timeoutMs = DEFAULT_HOOK_TIMEOUT_MS,
    logger,
  } = opts;
  const event = input.hook_event_name;
  const replaySessionId = onceReplaySessionId ?? sessionId;
  const pendingApproval =
    event === 'PreToolUse' && replaySessionId != null && onceReplayKey != null
      ? registry.getPendingToolApproval(replaySessionId, onceReplayKey)
      : undefined;
  const matchers = registry.getMatchers(event, sessionId);
  if (matchers.length === 0) {
    return pendingApproval ?? freshResult();
  }

  // --- SYNC CRITICAL SECTION: once-matcher removal must complete before any await ---
  const tasks: Promise<HookOutcome[]>[] = [];
  const finalMatchers: HookMatcher[] = [];
  const dispatch = (
    matcher: HookMatcher,
    copies?: readonly HookInput[]
  ): Promise<HookOutcome[]> =>
    runMatcherHooks(
      matcher,
      input,
      combineSignals(signal, matcher.timeout ?? timeoutMs),
      copies
    );
  for (const matcher of matchers) {
    if (!matchesQuery(matcher.pattern, matchQuery)) {
      continue;
    }
    if (phase != null && (matcher.final === true) !== (phase === 'final')) {
      continue;
    }
    if (matcher.once === true) {
      registry.removeMatcher(event, matcher, sessionId);
    }
    if (matcher.hooks.length === 0) {
      continue;
    }
    if (matcher.final === true) {
      finalMatchers.push(matcher);
      continue;
    }
    tasks.push(dispatch(matcher));
  }
  // --- END SYNC CRITICAL SECTION ---
  if (tasks.length === 0 && finalMatchers.length === 0) {
    return pendingApproval ?? freshResult();
  }

  let outcomes = (await Promise.all(tasks)).flat();
  let unseen = false;
  if (finalMatchers.length > 0) {
    let answers: HookOutcome[] = [];
    let inputs: HookInput[][] = [];
    try {
      const updatedInput =
        event === 'PreToolUse'
          ? (fold(outcomes).aggregated.updatedInput ??
            pendingApproval?.updatedInput)
          : undefined;
      answers = outcomes;
      inputs = createFinalInputs(
        finalMatchers,
        input,
        updatedInput,
        prepareInput
      );
    } catch (error) {
      unseen = true;
      /** Answers that cannot be read are left out, so that the refusal stands. */
      outcomes = [...answers, ...refuseUnseen(finalMatchers[0], error)];
    }
    const finalOutcomes = await Promise.all(
      inputs.map((copies, index) => dispatch(finalMatchers[index], copies))
    );
    outcomes.push(...finalOutcomes.flat().map(withoutRewrite));
  }
  reportErrors(outcomes, event, logger);
  const { aggregated: liveResult, onceReplayContribution } = fold(outcomes);
  const aggregated = combineAggregatedResults(pendingApproval, liveResult);
  if (unseen) {
    /** Callers prepare a rewrite again, even for a refused call. */
    delete aggregated.updatedInput;
  }
  if (
    event === 'PreToolUse' &&
    aggregated.decision === 'ask' &&
    onceReplayContribution != null &&
    replaySessionId != null &&
    onceReplayKey != null
  ) {
    registry.setPendingToolApproval(
      replaySessionId,
      onceReplayKey,
      createPendingApprovalReplay(
        aggregated,
        pendingApproval,
        onceReplayContribution
      )
    );
  } else if (
    event === 'PreToolUse' &&
    aggregated.decision !== 'ask' &&
    pendingApproval != null &&
    replaySessionId != null &&
    onceReplayKey != null
  ) {
    registry.clearPendingToolApproval(replaySessionId, onceReplayKey);
  }
  /**
   * Centralized `preventContinuation` propagation: when any hook (across
   * any callsite — RunStart, PreToolUse, PostToolBatch, SubagentStop,
   * etc.) returns `preventContinuation: true`, raise a halt signal on
   * the registry scoped to the run's `sessionId`. `Run.processStream`
   * polls the signal between stream events using its own id and exits
   * cleanly, skipping the `Stop` hook (since the run is being halted,
   * not naturally completing).
   *
   * First-write-wins per session inside the registry — a halt already
   * raised by an earlier hook in the same run is preserved so the
   * original `reason` / `source` are not clobbered. Hooks fired
   * without a `sessionId` cannot raise a halt (there's no run for the
   * loop to poll under), which is fine: every in-tree callsite passes
   * `sessionId: runId`. Pre-stream callsites in `Run.processStream`
   * still read `preventContinuation` directly off the result for an
   * early return because they have not yet entered the stream loop.
   */
  if (aggregated.preventContinuation === true && sessionId !== undefined) {
    registry.haltRun(
      sessionId,
      aggregated.stopReason ?? 'preventContinuation',
      event
    );
  }
  return aggregated;
}

import type { AggregatedHookResult, PreToolUseHookInput } from '@/hooks';
import type * as t from '@/types';
import { executeHooks } from '@/hooks';

type Gate = { input: Record<string, unknown>; denyReason?: string };

function passContexts(
  { onAdditionalContexts }: t.ProgrammaticHookContext,
  { additionalContexts }: AggregatedHookResult
): void {
  if (additionalContexts.length > 0) onAdditionalContexts?.(additionalContexts);
}

/** Who a call made by code belongs to, as its hooks see it. */
function describeCaller(
  hookContext: t.ProgrammaticHookContext
): Pick<
  PreToolUseHookInput,
  'runId' | 'threadId' | 'agentId' | 'executionContext' | 'executingAgentId'
> {
  return {
    runId: hookContext.runId,
    threadId: hookContext.threadId,
    agentId: hookContext.agentId,
    executionContext: hookContext.executionContext,
    executingAgentId: hookContext.executingAgentId,
  };
}

/**
 * Runs the hooks that follow a call made by code: `PostToolUse` for a result, which
 * they may replace, or `PostToolUseFailure` for an error. As for a call of the model,
 * a hook that fails changes nothing.
 */
export async function applyPostToolUseHooks(
  hookContext: t.ProgrammaticHookContext,
  call: { id: string; name: string; input: Record<string, unknown> },
  result: t.PTCToolResult
): Promise<t.PTCToolResult> {
  const { registry, runId } = hookContext;
  const event = result.is_error ? 'PostToolUseFailure' : 'PostToolUse';
  if (registry?.hasHookFor(event, runId) !== true) return result;
  const input = {
    ...describeCaller(hookContext),
    toolName: call.name,
    toolInput: call.input,
    toolUseId: call.id,
    stepId: '',
    turn: 0,
  };
  const answer = await executeHooks({
    registry,
    input: result.is_error
      ? {
        ...input,
        hook_event_name: 'PostToolUseFailure',
        error: result.error_message ?? 'Unknown error',
      }
      : {
        ...input,
        hook_event_name: 'PostToolUse',
        toolOutput: result.result,
      },
    sessionId: runId,
    matchQuery: call.name,
  }).catch(() => undefined);
  if (answer == null) return result;
  passContexts(hookContext, answer);
  return result.is_error || answer.updatedOutput == null
    ? result
    : { ...result, result: answer.updatedOutput };
}

/**
 * Run the host's `PreToolUse` hook chain for an inner tool call.
 * Returns the (possibly rewritten) input and a `denyReason` if any
 * matcher returned `decision: 'deny'` or `'ask'`. `'ask'` collapses
 * to deny because the bridge can't raise a LangGraph interrupt from
 * inside an HTTP handler — fail-closed matches the rest of the SDK
 * when HITL is unavailable.
 *
 * @internal Exported for tests so the deny / allow / updatedInput /
 *   ask branches can be exercised without standing up the full HTTP
 *   bridge.
 */
export async function applyPreToolUseHooksForBridge(
  hookContext: t.ProgrammaticHookContext,
  toolName: string,
  toolUseId: string,
  toolInput: Record<string, unknown>
): Promise<Gate> {
  const gate = await evaluate(hookContext, toolName, toolUseId, toolInput);
  if (gate.denyReason != null) {
    const { registry, runId } = hookContext;
    if (registry?.hasHookFor('PermissionDenied', runId) === true) {
      void executeHooks({
        registry,
        input: {
          ...describeCaller(hookContext),
          hook_event_name: 'PermissionDenied',
          toolName,
          toolInput: gate.input,
          toolUseId,
          reason: gate.denyReason,
        },
        sessionId: runId,
        matchQuery: toolName,
      }).catch(() => undefined);
    }
    try {
      await hookContext.onDenied?.({
        id: toolUseId,
        name: toolName,
        input: gate.input,
        reason: gate.denyReason,
      });
    } catch {
      /* The host only listens here: the call stays refused and the program goes on. */
    }
  }
  return gate;
}

async function evaluate(
  hookContext: t.ProgrammaticHookContext,
  toolName: string,
  toolUseId: string,
  toolInput: Record<string, unknown>
): Promise<Gate> {
  if (hookContext.registry == null) {
    return { input: toolInput };
  }
  const result = await executeHooks({
    registry: hookContext.registry,
    input: {
      ...describeCaller(hookContext),
      hook_event_name: 'PreToolUse',
      toolName,
      toolInput,
      toolUseId,
      stepId: '',
      turn: 0,
    },
    sessionId: hookContext.runId,
    matchQuery: toolName,
  }).catch(() => undefined);
  if (
    hookContext.failClosedOnHookError === true &&
    (result == null || result.hasHookFailures === true)
  ) {
    return {
      input: toolInput,
      denyReason: `Approval policy could not be evaluated for "${toolName}" in a background subagent. Ask the parent to run it in the foreground.`,
    };
  }
  if (
    hookContext.denyOnHookError === true &&
    (result == null ||
      (result.hasHookFailures === true &&
        result.decision !== 'deny' &&
        result.decision !== 'ask'))
  ) {
    return {
      input: toolInput,
      denyReason: `Approval policy could not be evaluated for "${toolName}"; a tool called from code cannot ask for approval, so it was denied.`,
    };
  }
  if (result == null) {
    return { input: toolInput };
  }
  passContexts(hookContext, result);
  const nextInput =
    result.updatedInput != null
      ? (result.updatedInput as Record<string, unknown>)
      : toolInput;
  if (result.decision === 'deny' || result.decision === 'ask') {
    return {
      input: nextInput,
      denyReason:
        result.decision === 'ask' && hookContext.failClosedOnHookError === true
          ? `Approval required for "${toolName}"; unavailable in a background subagent. Ask the parent to run it in the foreground.${result.reason == null ? '' : ` Reason: ${result.reason}`}`
          : (result.reason ??
            (result.decision === 'ask'
              ? `Tool "${toolName}" requires human approval; bridge cannot raise an interrupt — denying.`
              : `Tool "${toolName}" denied by PreToolUse hook.`)),
    };
  }
  return { input: nextInput };
}

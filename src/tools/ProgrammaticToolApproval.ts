import type * as t from '@/types';
import { executeHooks } from '@/hooks';

type Gate = { input: Record<string, unknown>; denyReason?: string };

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
      hook_event_name: 'PreToolUse',
      runId: hookContext.runId,
      threadId: hookContext.threadId,
      agentId: hookContext.agentId,
      executionContext: hookContext.executionContext,
      executingAgentId: hookContext.executingAgentId,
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

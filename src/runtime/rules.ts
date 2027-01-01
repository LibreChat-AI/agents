import type {
  AggregatedHookResult,
  HookInput,
  HookPhase,
  HookRegistry,
  HostToolDescriptor,
  PreToolUseHookInput,
  ToolApprovalDecision,
  ToolCallRequest,
  ToolExecuteResult,
} from '@/index';
import type { RemoteSdkPause } from './types';
import type { SdkAgentIdentity } from './identity';
import type { Args } from './compare';
import { executeHooks, isToolInputInterrupt } from '@/index';
import { decodeSdkValue, encodeSdkValue } from './wire';
import { createComparison, isSame } from './compare';

/** What the host's own hooks answered about one call. */
interface Verdict {
  name: string;
  /** The arguments the hooks were asked about, before any rewrite. */
  asked: Args;
  /** The arguments the call may run with. They may refer to earlier results. */
  args: Args;
  /** The arguments that `args` was made from. */
  before: Args;
  result: Pick<AggregatedHookResult, 'decision' | 'reason' | 'hasHookFailures'>;
  /** False until the hooks of the last phase have answered too. */
  complete: boolean;
}

/** What a person said about one call. */
interface Answer {
  /** Absent for a call that waits for input. */
  decision?: ToolApprovalDecision;
  input?: Args;
  /** What the person was shown, where the host has it. */
  shown?: { name: string; args: Args };
}

const DECISIONS = ['approve', 'reject', 'edit', 'respond'];

function isRecord(value: unknown): value is Args {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function isDecision(value: unknown): value is ToolApprovalDecision {
  return (
    isRecord(value) &&
    typeof value.type === 'string' &&
    DECISIONS.includes(value.type)
  );
}

/** Reads the resume value the host sends, which no worker can change. */
function readAnswers(
  resume: unknown,
  pause?: RemoteSdkPause
): { byId: Map<string, Answer>; unnamed: Answer[] } {
  const byId = new Map<string, Answer>();
  const unnamed: Answer[] = [];
  const shown = new Map<string, Answer['shown']>();
  if (pause?.type === 'tool_approval')
    for (const { tool_call_id, name, arguments: args } of pause.action_requests)
      shown.set(tool_call_id, { name, args });
  if (pause?.type === 'tool_input')
    for (const { tool_call_id, name, arguments: args } of pause.requests)
      shown.set(tool_call_id, { name, args });

  const read = (value: unknown, nested = false): void => {
    if (Array.isArray(value)) {
      value.forEach((decision, index) => {
        if (!isDecision(decision)) return;
        if (pause?.type === 'ask_user_question') return;
        if (pause?.type !== 'tool_approval') {
          /** The worker answers the other calls itself and never sends them. */
          if (decision.type === 'approve' || decision.type === 'edit')
            unnamed.push({ decision });
          return;
        }
        const id = pause.action_requests[index]?.tool_call_id;
        if (id) byId.set(id, { decision, shown: shown.get(id) });
      });
      return;
    }
    if (!isRecord(value)) return;
    if (value.type === 'tool_input' && isRecord(value.answers)) {
      for (const [id, input] of Object.entries(value.answers))
        if (isRecord(input)) byId.set(id, { input, shown: shown.get(id) });
      return;
    }
    for (const [id, entry] of Object.entries(value)) {
      if (isDecision(entry))
        byId.set(id, { decision: entry, shown: shown.get(id) });
      /** A resume value may name the interrupt it answers. */ else if (!nested)
        read(entry, true);
    }
  };
  read(resume);
  return { byId, unnamed };
}

export interface HostRules {
  /** Runs the host's hooks for a worker, and remembers what they said about a call. */
  answer(
    input: HookInput,
    options: { matchQuery?: string; phase?: HookPhase }
  ): Promise<AggregatedHookResult>;
  /** Why these calls must not run, by call id. Applies rewrites to the others. */
  check(calls: ToolCallRequest[]): Promise<Map<string, string>>;
  /** Remembers which calls asked for input. */
  record(results: ToolExecuteResult[]): void;
  /** Whether every question about a host tool comes from that tool, in its own words. */
  confirm(payload: unknown): boolean;
}

/**
 * Holds a worker to the answers of the host. The worker asks the host's hooks about a call before it
 * sends that call; the host compares the two, and judges every call itself that it was not asked
 * about in this form.
 */
export function createHostRules({
  hooks,
  tools,
  pause,
  signal,
  resume,
  identity,
  threadId,
  onRefusal,
}: {
  hooks?: HookRegistry;
  tools: readonly HostToolDescriptor[];
  identity: Readonly<SdkAgentIdentity>;
  threadId: string;
  /** The answer of a person that the run continues with, and what that person was shown. */
  resume?: unknown;
  pause?: RemoteSdkPause;
  signal: AbortSignal;
  onRefusal?: (error: Error) => void;
}): HostRules {
  const names = new Set(tools.map(({ definition }) => definition.name));
  const { same, fits } = createComparison(tools);
  const verdicts = new Map<string, Verdict>();
  const answers = readAnswers(resume, pause);
  /** Copies, since a handler may change the arguments it gets. */
  const sent = new Map<string, { name: string; args: Args }>();
  /** Calls that asked for input, and what each of them asked. */
  const asking = new Map<string, { name: string; args: Args; words: Args }>();
  if (pause?.type === 'tool_input')
    for (const { tool_call_id, name, arguments: args, request } of pause.requests)
      asking.set(tool_call_id, { name, args, words: request });

  const hasPhase = (final: boolean): boolean =>
    hooks
      ?.getMatchers('PreToolUse', identity.runId)
      .some((matcher) => (matcher.final ?? false) === final) === true;

  const remember = (
    input: PreToolUseHookInput,
    toolInput: Args,
    result: AggregatedHookResult,
    phase?: HookPhase
  ): void => {
    const { toolUseId, toolName } = input;
    const previous = verdicts.get(toolUseId);
    verdicts.delete(toolUseId);
    /** Host tools belong to the agent of the run, so only its questions count, not a subagent's. */
    if (
      input.executionContext !== undefined ||
      input.agentId !== undefined ||
      input.executingAgentId !== identity.agentId
    )
      return;
    const verdict: Verdict = {
      name: toolName,
      asked: toolInput,
      args: structuredClone(
        (result.updatedInput as Args | undefined) ?? toolInput
      ),
      before: toolInput,
      result,
      complete: phase == null || phase === 'final' || !hasPhase(true),
    };
    if (phase === 'final') {
      if (
        previous?.name !== toolName ||
        !fits(
          { id: toolUseId, name: toolName },
          previous.args,
          toolInput,
          previous.before
        )
      )
        return;
      const first = previous.result;
      verdict.asked = previous.asked;
      verdict.result = {
        ...(first.decision === 'deny' ||
        (first.decision === 'ask' && result.decision !== 'deny')
          ? first
          : result),
        hasHookFailures: first.hasHookFailures ?? result.hasHookFailures,
      };
    }
    verdicts.set(toolUseId, verdict);
  };

  const judge = async (call: ToolCallRequest): Promise<Verdict> => {
    const result =
      hooks == null
        ? {}
        : await executeHooks({
          registry: hooks,
          input: {
            hook_event_name: 'PreToolUse',
            runId: identity.runId,
            threadId,
            executingAgentId: identity.agentId,
            toolName: call.name,
            toolInput: structuredClone(call.args),
            toolUseId: call.id,
            stepId: call.stepId ?? '',
            turn: call.turn ?? 0,
          },
          sessionId: identity.runId,
          matchQuery: call.name,
          signal,
        }).catch((): Verdict['result'] => ({ hasHookFailures: true }));
    return {
      name: call.name,
      asked: call.args,
      args:
        ('updatedInput' in result
          ? (result.updatedInput as Args | undefined)
          : undefined) ?? call.args,
      before: call.args,
      result,
      complete: true,
    };
  };

  /** Whether what a person answered allows exactly this call. */
  const covers = (
    answer: Answer,
    call: ToolCallRequest,
    asked: Args
  ): boolean => {
    const { decision, input, shown } = answer;
    if (shown != null && shown.name !== call.name) return false;
    if (decision?.type === 'edit')
      /** A rule may have rewritten the edit, which the host then knows. */
      return [asked, call.args].some((args) =>
        fits(call, decision.updatedInput, args, shown?.args)
      );
    if (decision != null && decision.type !== 'approve') return false;
    if (
      input != null &&
      !(
        call.inputResponse != null &&
        isSame(input, call.inputResponse.answer)
      )
    )
      return false;
    return shown == null || same(call.name, shown.args, call.args);
  };

  /** Finds an answer that names no call: an edit by its arguments, or else any approval. */
  const takeUnnamed = (
    call: ToolCallRequest,
    asked: Args
  ): Answer | undefined => {
    const { unnamed } = answers;
    const fitting = (type: ToolApprovalDecision['type']): number =>
      unnamed.findIndex(
        (answer) =>
          answer.decision?.type === type && covers(answer, call, asked)
      );
    const edited = fitting('edit');
    const index = edited < 0 ? fitting('approve') : edited;
    return index < 0 ? undefined : unnamed.splice(index, 1)[0];
  };

  const refuse = async (call: ToolCallRequest): Promise<string | undefined> => {
    const known = verdicts.get(call.id);
    verdicts.delete(call.id);
    const verdict =
      known?.complete === true &&
      known.name === call.name &&
      fits(call, known.args, call.args, known.before)
        ? known
        : await judge(call);
    const { decision, reason, hasHookFailures } = verdict.result;
    if (hasHookFailures === true)
      return 'The rules for this call could not be evaluated';
    if (decision === 'deny') return reason ?? 'Blocked by hook';
    if (!fits(call, verdict.args, call.args, verdict.before))
      call.args = verdict.args;

    let answer = answers.byId.get(call.id);
    answers.byId.delete(call.id);
    if (answer == null && decision === 'ask')
      answer = takeUnnamed(call, verdict.asked);
    if (answer != null) {
      return covers(answer, call, verdict.asked)
        ? undefined
        : 'The call is not the one that was approved';
    }
    if (call.inputResponse != null) return 'Nobody answered this call';
    if (decision === 'ask')
      return reason ?? 'The call needs an approval it does not have';
    return undefined;
  };

  return {
    answer: async (
      input,
      { matchQuery, phase }
    ): Promise<AggregatedHookResult> => {
      const call = input.hook_event_name === 'PreToolUse' ? input : undefined;
      /** A copy, since a hook may change the arguments it gets. */
      const toolInput = structuredClone(call?.toolInput);
      const result = await executeHooks({
        registry: hooks!,
        input,
        matchQuery: call?.toolName ?? matchQuery,
        sessionId: identity.runId,
        phase,
        signal,
      });
      if (call != null && toolInput != null)
        remember(call, toolInput, result, phase);
      return result;
    },
    check: async (calls): Promise<Map<string, string>> => {
      const refusals = new Map<string, string>();
      const reasons = await Promise.all(calls.map(refuse));
      calls.forEach((call, index) => {
        const reason = reasons[index];
        if (reason == null) {
          sent.set(call.id, {
            name: call.name,
            args: structuredClone(call.args),
          });
          return;
        }
        refusals.set(call.id, reason);
        onRefusal?.(
          new Error(`Refused a worker call of "${call.name}": ${reason}`)
        );
        if (hooks?.hasHookFor('PermissionDenied', identity.runId) !== true)
          return;
        void executeHooks({
          registry: hooks,
          input: {
            hook_event_name: 'PermissionDenied',
            runId: identity.runId,
            threadId,
            executingAgentId: identity.agentId,
            toolName: call.name,
            toolInput: call.args,
            toolUseId: call.id,
            reason,
            ...(call.inputResponse?.state != null && {
              inputState: call.inputResponse.state,
            }),
          },
          sessionId: identity.runId,
          matchQuery: call.name,
        }).catch(() => undefined);
      });
      return refusals;
    },
    record: (results): void => {
      for (const { toolCallId, inputRequired } of results) {
        const call = sent.get(toolCallId);
        if (call != null && inputRequired != null)
          asking.set(toolCallId, {
            ...call,
            words: decodeSdkValue(encodeSdkValue(inputRequired.request)) as Args,
          });
        else asking.delete(toolCallId);
        sent.delete(toolCallId);
      }
    },
    confirm: (payload): boolean => {
      if (!isToolInputInterrupt(payload)) return true;
      /** Without what was shown, the same pause may come back unanswered. */
      if (resume != null && pause == null) return true;
      return payload.requests.every((request) => {
        if (!names.has(request.name)) return true;
        const asked = asking.get(request.tool_call_id);
        return (
          asked?.name === request.name &&
          same(request.name, asked.args, request.arguments) &&
          isSame(asked.words, request.request)
        );
      });
    },
  };
}

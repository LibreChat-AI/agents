import { GraphRecursionError } from '@langchain/langgraph';
import type { SubagentHostArgs } from '@/types/graph';
import {
  SubagentSettlementBindingError,
  SubagentDefinitionBindingError,
  SubagentInvocationBindingError,
  SubagentExecutionInvalidatedError,
} from './SubagentExecutionRegistry';
import { describeCodeApiError } from '@/tools/diagnostics';
import { HandoffLimitError } from '@/graphs/handoff';
import { isSubagentHostArgName } from './hostArgs';

/** Which step of child start-up failed: execution identity, then host config resolution. */
export type SubagentResolutionPhase = 'identity' | 'config';

/** Why a host resolver refused a declared host argument value. */
export type SubagentHostArgumentRejection = 'unavailable' | 'not_allowed';

/**
 * Thrown by a lazy resolver to refuse one declared host argument value. The
 * parent model receives a fixed message naming the argument; the value and
 * any error text stay private.
 */
export class SubagentHostArgumentError extends Error {
  readonly argument: string;
  readonly rejection: SubagentHostArgumentRejection;

  constructor(argument: string, rejection: SubagentHostArgumentRejection) {
    super('Subagent host argument was rejected.');
    this.name = 'SubagentHostArgumentError';
    this.argument = argument;
    this.rejection = rejection;
  }
}

/** Safe host-argument refusal retained across the detached delivery boundary. */
export type SubagentHostArgumentFailure = {
  argument: string;
  rejection: SubagentHostArgumentRejection;
};

const SUBAGENT_ERROR_TYPES = [
  ['SubagentHostArgumentError', SubagentHostArgumentError],
  ['SubagentExecutionInvalidatedError', SubagentExecutionInvalidatedError],
  ['SubagentDefinitionBindingError', SubagentDefinitionBindingError],
  ['SubagentInvocationBindingError', SubagentInvocationBindingError],
  ['SubagentSettlementBindingError', SubagentSettlementBindingError],
] as const;

type SubagentErrorLabel =
  | (typeof SUBAGENT_ERROR_TYPES)[number][0]
  | ReturnType<typeof describeCodeApiError>['type'];

const SUBAGENT_RESOLUTION_MESSAGES = {
  workspace_unavailable:
    'Subagent error: Workspace unavailable. Retry later or choose another workspace.',
  agent_unavailable: 'Subagent error: Agent not found or not accessible.',
  model_unavailable: 'Subagent error: Model or provider unavailable.',
  authentication_required:
    'Subagent error: Required tool authentication is incomplete. Complete the sign-in prompt before retrying.',
  tools_unavailable:
    'Subagent error: Required tools are unavailable. Retry later.',
  configuration_changed:
    'Subagent error: Subagent configuration changed. Start a new execution.',
  host_argument_rejected:
    'Subagent error: A requested subagent argument is not available. Omit it to let the host choose, or pass a different value.',
  unknown: 'Subagent error: Unable to initialize the selected subagent.',
} as const;

/** Host classifications accepted at the public failure boundary. */
export type SubagentResolutionCause = keyof typeof SUBAGENT_RESOLUTION_MESSAGES;

export type SubagentResolutionContext = {
  parentRunId: string;
  parentAgentId?: string;
  parentToolCallId?: string;
  threadId?: string;
  childRunId: string;
  childThreadId: string;
  taskId?: string;
};

/** No received error text, writable error names, or stacks enter this payload. */
export type SubagentResolutionDiagnostic = {
  phase: SubagentResolutionPhase;
  subagentType: string;
  aborted: boolean;
  type: SubagentErrorLabel;
  cause: SubagentResolutionCause;
  message: (typeof SUBAGENT_RESOLUTION_MESSAGES)[SubagentResolutionCause];
} & Partial<SubagentResolutionContext>;

/** The original error is private. Return a classification, never error text. */
export type SubagentResolutionFailureHandler = (
  detail: Readonly<SubagentResolutionDiagnostic>,
  error: unknown
) => SubagentResolutionCause | void;

function normalizeResolutionCause(
  cause: SubagentResolutionCause | void
): SubagentResolutionCause {
  return typeof cause === 'string' &&
    Object.hasOwn(SUBAGENT_RESOLUTION_MESSAGES, cause)
    ? cause
    : 'unknown';
}

export function getSubagentResolutionFailureMessage(
  cause: SubagentResolutionCause
): SubagentResolutionDiagnostic['message'] {
  return SUBAGENT_RESOLUTION_MESSAGES[normalizeResolutionCause(cause)];
}

/** Returns a resolver's typed host-argument refusal when its name is safe to show. */
export function getSubagentHostArgumentFailure(
  error: unknown,
  suppliedHostArgs: SubagentHostArgs | undefined
): SubagentHostArgumentFailure | undefined {
  try {
    if (
      !(error instanceof SubagentHostArgumentError) ||
      suppliedHostArgs == null
    ) {
      return undefined;
    }
    const { argument, rejection } = error;
    if (
      typeof argument !== 'string' ||
      !isSubagentHostArgName(argument) ||
      !Object.prototype.hasOwnProperty.call(suppliedHostArgs, argument)
    ) {
      return undefined;
    }
    return {
      argument,
      rejection: rejection === 'unavailable' ? 'unavailable' : 'not_allowed',
    };
  } catch {
    return undefined;
  }
}

/** Model-facing message for a refused host argument. */
export function getSubagentHostArgumentFailureMessage(
  failure: SubagentHostArgumentFailure
): string {
  const { argument } = failure;
  const omit = `Omit "${argument}" to let the host choose, or pass a different value.`;
  return failure.rejection === 'unavailable'
    ? `Subagent error: The requested "${argument}" is unavailable right now. ${omit}`
    : `Subagent error: The requested "${argument}" is not allowed for this subagent. ${omit}`;
}

/** Safe typed failure retained when detached execution crosses the host boundary. */
export class SubagentResolutionError extends Error {
  readonly phase: SubagentResolutionPhase;
  readonly resolutionCause: SubagentResolutionCause;
  readonly hostArgument?: SubagentHostArgumentFailure;

  constructor(
    phase: SubagentResolutionPhase,
    cause: SubagentResolutionCause,
    hostArgument?: SubagentHostArgumentFailure
  ) {
    super(
      hostArgument == null
        ? getSubagentResolutionFailureMessage(cause)
        : getSubagentHostArgumentFailureMessage(hostArgument)
    );
    this.name = 'SubagentResolutionError';
    this.phase = phase;
    this.resolutionCause = normalizeResolutionCause(cause);
    if (hostArgument != null) {
      this.hostArgument = hostArgument;
    }
  }
}

/**
 * A failed detached execution crossing the host boundary. Its message was written
 * by this library or chosen by the host's failure handler, so a host may store it
 * and show it.
 */
export class SubagentExecutionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SubagentExecutionError';
  }
}

/** What a detached task is aborted with when it runs out of time: a failure, not a stop. */
export class SubagentTimeoutError extends SubagentExecutionError {
  constructor() {
    super(SUBAGENT_EXECUTION_MESSAGES.time_limit);
  }
}

function describeSubagentError(error: unknown): SubagentErrorLabel {
  try {
    for (const [label, constructor] of SUBAGENT_ERROR_TYPES) {
      if (error instanceof constructor) {
        return label;
      }
    }
  } catch {
    return 'UndescribableError';
  }
  return describeCodeApiError(error).type;
}

export function logSubagentResolutionFailure(
  phase: SubagentResolutionPhase,
  subagentType: string,
  signal: AbortSignal,
  error: unknown,
  context?: SubagentResolutionContext,
  onResolutionFailure?: SubagentResolutionFailureHandler,
  suppliedHostArgs?: SubagentHostArgs
): SubagentResolutionDiagnostic {
  const detail: SubagentResolutionDiagnostic = {
    ...context,
    phase,
    subagentType,
    aborted: signal.aborted,
    type: describeSubagentError(error),
    cause: 'unknown',
    message: SUBAGENT_RESOLUTION_MESSAGES.unknown,
  };
  const hostArgumentRejected =
    getSubagentHostArgumentFailure(error, suppliedHostArgs) != null;
  if (hostArgumentRejected) {
    detail.cause = 'host_argument_rejected';
    detail.message = SUBAGENT_RESOLUTION_MESSAGES.host_argument_rejected;
  }
  if (onResolutionFailure != null) {
    try {
      const reported = onResolutionFailure(Object.freeze({ ...detail }), error);
      const cause = hostArgumentRejected
        ? detail.cause
        : normalizeResolutionCause(reported);
      return {
        ...detail,
        cause,
        message: getSubagentResolutionFailureMessage(cause),
      };
    } catch {
      // A broken diagnostic sink must not replace or expose the original failure.
    }
  }
  // eslint-disable-next-line no-console
  console.warn('[SubagentExecutor] Subagent resolution failed', detail);
  return detail;
}

/** Why a subagent that had started then failed, as far as its error says. */
export type SubagentExecutionCause =
  | 'refused'
  | 'rate_limited'
  | 'step_limit'
  | 'time_limit'
  | 'unavailable';

const SUBAGENT_EXECUTION_MESSAGES = {
  refused: 'The model provider refused the request.',
  rate_limited: 'The model provider is limiting requests. Try again later.',
  step_limit: 'The subagent reached its step limit before it finished.',
  time_limit: 'Detached subagent task timed out.',
  unavailable: 'The subagent could not complete the request.',
} as const;
/** A child stopped on purpose has not failed. */
const SUBAGENT_STOPPED_MESSAGE = 'The subagent was stopped before it finished.';

const MAX_LOGGED_ERROR_CHARS = 2000;
/** Wrappers keep the request that failed on `cause`; deeper links say little. */
const MAX_FAILURE_CAUSE_DEPTH = 4;

/** No received error text, writable error names, or stacks enter this payload. */
export type SubagentExecutionDiagnostic = {
  subagentType: string;
  cause: SubagentExecutionCause;
  status?: number;
  /** Whether the child was stopped on purpose before the error arrived. */
  aborted: boolean;
  message:
    | (typeof SUBAGENT_EXECUTION_MESSAGES)[SubagentExecutionCause]
    | typeof SUBAGENT_STOPPED_MESSAGE;
} & Partial<SubagentResolutionContext>;

/**
 * The original error is private to the host, which logs it. Returns how the
 * failure reads to the parent model and to observers of the run, or nothing to
 * keep the neutral `message`.
 */
export type SubagentExecutionFailureHandler = (
  detail: Readonly<SubagentExecutionDiagnostic>,
  error: unknown
) => string | void;

type FailedRequest = {
  status?: number;
  statusCode?: number;
  $metadata?: { httpStatusCode?: number };
  response?: { status?: number };
  cause?: FailedRequest;
};

/** The error and its causes, bounded. */
function getFailureChain(error: unknown): FailedRequest[] {
  const chain: FailedRequest[] = [];
  try {
    let failed = error as FailedRequest | null | undefined;
    while (failed != null && chain.length < MAX_FAILURE_CAUSE_DEPTH) {
      chain.push(failed);
      failed = failed.cause;
    }
  } catch {
    // A cause that cannot be read ends the chain.
  }
  return chain;
}

function readStatus(value: unknown): number | undefined {
  return typeof value === 'number' &&
    Number.isInteger(value) &&
    value >= 100 &&
    value <= 599
    ? value
    : undefined;
}

/** Providers keep the HTTP status in different places. */
function getFailureStatus(chain: FailedRequest[]): number | undefined {
  for (const failed of chain) {
    try {
      const status =
        readStatus(failed.status) ??
        readStatus(failed.statusCode) ??
        readStatus(failed.$metadata?.httpStatusCode) ??
        readStatus(failed.response?.status);
      if (status != null) {
        return status;
      }
    } catch {
      // An unreadable link leaves the status to the next one.
    }
  }
  return undefined;
}

function isStepLimit(error: unknown): boolean {
  try {
    return (
      error instanceof GraphRecursionError || error instanceof HandoffLimitError
    );
  } catch {
    return false;
  }
}

function getExecutionCause(
  chain: FailedRequest[],
  status: number | undefined
): SubagentExecutionCause {
  if (chain.some(isStepLimit)) {
    return 'step_limit';
  }
  if (status === 429) {
    return 'rate_limited';
  }
  return status === 400 || status === 413 || status === 422
    ? 'refused'
    : 'unavailable';
}

function getLoggedError(error: unknown): string {
  try {
    const message = error instanceof Error ? error.message : String(error);
    return message.slice(0, MAX_LOGGED_ERROR_CHARS);
  } catch {
    return 'UndescribableError';
  }
}

/**
 * How a failed execution reads wherever it is reported. A provider's text never
 * does unless the host chooses it: without a handler the error goes to the log,
 * without its text while provider text is under protection.
 */
export function describeSubagentExecutionFailure(
  subagentType: string,
  aborted: boolean,
  error: unknown,
  context?: SubagentResolutionContext,
  onExecutionFailure?: SubagentExecutionFailureHandler,
  textProtected = false
): string {
  const chain = getFailureChain(error);
  const status = getFailureStatus(chain);
  const cause =
    error instanceof SubagentTimeoutError
      ? 'time_limit'
      : getExecutionCause(chain, status);
  const detail: SubagentExecutionDiagnostic = {
    ...context,
    subagentType,
    cause,
    aborted,
    ...(status == null ? {} : { status }),
    message: aborted
      ? SUBAGENT_STOPPED_MESSAGE
      : SUBAGENT_EXECUTION_MESSAGES[cause],
  };
  if (onExecutionFailure == null) {
    if (!aborted) {
      // eslint-disable-next-line no-console
      console.warn('[SubagentExecutor] Subagent execution failed', {
        ...detail,
        ...(textProtected
          ? { type: describeSubagentError(error) }
          : { error: getLoggedError(error) }),
      });
    }
    return detail.message;
  }
  try {
    const reported = onExecutionFailure(Object.freeze({ ...detail }), error);
    /** The task store records a time limit's words when it strikes, so they stay. */
    if (
      cause !== 'time_limit' &&
      typeof reported === 'string' &&
      reported.trim() !== ''
    ) {
      return reported;
    }
  } catch {
    // A broken handler must not replace or expose the original failure.
    if (!aborted) {
      // eslint-disable-next-line no-console
      console.warn('[SubagentExecutor] Subagent execution failed', {
        ...detail,
        type: describeSubagentError(error),
      });
    }
  }
  return detail.message;
}

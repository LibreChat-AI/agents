import type { ToolErrorKind } from '@/types/tools';
import { PreparedSubagentError } from '@/tools/preparedSubagents';
import { truncateToolResultContent } from '@/utils/truncation';
import { StreamLimitExceededError } from '@/llm/streamLimits';

export const STOPPED_RUN_TOOL_ERROR =
  'STOP. The user doesn\'t want to proceed with this tool use. ' +
  'The run was stopped; the tool may not have completed, and its effects should not be assumed. ' +
  'STOP what you are doing and wait for the user to tell you how to proceed.';

/** A host result only carries error text, so require the run signal as well. */
function isStoppedRunToolError(
  message: string | undefined,
  signal?: AbortSignal,
  error?: Error
): boolean {
  if (
    signal?.aborted !== true ||
    signal.reason instanceof StreamLimitExceededError ||
    signal.reason instanceof PreparedSubagentError
  ) {
    return false;
  }
  if (
    (error != null && error === signal.reason) ||
    (error instanceof Error &&
      (error.name === 'AbortError' ||
        ('code' in error &&
          (error.code === 'ABORT_ERR' || error.code === 'ERR_CANCELED'))))
  ) {
    return true;
  }
  return (
    message != null &&
    /AbortError|(?:operation|request|stream) was aborted/i.test(message)
  );
}

/** The `errorKind` a thrown tool error declares, so direct tools can classify their failures too. */
export function getToolErrorKind(error: unknown): ToolErrorKind | undefined {
  return error instanceof Error &&
    'errorKind' in error &&
    error.errorKind === 'environment'
    ? 'environment'
    : undefined;
}

/**
 * The model-visible text of a failed tool call. An `environment` failure (capacity, quarantine,
 * an interrupted or expired run) is not the call's fault, so it is not followed by the
 * instruction to fix mistakes; the message itself says what to do next.
 */
export function formatToolErrorContent(
  message: string | undefined,
  maxChars: number,
  signal?: AbortSignal,
  error?: Error,
  kind?: ToolErrorKind
): string {
  if (isStoppedRunToolError(message, signal, error)) {
    return truncateToolResultContent(STOPPED_RUN_TOOL_ERROR, maxChars);
  }
  const content = `Error: ${message ?? 'Unknown error'}`;
  return truncateToolResultContent(
    kind === 'environment' ? content : `${content}\n Please fix your mistakes.`,
    maxChars
  );
}

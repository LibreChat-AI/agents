import { interrupt } from '@langchain/langgraph';
import { AsyncLocalStorageProviderSingleton } from '@langchain/core/singletons';
import type { RunnableConfig } from '@langchain/core/runnables';
import type {
  ToolInputInterruptPayload,
  ToolInputResolution,
} from '@/types/hitl';

/** How often one call may ask, unless `humanInTheLoop.maxToolInputRounds` says otherwise. */
export const DEFAULT_TOOL_INPUT_ROUNDS = 5;

function isRecord(value: unknown): value is Record<string, unknown> {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

/** Whether a resume value answers the pause with this id. */
export function isToolInputResolution(
  value: unknown,
  id: string
): value is ToolInputResolution {
  return (
    isRecord(value) &&
    value.type === 'tool_input' &&
    value.id === id &&
    isRecord(value.answers) &&
    Object.values(value.answers).every(isRecord)
  );
}

/**
 * Pauses the run until the host answers this payload.
 *
 * LangGraph hands resume values back by position. The node may have used some
 * already, for an approval or an earlier round, and does not ask those again.
 * They are passed over here: only a value that names this pause answers it. When
 * none is left, `interrupt()` throws and the run pauses.
 */
export function requestToolInput(
  payload: ToolInputInterruptPayload,
  config: RunnableConfig
): ToolInputResolution['answers'] {
  return AsyncLocalStorageProviderSingleton.runWithConfig(config, () => {
    let value: unknown;
    do {
      value = interrupt<ToolInputInterruptPayload, unknown>(payload);
    } while (!isToolInputResolution(value, payload.id));
    return value.answers;
  });
}

/** What the model reads when a call has asked as often as it may. */
export function toolInputLimitMessage(name: string, rounds: number): string {
  return (
    `Tool "${name}" asked for more input after ${rounds} ` +
    `${rounds === 1 ? 'answer' : 'answers'}, which is the limit. ` +
    'It did not finish. Do not call it again with the same arguments; tell the user what happened.'
  );
}

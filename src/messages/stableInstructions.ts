import { SystemMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type { ManagedRequestOptions } from '@/types/llm';

/** Only the generated message carries the boundary. Keep it out of history and traces. */
const stableInstructions = Symbol.for('@librechat/agents/stableInstructions');

export function markStableInstructions(
  message: SystemMessage,
  stable: string
): void {
  Object.assign(message, { [stableInstructions]: stable });
}

export function supportsStableBreakpoint(
  fields?: ManagedRequestOptions & { model?: string }
): boolean {
  if (
    fields?.firstPartyEndpoint !== true ||
    fields.promptCacheExplicit === true
  ) {
    return false;
  }
  return (
    fields.promptCacheBreakpoint === 'azure-standard' ||
    (fields.promptCacheBreakpoint === 'openai' &&
      /^gpt-5\.6(?:-(?:sol|terra|luna|cyber))?(?:-\d{4}-\d{2}-\d{2})?$/.test(
        fields.model ?? ''
      ))
  );
}

/** Split only for Responses so other transports and token counters retain the original text. */
export function projectStableInstructions(
  messages: BaseMessage[]
): BaseMessage[] {
  const first = messages.at(0);
  if (!first || !(stableInstructions in first)) {
    return messages;
  }
  const stable = first[stableInstructions];
  if (
    typeof stable !== 'string' ||
    typeof first.content !== 'string' ||
    !first.content.startsWith(stable)
  ) {
    return messages;
  }
  const tail = first.content.slice(stable.length);
  const projected = messages.slice();
  projected[0] = new SystemMessage({
    content: [
      {
        type: 'input_text',
        text: stable,
        prompt_cache_breakpoint: { mode: 'explicit' },
      },
      ...(tail ? [{ type: 'input_text', text: tail }] : []),
    ],
  });
  return projected;
}

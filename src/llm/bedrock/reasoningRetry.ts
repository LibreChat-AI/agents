import { AIMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import { ContentTypes, Providers } from '@/common';

const REASONING_REJECTION = /signature|thinking|reasoning|redacted/i;

/**
 * Whether a Bedrock error is the service refusing replayed reasoning (a
 * validation error naming the signature, thinking or reasoning blocks) rather
 * than any other bad request.
 */
export function isReasoningRejection(error: unknown): boolean {
  const failure = error as
    | { name?: string; message?: string; $metadata?: { httpStatusCode?: number } }
    | null
    | undefined;
  if (failure == null || typeof failure !== 'object') {
    return false;
  }
  const rejected =
    failure.name === 'ValidationException' ||
    failure.$metadata?.httpStatusCode === 400;
  return rejected && REASONING_REJECTION.test(failure.message ?? '');
}

/** Signed reasoning block types per provider; only the model that signed them accepts them. */
const SIGNED_REASONING_TYPES: Partial<Record<string, ReadonlySet<string>>> = {
  [Providers.ANTHROPIC]: new Set([ContentTypes.THINKING, 'redacted_thinking']),
  [Providers.BEDROCK]: new Set([ContentTypes.REASONING_CONTENT]),
};

/**
 * The messages without the signed reasoning blocks of `provider`, before
 * `end` when given (default: all of them). The same array when there is none,
 * so a caller can tell a retry would send the same request.
 */
export function stripSignedReasoning(
  messages: BaseMessage[],
  provider: string,
  end = messages.length
): BaseMessage[] {
  const types = SIGNED_REASONING_TYPES[provider];
  if (types == null) {
    return messages;
  }
  let changed = false;
  const stripped: BaseMessage[] = [];
  for (let index = 0; index < messages.length; index++) {
    const message = messages[index];
    if (
      index >= end ||
      message.getType() !== 'ai' ||
      !Array.isArray(message.content)
    ) {
      stripped.push(message);
      continue;
    }
    const aiMessage = message as AIMessage;
    const content = (aiMessage.content as Array<{ type?: string }>).filter(
      (part) => !types.has(part.type ?? '')
    );
    if (content.length === aiMessage.content.length) {
      stripped.push(message);
      continue;
    }
    changed = true;
    if (
      content.length > 0 ||
      (aiMessage.tool_calls?.length ?? 0) > 0 ||
      (aiMessage.invalid_tool_calls?.length ?? 0) > 0
    ) {
      stripped.push(
        new AIMessage({
          ...aiMessage.lc_kwargs,
          content: content as AIMessage['content'],
        })
      );
    }
  }
  return changed ? stripped : messages;
}

/**
 * Bedrock's retry after it rejected replayed reasoning: strips the blocks
 * restored into earlier turns and keeps the current turn's, which the model
 * signed moments ago and which a thinking turn in a tool loop must send back.
 */
export function stripReplayedReasoning(
  messages: BaseMessage[],
  provider: string
): BaseMessage[] {
  let lastHuman = -1;
  for (let index = messages.length - 1; index >= 0; index--) {
    if (messages[index].getType() === 'human') {
      lastHuman = index;
      break;
    }
  }
  return stripSignedReasoning(messages, provider, Math.max(lastHuman, 0));
}

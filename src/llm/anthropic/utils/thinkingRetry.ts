import type {
  AnthropicMessageCreateParams,
  AnthropicStreamingMessageCreateParams,
  AnthropicBeta,
} from '@/llm/anthropic/types';

/** The `block_binding` field is a 400 without this beta header, so they are sent together. */
export const THINKING_BINDING_BETA =
  'thinking-binding-controls-2026-08-01' as AnthropicBeta;

type ThinkingRequest = (
  | AnthropicMessageCreateParams
  | AnthropicStreamingMessageCreateParams
) & { betas?: AnthropicBeta[] };

/** How the API words a 400 for returned thinking, for `block_binding` and for its beta header. */
const REJECTIONS: readonly RegExp[] = [
  /Invalid `?(?:signature|data)`? in `?(?:redacted_)?thinking`? block/,
  /`?thinking`? or `?redacted_thinking`? blocks in the latest assistant message cannot be modified/,
  /block_binding: Extra inputs are not permitted/,
  /thinking-binding-controls-/,
];

export function isThinkingRejection(error: unknown): boolean {
  if (
    !(error instanceof Error) ||
    !('status' in error) ||
    error.status !== 400
  ) {
    return false;
  }
  const { message } = error;
  return REJECTIONS.some((rejection) => rejection.test(message));
}

const isThinkingBlock = ({ type }: { type: string }): boolean =>
  type === 'thinking' || type === 'redacted_thinking';

/**
 * The request without returned thinking and without `block_binding` and its beta. All thinking
 * goes, the current turn's too: each block is bound to the ones before it. The same object when
 * there is nothing to leave out.
 */
export function withoutReturnedThinking<T extends ThinkingRequest>(
  request: T
): T {
  let changed = false;
  const messages: T['messages'] = [];
  for (const message of request.messages) {
    const { role, content } = message;
    if (
      role !== 'assistant' ||
      typeof content === 'string' ||
      !content.some(isThinkingBlock)
    ) {
      messages.push(message);
      continue;
    }
    changed = true;
    const kept = content.filter((block) => !isThinkingBlock(block));
    if (kept.length > 0) {
      messages.push({ ...message, content: kept });
    }
  }
  const { thinking, betas } = request;
  const isBound = thinking != null && 'block_binding' in thinking;
  const hasBeta = betas?.includes(THINKING_BINDING_BETA) === true;
  if (!changed && !isBound && !hasBeta) {
    return request;
  }
  const result = { ...request, messages };
  if (isBound) {
    const { block_binding: _binding, ...unbound } = thinking;
    result.thinking = unbound;
  }
  if (hasBeta) {
    result.betas = betas.filter((beta) => beta !== THINKING_BINDING_BETA);
  }
  return result;
}

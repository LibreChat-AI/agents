import { HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type { ProviderName, TokenCounter } from '@/types';
import {
  cloneToolMessageWithContent,
  shrinkToolResultContent,
} from '@/utils/toolContent';
import { getTurnSafeStarts } from '@/messages/recency';

export const DEFAULT_SUMMARY_OUTPUT_TOKENS = 4_096;
export const DEFAULT_RETAIN_RECENT_TOKENS = 16_000;

export class SummarizationInputTooLargeError extends Error {
  constructor() {
    super('Summarization context exceeds the available token budget');
    this.name = 'SummarizationInputTooLargeError';
  }
}

/** Opens a summary request whose kept history begins mid-turn, which some providers require. */
const OMITTED_OPENING = '[Earlier messages omitted]';

/**
 * The newest part of the head that fits `budget`, cut only where no tool call loses its result.
 * When it begins inside a turn, that turn's user message leads it if both fit, and a short note
 * in its place if not.
 */
function newestFittingHead(
  head: BaseMessage[],
  minimal: BaseMessage[],
  count: TokenCounter,
  budget: number,
  provider: ProviderName
): { messages: BaseMessage[]; omitted: number } {
  const { starts, turnStarts } = getTurnSafeStarts(head, provider);
  const note = new HumanMessage(OMITTED_OPENING);
  const cuts: Array<{ index: number; tokens: number }> = [];
  let tokens = 0;
  for (let i = head.length - 1, next = starts.length - 1; i >= 0; i--) {
    tokens += count(minimal[i]);
    if (tokens > budget) break;
    if (i !== starts[next]) continue;
    cuts.push({ index: i, tokens });
    next--;
  }
  const from = (
    index: number
  ): { messages: BaseMessage[]; omitted: number } => ({
    messages: turnStarts.has(index)
      ? head.slice(index)
      : [note, ...head.slice(index)],
    omitted: index,
  });
  const deepest = cuts.at(-1);
  if (deepest == null) throw new SummarizationInputTooLargeError();
  if (turnStarts.has(deepest.index)) return from(deepest.index);
  const opener = starts.findLast(
    (start) => start < deepest.index && turnStarts.has(start)
  );
  if (opener != null) {
    const room = budget - count(minimal[opener]);
    for (let i = cuts.length - 1; i >= 0; i--) {
      const { index } = cuts[i];
      if (turnStarts.has(index)) return from(index);
      if (cuts[i].tokens <= room) {
        return {
          messages: [head[opener], ...head.slice(index)],
          omitted: index - 1,
        };
      }
    }
  }
  /** Only a cut inside a turn carries the note, so only it must leave room for one. */
  const room = budget - count(note);
  const alone = cuts.findLast(
    (cut) => turnStarts.has(cut.index) || cut.tokens <= room
  );
  if (alone == null) throw new SummarizationInputTooLargeError();
  return from(alone.index);
}

/**
 * Compresses tool output, then omits the tail retained verbatim after compaction. A head that still
 * cannot fit fails, unless `onOmit` accepts leaving its oldest messages out of the summary.
 */
export function boundSummarizationInput({
  messages,
  tokenCounter,
  budget,
  provider,
  requiredHeadLength = messages.length,
  shrink = false,
  onOmit,
}: {
  messages: BaseMessage[];
  tokenCounter: TokenCounter;
  budget: number;
  provider: ProviderName;
  requiredHeadLength?: number;
  shrink?: boolean;
  onOmit?: (omitted: number) => void;
}): BaseMessage[] {
  const counts = new WeakMap<BaseMessage, number>();
  const count = (message: BaseMessage): number => {
    const cached = counts.get(message);
    if (cached != null) return cached;
    const tokens = tokenCounter(message);
    counts.set(message, tokens);
    return tokens;
  };
  if (!Number.isSafeInteger(requiredHeadLength) || requiredHeadLength < 0 || requiredHeadLength > messages.length) {
    throw new SummarizationInputTooLargeError();
  }
  let total = 0;
  for (const message of messages) total += count(message);
  if (!shrink && total <= budget) return messages;
  if (budget <= 0) throw new SummarizationInputTooLargeError();

  const minimal = messages.map((message) => {
    if (!(message instanceof ToolMessage)) return message;
    const result = shrinkToolResultContent(message.content, 0);
    if (!result.changed) return message;
    const candidate = cloneToolMessageWithContent(message, result.content);
    return count(candidate) < count(message) ? candidate : message;
  });
  let minimumTokens = 0;
  let requiredTokens = 0;
  let toolCount = 0;
  let requiredToolCount = 0;
  for (let i = 0; i < messages.length; i++) {
    const tokens = count(minimal[i]);
    minimumTokens += tokens;
    if (messages[i] instanceof ToolMessage) toolCount++;
    if (i < requiredHeadLength) {
      requiredTokens += tokens;
      if (messages[i] instanceof ToolMessage) requiredToolCount++;
    }
  }
  const includesTail = minimumTokens <= budget;
  if (!includesTail && requiredTokens > budget) {
    if (onOmit == null) throw new SummarizationInputTooLargeError();
    const head = newestFittingHead(
      messages.slice(0, requiredHeadLength),
      minimal,
      count,
      budget,
      provider
    );
    onOmit(head.omitted);
    return boundSummarizationInput({
      messages: head.messages,
      tokenCounter: count,
      budget,
      provider,
      shrink,
    });
  }
  const end = includesTail ? messages.length : requiredHeadLength;
  const additionalTokens = budget - (includesTail ? minimumTokens : requiredTokens);
  const maxChars = Math.max(0, Math.floor((additionalTokens * 2) / Math.max(1, includesTail ? toolCount : requiredToolCount)));
  for (const scale of [1, 0.5, 0.25, 0.125, 0]) {
    let tokens = 0;
    const candidate: BaseMessage[] = [];
    for (let i = 0; i < end; i++) {
      const original = messages[i];
      let message = original;
      if (original instanceof ToolMessage) {
        message = minimal[i];
        if (scale > 0) {
          const result = shrinkToolResultContent(original.content, Math.floor(maxChars * scale));
          if (!result.changed) message = original;
          else {
            const compacted = cloneToolMessageWithContent(original, result.content);
            message = count(compacted) < count(original) ? compacted : original;
          }
        }
      }
      tokens += count(message);
      candidate.push(message);
    }
    if (tokens <= budget) return candidate;
  }
  throw new SummarizationInputTooLargeError();
}

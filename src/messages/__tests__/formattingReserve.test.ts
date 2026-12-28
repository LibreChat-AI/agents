import { describe, expect, it } from '@jest/globals';
import {
  SystemMessage,
  HumanMessage,
  AIMessage,
} from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { createPruneMessages } from '@/messages/prune';
import { Providers } from '@/common';

const TOKENS_PER_MESSAGE = 100;
const tokenCounter: t.TokenCounter = () => TOKENS_PER_MESSAGE;

function conversation(turns: number): BaseMessage[] {
  const messages: BaseMessage[] = [];
  for (let i = 0; i < turns; i++) {
    messages.push(
      new HumanMessage(`question ${i}`),
      new AIMessage(`answer ${i}`)
    );
  }
  messages.push(new HumanMessage('latest'));
  return messages;
}

function prune(
  messages: BaseMessage[],
  formattingReserveTokens?: number
): ReturnType<ReturnType<typeof createPruneMessages>> {
  const indexTokenCountMap: Record<string, number> = {};
  for (let i = 0; i < messages.length; i++) {
    indexTokenCountMap[i] = TOKENS_PER_MESSAGE;
  }
  return createPruneMessages({
    startIndex: messages.length,
    provider: Providers.OPENAI,
    tokenCounter,
    maxTokens: 2_000,
    reserveRatio: 0,
    indexTokenCountMap,
    formattingReserveTokens,
  })({ messages });
}

describe('formatting reserve', () => {
  it('packs short of the budget and reports the reserve as remaining', () => {
    const messages = conversation(30);
    const full = prune(messages);
    const reserved = prune(messages, 450);

    expect(reserved.context.length).toBeLessThan(full.context.length);
    expect(reserved.contextBudget).toBe(full.contextBudget);
    expect(reserved.remainingContextTokens).toBeGreaterThanOrEqual(450);
    expect(reserved.context.at(-1)?.content).toBe('latest');
  });

  it('keeps everything when the reserve still fits', () => {
    const messages = conversation(5);
    const result = prune(messages, 450);

    expect(result.context).toHaveLength(messages.length);
    expect(result.messagesToRefine).toHaveLength(0);
  });

  it('prunes a history that fits only without the reserve', () => {
    const messages = conversation(9);
    expect(prune(messages).context).toHaveLength(messages.length);
    expect(prune(messages, 450).context.length).toBeLessThan(messages.length);
  });

  it('reserves headroom when the history starts with a system message', () => {
    const messages = [new SystemMessage('instructions'), ...conversation(30)];
    const full = prune(messages);
    const reserved = prune(messages, 450);

    expect(reserved.context.length).toBeLessThan(full.context.length);
    expect(reserved.context[0]?.getType()).toBe('system');
    expect(reserved.remainingContextTokens).toBeGreaterThanOrEqual(450);
  });
});

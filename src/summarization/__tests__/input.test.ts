import {
  AIMessage,
  HumanMessage,
  ToolMessage,
  mapStoredMessagesToChatMessages,
} from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import {
  boundSummarizationInput,
  SummarizationInputTooLargeError,
} from '../input';
import { projectOpenAIResponsesToolMessageContent } from '@/messages/core';
import { Providers } from '@/common';

const params = { provider: Providers.OPENAI, tokenCounter: () => 10 };

describe('boundSummarizationInput', () => {
  it('does not allocate when the window already fits', () => {
    const messages = [new HumanMessage('question'), new AIMessage('answer')];
    expect(boundSummarizationInput({ ...params, messages, budget: 20 })).toBe(
      messages
    );
  });

  it('keeps the tool exchange when an inline file must be omitted entirely', () => {
    const call = new AIMessage({
      content: '',
      tool_calls: [{ id: 'a', name: 'read', args: {} }],
    });
    const result = new ToolMessage({
      tool_call_id: 'a',
      content: [
        {
          type: 'input_file',
          filename: 'a.pdf',
          file_data: 'data:application/pdf;base64,JVBERg==',
        },
      ],
    });
    const messages = boundSummarizationInput({
      provider: Providers.OPENAI,
      messages: [call, result],
      budget: 2,
      tokenCounter: (message) =>
        message === call || message.content === '' ? 1 : 100,
    });
    expect(messages[0]).toBe(call);
    expect(messages[1]).toMatchObject({ tool_call_id: 'a', content: '' });
  });

  it('preserves admission after a filename-free file is omitted and the summary input is reloaded', () => {
    const result = new ToolMessage({
      tool_call_id: 'a',
      content: [
        {
          type: 'file',
          source_type: 'base64',
          mime_type: 'application/pdf',
          data: 'QUJD',
        },
      ],
      metadata: { source: 'test' },
    });
    const [omitted] = boundSummarizationInput({
      provider: Providers.ANTHROPIC,
      messages: [result],
      budget: 1,
      tokenCounter: (message) => (message.content === '' ? 1 : 100),
    });
    expect(omitted.content).toBe('');
    const stored = JSON.stringify(omitted.toDict());
    expect(stored).not.toContain('QUJD');
    const [restored] = mapStoredMessagesToChatMessages([JSON.parse(stored)]);
    expect((restored as ToolMessage).metadata).toEqual({
      source: 'test',
      omittedResponsesIncompatibleFile: true,
    });
    expect(() => projectOpenAIResponsesToolMessageContent([restored])).toThrow(
      /invalid.*file/i
    );
  });

  it('never removes half of a parallel tool exchange', () => {
    const messages = [
      new HumanMessage('old'),
      new AIMessage('old answer'),
      new HumanMessage('new'),
      new AIMessage({
        content: '',
        tool_calls: [
          { id: 'a', name: 'tool', args: {} },
          { id: 'b', name: 'tool', args: {} },
        ],
      }),
      new ToolMessage({ content: 'a', tool_call_id: 'a' }),
      new ToolMessage({ content: 'b', tool_call_id: 'b' }),
    ];
    expect(() =>
      boundSummarizationInput({ ...params, messages, budget: 40 })
    ).toThrow(SummarizationInputTooLargeError);
    expect(() =>
      boundSummarizationInput({ ...params, messages, budget: 20 })
    ).toThrow(SummarizationInputTooLargeError);
  });

  it('keeps the newest tool exchange even when a final answer follows it', () => {
    const messages = [
      new HumanMessage('old'),
      new AIMessage('old answer'),
      new HumanMessage('new'),
      new AIMessage({
        content: '',
        tool_calls: [{ id: 'a', name: 'tool', args: {} }],
      }),
      new ToolMessage({ content: 'a', tool_call_id: 'a' }),
      new AIMessage('final answer'),
    ];
    expect(() =>
      boundSummarizationInput({ ...params, messages, budget: 10 })
    ).toThrow(SummarizationInputTooLargeError);
  });

  it.each([4, 1])(
    'allocates only residual input tokens to tool output (characters per token: %s)',
    (charactersPerToken) => {
      for (const fixedTokens of [200, 650, 900]) {
        const call = new AIMessage({
          content: '',
          tool_calls: [
            { id: 'latest', name: 'search', args: { query: 'large input' } },
          ],
        });
        const result = new ToolMessage({
          content: 'x'.repeat(10_000),
          tool_call_id: 'latest',
        });
        const messages = [call, result];
        const before = JSON.stringify(messages);
        const count = (message: BaseMessage): number =>
          message instanceof ToolMessage
            ? Math.ceil(String(message.content).length / charactersPerToken) +
              12
            : fixedTokens;
        const counter = jest.fn(count);
        const bounded = boundSummarizationInput({
          provider: Providers.OPENAI,
          messages,
          budget: 1_000,
          tokenCounter: counter,
        });
        expect(
          bounded.reduce((total, message) => total + count(message), 0)
        ).toBeLessThanOrEqual(1_000);
        expect(bounded[0]).toBe(call);
        expect((bounded[1] as ToolMessage).tool_call_id).toBe('latest');
        expect(JSON.stringify(messages)).toBe(before);
        expect(
          counter.mock.calls.filter(([message]) => message === call)
        ).toHaveLength(1);
      }
    }
  );

  it('omits only the retained tail when the complete compactable head fits', () => {
    const messages = [new HumanMessage('old'), new AIMessage('old answer'), new HumanMessage('retained'), new AIMessage('retained answer')];
    expect(boundSummarizationInput({...params, messages, budget: 20, requiredHeadLength: 2})).toEqual(messages.slice(0, 2));
    expect(() => boundSummarizationInput({...params, messages, budget: 10, requiredHeadLength: 2})).toThrow(SummarizationInputTooLargeError);
  });

  it('refuses to drop the newest indivisible user payload', () => {
    const messages = [new HumanMessage('newest')];
    expect(() =>
      boundSummarizationInput({ ...params, messages, budget: 5 })
    ).toThrow(SummarizationInputTooLargeError);
  });
});

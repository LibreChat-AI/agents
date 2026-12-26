import { RunnableLambda } from '@langchain/core/runnables';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import {
  AIMessage,
  AIMessageChunk,
  ChatMessage,
  HumanMessage,
  ToolMessage,
} from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { boundSummarizationInput } from '@/summarization/input';
import { createSummarizeNode } from '@/summarization/node';
import { AgentContext } from '@/agents/AgentContext';
import { FakeChatModel } from '@/llm/fake';
import * as events from '@/utils/events';
import { Providers } from '@/common';
import * as init from '@/llm/init';

const BUDGET = 1_800;
const count: t.TokenCounter = (message) =>
  Math.ceil(JSON.stringify(message.content).length / 4) + 4;

class SummaryModel extends FakeChatModel {
  readonly requests: BaseMessage[][] = [];
  failure?: (attempt: number) => Error | undefined;

  constructor() {
    super({ responses: ['CHECKPOINT'] });
  }

  override async *_streamResponseChunks(
    messages: BaseMessage[]
  ): AsyncGenerator<ChatGenerationChunk> {
    this.requests.push([...messages]);
    const error = this.failure?.(this.requests.length);
    if (error != null) throw error;
    yield new ChatGenerationChunk({
      text: 'CHECKPOINT',
      message: new AIMessageChunk('CHECKPOINT'),
    });
  }
}

/** Twenty turns of roughly 200 tokens each, far more than one summary request holds. */
function turns(): BaseMessage[] {
  return Array.from({ length: 20 }, (_, i) => [
    new HumanMessage({
      id: `question-${i}`,
      content: 'need '.repeat(80),
    }),
    new AIMessage({ id: `answer-${i}`, content: 'done '.repeat(80) }),
  ]).flat();
}

/** One request followed by many tool rounds, so no later user message exists to cut at. */
function rounds(output: string, reasoning: string): BaseMessage[] {
  return [
    new HumanMessage({ id: 'request', content: 'Investigate.' }),
    ...Array.from({ length: 20 }, (_, i) => [
      new AIMessage({
        id: `call-${i}`,
        content: reasoning,
        tool_calls: [{ id: `tool-${i}`, name: 'search', args: {} }],
      }),
      new ToolMessage({
        id: `result-${i}`,
        tool_call_id: `tool-${i}`,
        name: 'search',
        content: output,
      }),
    ]).flat(),
  ];
}

const tail: BaseMessage[] = [
  new HumanMessage({ id: 'latest-question', content: 'What next?' }),
  new AIMessage({ id: 'latest-answer', content: 'Ready.' }),
];

async function compact({
  head,
  reason = 'queued',
  fallbacks,
  summarizationProvider,
  priorSummary,
  instructions = 'Answer briefly.',
  signal,
  model = new SummaryModel(),
  fallback = new SummaryModel(),
}: {
  head: BaseMessage[];
  reason?: t.SummarizationNodeInput['reason'];
  fallbacks?: t.FallbackConfig[];
  summarizationProvider?: Providers;
  priorSummary?: string;
  instructions?: string;
  signal?: AbortSignal;
  model?: SummaryModel;
  fallback?: SummaryModel;
}) {
  const agentContext = AgentContext.fromConfig(
    {
      agentId: 'queued-overflow',
      provider: Providers.OPENAI,
      instructions,
      maxContextTokens: BUDGET,
      clientOptions: {
        model: 'primary',
        ...(fallbacks != null && { fallbacks }),
      } as t.ClientOptions,
      summarizationEnabled: true,
      summarizationConfig: {
        provider: summarizationProvider,
        maxSummaryTokens: 128,
        retainRecent: { turns: 1 },
      },
    },
    count
  );
  await agentContext.tokenCalculationPromise;
  if (priorSummary != null) {
    agentContext.setSummary(priorSummary, 10, { precedesMessages: true });
  }
  jest
    .spyOn(init, 'initializeModel')
    .mockImplementation(({ clientOptions }) =>
      (clientOptions as { model?: string }).model === 'fallback'
        ? fallback
        : model
    );
  const logs = jest.spyOn(events, 'emitAgentLog');
  const closed: string[] = [];
  const contentData: t.RunStep[] = [];
  const node = RunnableLambda.from(
    createSummarizeNode({
      agentContext,
      graph: {
        contentData,
        contentIndexMap: new Map<string, number>(),
        isMultiAgent: false,
        dispatchRunStep: async (step: t.RunStep): Promise<void> => {
          contentData.push(step);
        },
        dispatchRunStepCompleted: async (): Promise<void> => {},
        closeRunStep: async (_id: string, status: string): Promise<void> => {
          closed.push(status);
        },
      },
      generateStepId: () => ['summary-step', 0],
    })
  );
  const messages = [...head, ...tail];
  const result = await node.invoke(
    {
      messages,
      summarizationRequest: {
        agentId: agentContext.agentId,
        reason,
        remainingContextTokens: 0,
        allowSummarization: true,
        windowMessages: messages,
        ...(reason === 'queued' && { queuedTailStartIndex: head.length }),
      },
    },
    { signal }
  );
  const problems = logs.mock.calls.filter(
    ([, level]) => level === 'warn' || level === 'error'
  );
  return { agentContext, model, fallback, result, closed, problems };
}

/** The stored messages in a request, without the prefix and instruction the summarizer adds. */
function sent(model: SummaryModel, attempt = 0): BaseMessage[] {
  return model.requests[attempt].filter((message) => message.id != null);
}

function ids(messages: BaseMessage[]): Array<string | undefined> {
  return messages.map((message) => message.id);
}

function size(messages: BaseMessage[]): number {
  return messages.reduce((total, message) => total + count(message), 0);
}

function expectPairedCalls(messages: BaseMessage[]): void {
  const called = new Set<string | undefined>();
  for (const message of messages) {
    if (message instanceof AIMessage) {
      for (const call of message.tool_calls ?? []) called.add(call.id);
    }
    if (message instanceof ToolMessage) {
      expect(called).toContain(message.tool_call_id);
    }
  }
}

afterEach(() => {
  jest.restoreAllMocks();
});

describe('queued compaction of a history larger than one summary request', () => {
  it('summarizes the newest turns that fit and says once what was left out', async () => {
    const head = turns();
    const { agentContext, model, result, closed, problems } = await compact({
      head,
      priorSummary: 'EARLIER_CHECKPOINT',
    });

    expect(model.requests).toHaveLength(1);
    const history = sent(model);
    expect(history[0]).toBeInstanceOf(HumanMessage);
    expect(ids(history)).toEqual(ids(head.slice(-history.length)));
    expect(history.length).toBeGreaterThan(2);
    expect(history.length).toBeLessThan(head.length);
    expect(size(model.requests[0])).toBeLessThanOrEqual(BUDGET);
    expect(JSON.stringify(model.requests[0])).toContain('EARLIER_CHECKPOINT');
    expect(result.messages?.slice(1)).toEqual(tail);
    expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
    expect(closed).toEqual([]);
    expect(problems).toHaveLength(1);
    expect(problems[0][1]).toBe('warn');
    expect(problems[0][4]).toEqual({
      omittedMessages: head.length - history.length,
      summarizedMessages: history.length,
    });
  });

  it('cuts inside one long turn only between a tool round and the next', async () => {
    const head = rounds('found', 'thinking '.repeat(40));
    const { model, result } = await compact({ head });

    const history = sent(model);
    expect(history[0].id).toBe('request');
    expect(history[1]).toBeInstanceOf(AIMessage);
    expect(history.at(-1)?.id).toBe('result-19');
    expect(history.length).toBeLessThan(head.length);
    expectPairedCalls(history);
    expect(result.messages?.slice(1)).toEqual(tail);
  });

  it('keeps the newest rounds when the message that opened the turn is too large', async () => {
    const head = rounds('found', 'thinking '.repeat(40));
    head[0] = new HumanMessage({
      id: 'request',
      content: 'spec '.repeat(3_000),
    });
    const { model } = await compact({ head });

    const history = sent(model);
    expect(history[0]).toBeInstanceOf(AIMessage);
    expect(history.at(-1)?.id).toBe('result-19');
    expectPairedCalls(history);
    /** The request still opens on a user turn, which some providers require. */
    const opening = model.requests[0].find(
      (message) => message.getType() !== 'system'
    );
    expect(opening).toBeInstanceOf(HumanMessage);
  });

  it('is not blocked by an old tool call that never got a result', async () => {
    const head = [
      new HumanMessage({ id: 'old-question', content: 'Search.' }),
      new AIMessage({
        id: 'old-call',
        content: '',
        tool_calls: [{ id: 'orphan', name: 'search', args: {} }],
      }),
      ...turns(),
    ];
    const { agentContext, model } = await compact({ head });

    expect(sent(model).at(-1)?.id).toBe('answer-19');
    expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
  });

  it('counts a generic message with the user role as the start of a turn', async () => {
    const head = turns().map((message) =>
      message instanceof HumanMessage
        ? new ChatMessage({
          id: message.id,
          role: 'user',
          content: message.content,
        })
        : message
    );
    head.unshift(new HumanMessage({ id: 'first', content: 'Start.' }));
    const { model } = await compact({ head });

    const history = sent(model);
    expect(history[0].id).toMatch(/^question-/);
    expect(ids(history)).toEqual(ids(head.slice(-history.length)));
  });

  it('leaves nothing out when shortening tool output is enough', async () => {
    const head = rounds('evidence '.repeat(400), 'ok');
    const { model, problems } = await compact({ head });

    expect(ids(sent(model))).toEqual(ids([...head, ...tail]));
    expect(problems).toEqual([]);
  });

  it('fits a summarizer on another provider the same way', async () => {
    const head = turns();
    const { model, agentContext } = await compact({
      head,
      summarizationProvider: Providers.ANTHROPIC,
    });

    expect(model.requests).toHaveLength(1);
    expect(ids(sent(model))).toContain('answer-19');
    expect(ids(sent(model))).not.toContain('question-0');
    expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
  });

  it('drops more when the provider rejects the part that fit the budget', async () => {
    const model = new SummaryModel();
    model.failure = (attempt) =>
      attempt === 1 ? new Error('maximum context length exceeded') : undefined;
    const { agentContext } = await compact({ head: turns(), model });

    expect(model.requests).toHaveLength(2);
    expect(sent(model, 1).length).toBeLessThan(sent(model).length);
    expect(sent(model, 1).at(-1)?.id).toBe('answer-19');
    expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
  });

  it('gives a fallback with a larger window the whole history first', async () => {
    const head = turns();
    const { model, fallback } = await compact({
      head,
      fallbacks: [
        {
          provider: Providers.OPENAI,
          maxContextTokens: 100_000,
          clientOptions: { model: 'fallback' },
        },
      ],
    });

    expect(model.requests).toHaveLength(0);
    expect(ids(sent(fallback))).toEqual(expect.arrayContaining(ids(head)));
  });

  it('summarizes what fits when the larger fallback fails', async () => {
    const fallback = new SummaryModel();
    fallback.failure = () => new Error('Unavailable');
    const window = (maxContextTokens: number): t.FallbackConfig => ({
      provider: Providers.OPENAI,
      maxContextTokens,
      clientOptions: { model: 'fallback' },
    });
    const { agentContext, model } = await compact({
      head: turns(),
      fallback,
      fallbacks: [window(100_000), window(900)],
    });

    expect(fallback.requests).toHaveLength(1);
    expect(model.requests).toHaveLength(1);
    expect(sent(model).at(-1)?.id).toBe('answer-19');
    expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
  });

  it('lets a middle fallback summarize what fits when everything else fails', async () => {
    const model = new SummaryModel();
    model.failure = () => new Error('Unavailable');
    const fallback = new SummaryModel();
    fallback.failure = () =>
      size(fallback.requests.at(-1) ?? []) > 3_000
        ? new Error('Unavailable')
        : undefined;
    const window = (maxContextTokens: number): t.FallbackConfig => ({
      provider: Providers.OPENAI,
      maxContextTokens,
      clientOptions: { model: 'fallback' },
    });
    const { agentContext } = await compact({
      head: turns(),
      model,
      fallback,
      fallbacks: [window(3_000), window(100_000)],
    });

    expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
  });

  it('lets a small fallback summarize when a slightly larger one is down', async () => {
    const model = new SummaryModel();
    model.failure = () => new Error('Unavailable');
    const fallback = new SummaryModel();
    fallback.failure = () =>
      size(fallback.requests.at(-1) ?? []) > 900
        ? new Error('Unavailable')
        : undefined;
    const window = (maxContextTokens: number): t.FallbackConfig => ({
      provider: Providers.OPENAI,
      maxContextTokens,
      clientOptions: { model: 'fallback' },
    });
    const { agentContext } = await compact({
      head: turns(),
      model,
      fallback,
      fallbacks: [window(900), window(1_200)],
    });

    expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
  });

  it('uses a smaller fallback when the history fits but the larger ones are down', async () => {
    const model = new SummaryModel();
    model.failure = () => new Error('Unavailable');
    const fallback = new SummaryModel();
    fallback.failure = () =>
      size(fallback.requests.at(-1) ?? []) > 900
        ? new Error('Unavailable')
        : undefined;
    const window = (maxContextTokens: number): t.FallbackConfig => ({
      provider: Providers.OPENAI,
      maxContextTokens,
      clientOptions: { model: 'fallback' },
    });
    const { agentContext } = await compact({
      /** Fits the primary's window whole, but not the small fallback's. */
      head: turns().slice(-12),
      model,
      fallback,
      fallbacks: [window(900), window(100_000)],
    });

    expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
  });

  it('asks each model once when none was refused for size', async () => {
    const down = (): Error => new Error('Unavailable');
    const model = new SummaryModel();
    model.failure = down;
    const fallback = new SummaryModel();
    fallback.failure = down;
    const { result } = await compact({
      head: turns().slice(-12),
      model,
      fallback,
      fallbacks: [
        {
          provider: Providers.OPENAI,
          maxContextTokens: 100_000,
          clientOptions: { model: 'fallback' },
        },
      ],
    });

    expect(result.messages).toBeUndefined();
    expect(model.requests).toHaveLength(1);
    expect(fallback.requests).toHaveLength(1);
  });

  it('keeps a turn that fills the budget exactly and needs no opening note', () => {
    const head = turns();
    const newest = head.slice(-2);
    const omitted: number[] = [];
    const bounded = boundSummarizationInput({
      messages: head,
      tokenCounter: count,
      budget: size(newest),
      provider: Providers.OPENAI,
      onOmit: (dropped: number): void => {
        omitted.push(dropped);
      },
    });

    expect(ids(bounded)).toEqual(ids(newest));
    expect(omitted).toEqual([head.length - 2]);
  });

  it('keeps the history when not even the newest message fits', async () => {
    const head = turns();
    head.push(
      new HumanMessage({ id: 'oversized', content: 'paste '.repeat(3_000) })
    );
    const { model, result, closed } = await compact({ head });

    expect(model.requests).toHaveLength(0);
    expect(result.messages).toBeUndefined();
    expect(closed).toEqual(['failed']);
  });

  it('never separates a tool call from a result carried by a user message', async () => {
    const head: BaseMessage[] = [
      new HumanMessage({ id: 'request', content: 'Investigate.' }),
      ...Array.from({ length: 20 }, (_, i) => [
        new AIMessage({
          id: `call-${i}`,
          content: [
            { type: 'text', text: 'thinking '.repeat(40) },
            { type: 'tool_use', id: `tool-${i}`, name: 'search', input: {} },
          ],
        }),
        new HumanMessage({
          id: `result-${i}`,
          content: [
            { type: 'tool_result', tool_use_id: `tool-${i}`, content: 'found' },
          ],
        }),
      ]).flat(),
    ];
    const { model } = await compact({ head });

    const history = sent(model);
    expect(history[0].id).toBe('request');
    expect(history[1].id).toMatch(/^call-/);
    expect(history.at(-1)?.id).toBe('result-19');
    expect(history.length % 2).toBe(1);
  });

  it('keeps the history rather than cut where a result shares its message with text', async () => {
    const head: BaseMessage[] = [
      new HumanMessage({ id: 'request', content: 'Investigate.' }),
      ...Array.from({ length: 20 }, (_, i) => [
        new AIMessage({
          id: `call-${i}`,
          content: [
            { type: 'text', text: 'thinking '.repeat(40) },
            { type: 'tool_use', id: `tool-${i}`, name: 'search', input: {} },
          ],
        }),
        new HumanMessage({
          id: `result-${i}`,
          content: [
            { type: 'tool_result', tool_use_id: `tool-${i}`, content: 'found' },
            { type: 'text', text: 'Weigh this.' },
          ],
        }),
      ]).flat(),
    ];
    const { model, result } = await compact({ head });

    expect(model.requests).toHaveLength(0);
    expect(result.messages).toBeUndefined();
  });

  it('does not open a turn on messages sent between a call and its result', async () => {
    const head = rounds('found', 'thinking '.repeat(40)).flatMap((message) =>
      message instanceof ToolMessage
        ? [
          ...['first', 'second'].map(
            (order) =>
              new HumanMessage({
                id: `${order}-steer-${message.tool_call_id}`,
                content: 'focus '.repeat(10),
              })
          ),
          message,
        ]
        : [message]
    );
    const { model } = await compact({ head });

    const history = sent(model);
    expect(history[1].id).toMatch(/^call-/);
    expectPairedCalls(history);
  });

  it('gives a later fallback the whole history before an earlier one drops from it', async () => {
    const model = new SummaryModel();
    model.failure = () => new Error('Unavailable');
    const head = turns().slice(-12);
    const window = (maxContextTokens: number): t.FallbackConfig => ({
      provider: Providers.OPENAI,
      maxContextTokens,
      contextBudgetMode: 'input',
      clientOptions: { model: 'fallback' },
    });
    const { fallback, agentContext } = await compact({
      head,
      model,
      fallbacks: [window(900), window(1_700)],
    });

    expect(ids(sent(fallback))).toEqual(expect.arrayContaining(ids(head)));
    expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
  });

  it('prefers the whole primary window over a smaller fallback', async () => {
    const head = turns();
    const { model, fallback } = await compact({
      head,
      fallbacks: [
        {
          provider: Providers.OPENAI,
          maxContextTokens: 900,
          clientOptions: { model: 'fallback' },
        },
      ],
    });

    expect(model.requests).toHaveLength(1);
    expect(sent(model).at(-1)?.id).toBe('answer-19');
    expect(fallback.requests).toHaveLength(0);
  });

  it('skips a small fallback for a later one that holds the whole history', async () => {
    const head = turns();
    const window = (maxContextTokens: number): t.FallbackConfig => ({
      provider: Providers.OPENAI,
      maxContextTokens,
      clientOptions: { model: 'fallback' },
    });
    const { model, fallback } = await compact({
      head,
      fallbacks: [window(900), window(100_000)],
    });

    expect(model.requests).toHaveLength(0);
    expect(fallback.requests).toHaveLength(1);
    expect(ids(sent(fallback))).toEqual(expect.arrayContaining(ids(head)));
  });

  it('says nothing was left out when no summary came of it', async () => {
    const model = new SummaryModel();
    model.failure = () => new Error('Unavailable');
    const { problems, result } = await compact({
      head: turns(),
      model,
      fallbacks: [
        {
          provider: Providers.OPENAI,
          maxContextTokens: 900,
          clientOptions: { model: 'primary' },
        },
      ],
    });

    expect(result.messages).toBeUndefined();
    expect(problems.map((problem) => problem[3])).not.toContain(
      'Older messages did not fit one summary request and are not in the summary'
    );
  });

  it('skips the summary when the instructions fill the budget alone', async () => {
    const { model, result, problems } = await compact({
      head: turns(),
      instructions: 'rule '.repeat(2_000),
    });

    expect(model.requests).toHaveLength(0);
    expect(result.messages).toBeUndefined();
    expect(problems.map((problem) => problem[3])).toEqual([
      expect.stringContaining('instructions exceed context budget'),
    ]);
  });

  it('stops without another attempt or a partial summary', async () => {
    const controller = new AbortController();
    const model = new SummaryModel();
    model.failure = () => {
      controller.abort();
      return new Error('Stopped');
    };

    await expect(
      compact({ head: turns(), model, signal: controller.signal })
    ).rejects.toThrow();

    expect(model.requests).toHaveLength(1);
    expect(events.emitAgentLog).not.toHaveBeenCalledWith(
      expect.anything(),
      'warn',
      expect.anything(),
      'Older messages did not fit one summary request and are not in the summary',
      expect.anything(),
      expect.anything()
    );
  });

  it.each(['manual', 'trigger', 'overflow'] as const)(
    'still keeps a %s window whole or not at all',
    async (reason) => {
      const { model, result, closed } = await compact({
        head: turns(),
        reason,
      });

      expect(model.requests).toHaveLength(0);
      expect(result.messages).toBeUndefined();
      expect(closed).toEqual(['failed']);
    }
  );
});

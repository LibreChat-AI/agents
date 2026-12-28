import { ChatGenerationChunk } from '@langchain/core/outputs';
import { AIMessageChunk, HumanMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { createSummarizeNode } from '@/summarization/node';
import { AgentContext } from '@/agents/AgentContext';
import { FakeChatModel } from '@/llm/fake';
import * as events from '@/utils/events';
import { Providers } from '@/common';
import * as init from '@/llm/init';

const count: t.TokenCounter = (message) =>
  Math.ceil(JSON.stringify(message.content).length / 4) + 4;

class SummaryModel extends FakeChatModel {
  constructor() {
    super({ responses: ['CHECKPOINT'] });
  }

  override async *_streamResponseChunks(): AsyncGenerator<ChatGenerationChunk> {
    yield new ChatGenerationChunk({
      text: 'CHECKPOINT',
      message: new AIMessageChunk('CHECKPOINT'),
    });
  }
}

/** The output limit that a summary request is sent with. */
async function summaryLimit({
  provider,
  options,
  config = {},
  maxContextTokens = 129_200,
}: {
  provider: Providers;
  options: t.ClientOptions;
  config?: t.SummarizationConfig;
  maxContextTokens?: number;
}): Promise<number | undefined> {
  const agentContext = AgentContext.fromConfig(
    {
      agentId: 'agent',
      provider,
      clientOptions: options,
      maxContextTokens,
      summarizationEnabled: true,
      summarizationConfig: {
        prompt: 'Write a checkpoint.',
        retainRecent: { turns: 0 },
        ...config,
      },
    },
    count
  );
  jest.spyOn(events, 'safeDispatchCustomEvent').mockResolvedValue(undefined);
  const initialize = jest
    .spyOn(init, 'initializeModel')
    .mockImplementation(() => new SummaryModel());
  const node = createSummarizeNode({
    agentContext,
    graph: {
      contentData: [] as t.RunStep[],
      contentIndexMap: new Map<string, number>(),
      isMultiAgent: false,
      dispatchRunStep: async (): Promise<void> => {},
      dispatchRunStepCompleted: async (): Promise<void> => {},
      closeRunStep: async (): Promise<void> => {},
    },
    generateStepId: () => ['summary', 0],
  });
  const messages = [new HumanMessage('Visible history')];
  await node(
    {
      messages,
      summarizationRequest: {
        agentId: 'agent',
        remainingContextTokens: 0,
        windowMessages: messages,
      },
    },
    {}
  );
  expect(agentContext.getSummaryText()).toBe('CHECKPOINT');
  const sent = initialize.mock.lastCall?.[0].clientOptions as {
    maxTokens?: number;
    maxOutputTokens?: number;
  };
  return sent.maxOutputTokens ?? sent.maxTokens;
}

afterEach(() => jest.restoreAllMocks());

describe('a Claude model with adaptive thinking on', () => {
  const agents = [
    {
      provider: Providers.ANTHROPIC,
      options: {
        model: 'claude-opus-5-6',
        thinking: { type: 'adaptive' as const },
      },
    },
    {
      provider: Providers.ANTHROPIC,
      options: {
        model: 'claude-opus-4-8',
        thinking: { type: 'adaptive' as const },
      },
    },
    {
      provider: Providers.BEDROCK,
      options: {
        model: 'us.anthropic.claude-haiku-5-5',
        additionalModelRequestFields: { thinking: { type: 'adaptive' } },
      },
    },
  ];

  it.each(agents)(
    'gets room to think when the agent has a low limit: %j',
    async ({ provider, options }) => {
      for (const maxTokens of [2_000, 5_000]) {
        expect(
          await summaryLimit({ provider, options: { ...options, maxTokens } })
        ).toBe(12_288);
      }
      expect(
        await summaryLimit({
          provider,
          options: { ...options, maxTokens: 500 },
          maxContextTokens: 3_200,
        })
      ).toBe(320 + 800);
    }
  );

  it.each(agents)(
    'keeps a higher limit of the agent and a limit set for summaries: %j',
    async ({ provider, options }) => {
      expect(
        await summaryLimit({
          provider,
          options: { ...options, maxTokens: 64_000 },
        })
      ).toBe(64_000);
      expect(
        await summaryLimit({
          provider,
          options: { ...options, maxTokens: 2_000 },
          config: { maxSummaryTokens: 1024 },
        })
      ).toBe(1024);
    }
  );
});

describe('a model that thinks without being asked to', () => {
  it.each([
    [Providers.BEDROCK, 'us.anthropic.claude-haiku-5-5'],
    [Providers.ANTHROPIC, 'claude-opus-5-6'],
    [Providers.ANTHROPIC, 'claude-sonnet-5'],
    [Providers.OPENROUTER, 'anthropic/claude-fable-5.2'],
    [Providers.OPENAI, 'gpt-5.6-luna'],
    [Providers.GOOGLE, 'gemini-2.5-flash'],
    [Providers.GOOGLE, 'gemini-helium'],
    [Providers.OPENROUTER, 'google/gemini-helium'],
  ])(
    'gets room to think on top of the summary: %s %s',
    async (provider, model) => {
      expect(await summaryLimit({ provider, options: { model } })).toBe(12_288);
      expect(
        await summaryLimit({
          provider,
          options: { model },
          maxContextTokens: 3_200,
        })
      ).toBe(320 + 800);
    }
  );

  it.each([
    [Providers.BEDROCK, 'us.anthropic.claude-haiku-4-5-20251001-v1:0'],
    [Providers.ANTHROPIC, 'claude-opus-4-8'],
    [Providers.OPENAI, 'gpt-4.1'],
    [Providers.OPENAI, 'gpt-5.4'],
    [Providers.GOOGLE, 'gemini-2.0-flash'],
  ])(
    'leaves the limit of other models alone: %s %s',
    async (provider, model) => {
      expect(await summaryLimit({ provider, options: { model } })).toBe(4_096);
    }
  );

  it.each([
    {
      provider: Providers.BEDROCK,
      options: {
        model: 'us.anthropic.claude-haiku-5-5',
        additionalModelRequestFields: { thinking: { type: 'disabled' } },
      },
    },
    {
      provider: Providers.OPENAI,
      options: {
        model: 'gpt-5.6-luna',
        reasoning: { effort: 'none' as const },
      },
    },
    {
      provider: Providers.GOOGLE,
      options: {
        model: 'gemini-2.5-flash',
        thinkingConfig: { thinkingBudget: 0 },
      },
    },
  ])('gets no extra room when thinking is off: %j', async (options) => {
    expect(await summaryLimit(options)).toBe(4_096);
  });

  it('keeps an explicit limit', async () => {
    expect(
      await summaryLimit({
        provider: Providers.BEDROCK,
        options: { model: 'us.anthropic.claude-haiku-5-5' },
        config: { maxSummaryTokens: 1024 },
      })
    ).toBe(1024);
  });
});

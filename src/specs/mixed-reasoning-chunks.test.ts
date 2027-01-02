import { DynamicStructuredTool } from '@langchain/core/tools';
import { AIMessage, HumanMessage } from '@langchain/core/messages';
import type { UsageMetadata } from '@langchain/core/messages';
import type * as t from '@/types';
import { ChatModelStreamHandler, createContentAggregator } from '@/stream';
import { ContentTypes, GraphEvents, Providers } from '@/common';
import { ModelEndHandler, ToolEndHandler } from '@/events';
import { Run } from '@/run';

type ToolCallDelta = {
  index: number;
  id?: string;
  type?: 'function';
  function: { name?: string; arguments: string };
};

type ReasoningDetail = {
  type: 'reasoning.text' | 'reasoning.encrypted';
  text?: string;
  id?: string;
  data?: string;
  index?: number;
};

type WireDelta = {
  role?: 'assistant';
  content?: string | null;
  reasoning?: string | null;
  reasoning_content?: string | null;
  reasoning_details?: ReasoningDetail[];
  tool_calls?: ToolCallDelta[];
};

type WireUsage = {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
};

type WireChunkSpec = {
  delta: WireDelta;
  finish_reason?: string | null;
  usage?: WireUsage;
};

type WireNonStreamMessage = {
  role: 'assistant';
  content: string | null;
  reasoning?: string | null;
  reasoning_content?: string | null;
  reasoning_details?: ReasoningDetail[];
  tool_calls?: Array<{
    id: string;
    type: 'function';
    function: { name: string; arguments: string };
  }>;
};

type CapturedRequest = {
  stream?: boolean;
  messages?: Array<Record<string, unknown>>;
};

type ChunkCase = {
  name: string;
  provider?: t.ProviderName;
  reasoningKey?: 'reasoning_content' | 'reasoning';
  registerStreamHandler?: boolean;
  disableStreaming?: boolean;
  includeReasoningContent?: boolean;
  withTool?: boolean;
  rounds: Array<WireChunkSpec[] | WireNonStreamMessage>;
  expectedThink: string;
  expectedText: string;
  expectedTypes: string[];
  expectedSavedContent: string;
  expectedSavedReasoning?: string;
  expectedReplayedReasoning?: string;
  expectedUsageTotals?: number[];
  assertReasoningBeforeText?: boolean;
};

type FetchArgs = Parameters<typeof globalThis.fetch>;

const BASE_URL = 'http://vllm.local:8000/v1';

function toSseResponse(chunks: WireChunkSpec[], model: string): Response {
  const lines = chunks.map((spec) => {
    const payload = {
      id: 'chatcmpl-mixed-test',
      object: 'chat.completion.chunk',
      created: 0,
      model,
      choices: [
        {
          index: 0,
          delta: spec.delta,
          finish_reason: spec.finish_reason ?? null,
        },
      ],
      ...(spec.usage != null ? { usage: spec.usage } : {}),
    };
    return `data: ${JSON.stringify(payload)}\n\n`;
  });
  lines.push('data: [DONE]\n\n');
  return new Response(lines.join(''), {
    headers: { 'content-type': 'text/event-stream' },
  });
}

function toJsonResponse(
  message: WireNonStreamMessage,
  model: string,
  usage?: WireUsage
): Response {
  return new Response(
    JSON.stringify({
      id: 'chatcmpl-mixed-nonstream',
      object: 'chat.completion',
      created: 0,
      model,
      choices: [
        {
          index: 0,
          message,
          finish_reason:
            (message.tool_calls?.length ?? 0) > 0 ? 'tool_calls' : 'stop',
        },
      ],
      usage: usage ?? {
        prompt_tokens: 10,
        completion_tokens: 20,
        total_tokens: 30,
      },
    }),
    {
      headers: { 'content-type': 'application/json' },
    }
  );
}

const CASES: ChunkCase[] = [
  {
    name: 'vLLM delta.reasoning mixed chunk in the middle (registered handler)',
    registerStreamHandler: true,
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning: 'Thought 1. ',
            reasoning_content: null,
            content: null,
          },
        },
        {
          delta: {
            reasoning: 'Thought 2.',
            reasoning_content: null,
            content: 'Answer 1.',
          },
        },
        {
          delta: {
            reasoning: null,
            reasoning_content: null,
            content: ' Answer 2.',
          },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'Thought 1. Thought 2.',
    expectedText: 'Answer 1. Answer 2.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: 'Answer 1. Answer 2.',
    expectedSavedReasoning: 'Thought 1. Thought 2.',
    assertReasoningBeforeText: true,
  },
  {
    name: 'delta.reasoning with empty reasoning_content and reasoningKey="reasoning"',
    reasoningKey: 'reasoning',
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning: 'Plan 1. ',
            reasoning_content: '',
            content: '',
          },
        },
        {
          delta: {
            reasoning: 'Plan 2.',
            reasoning_content: '',
            content: 'Final answer.',
          },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'Plan 1. Plan 2.',
    expectedText: 'Final answer.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: 'Final answer.',
    expectedSavedReasoning: 'Plan 1. Plan 2.',
    assertReasoningBeforeText: true,
  },
  {
    name: 'delta.reasoning_content mixed chunk first',
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning_content: 'Opening thought.',
            content: 'Opening ',
          },
        },
        {
          delta: { content: 'answer.' },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'Opening thought.',
    expectedText: 'Opening answer.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: 'Opening answer.',
    expectedSavedReasoning: 'Opening thought.',
    assertReasoningBeforeText: true,
  },
  {
    name: 'delta.reasoning_content mixed chunk last with usage',
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning_content: 'Step 1. ',
          },
        },
        {
          delta: {
            reasoning_content: 'Step 2.',
            content: 'Done.',
          },
          finish_reason: 'stop',
          usage: {
            prompt_tokens: 12,
            completion_tokens: 18,
            total_tokens: 30,
          },
        },
      ],
    ],
    expectedThink: 'Step 1. Step 2.',
    expectedText: 'Done.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: 'Done.',
    expectedSavedReasoning: 'Step 1. Step 2.',
    expectedUsageTotals: [30],
    assertReasoningBeforeText: true,
  },
  {
    name: 'several mixed chunks in a row stay one think part and one text part',
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning: 'Think A. ',
            content: 'Answer A. ',
          },
        },
        {
          delta: {
            reasoning: 'Think B. ',
            content: 'Answer B. ',
          },
        },
        {
          delta: {
            reasoning: 'Think C.',
            content: 'Answer C.',
          },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'Think A. Think B. Think C.',
    expectedText: 'Answer A. Answer B. Answer C.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: 'Answer A. Answer B. Answer C.',
    expectedSavedReasoning: 'Think A. Think B. Think C.',
  },
  {
    name: 'separate reasoning and content chunks keep existing behavior',
    rounds: [
      [
        { delta: { role: 'assistant', reasoning: 'Only think.' } },
        { delta: { content: 'Only answer.' }, finish_reason: 'stop' },
      ],
    ],
    expectedThink: 'Only think.',
    expectedText: 'Only answer.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: 'Only answer.',
    expectedSavedReasoning: 'Only think.',
    assertReasoningBeforeText: true,
  },
  {
    name: 'mixed chunk with reasoning, content, and tool call plus reasoning replay',
    includeReasoningContent: true,
    withTool: true,
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning: 'Need weather. ',
          },
        },
        {
          delta: {
            reasoning: 'Calling tool now.',
            content: 'Checking Berlin.',
            tool_calls: [
              {
                index: 0,
                id: 'call_weather_1',
                type: 'function',
                function: {
                  name: 'get_weather',
                  arguments: '{"city":"Berlin"}',
                },
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
      [
        {
          delta: {
            role: 'assistant',
            reasoning: 'Got 18C.',
            content: ' It is 18C in Berlin.',
          },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'Need weather. Calling tool now.Got 18C.',
    expectedText: 'Checking Berlin. It is 18C in Berlin.',
    expectedTypes: [
      ContentTypes.THINK,
      ContentTypes.TEXT,
      ContentTypes.TOOL_CALL,
      ContentTypes.THINK,
      ContentTypes.TEXT,
    ],
    expectedSavedContent: ' It is 18C in Berlin.',
    expectedSavedReasoning: 'Got 18C.',
    expectedReplayedReasoning: 'Need weather. Calling tool now.',
  },
  {
    name: 'mixed chunk with reasoning and fragmented tool call (no text) plus replay',
    includeReasoningContent: true,
    withTool: true,
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning: 'Look up Berlin. ',
            tool_calls: [
              {
                index: 0,
                id: 'call_weather_2',
                type: 'function',
                function: {
                  name: 'get_weather',
                  arguments: '{"city":',
                },
              },
            ],
          },
        },
        {
          delta: {
            reasoning: 'Wait for result.',
            tool_calls: [
              {
                index: 0,
                function: {
                  arguments: '"Berlin"}',
                },
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
      [
        {
          delta: {
            role: 'assistant',
            content: 'Sunny and 18C.',
          },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'Look up Berlin. Wait for result.',
    expectedText: 'Sunny and 18C.',
    expectedTypes: [
      ContentTypes.THINK,
      ContentTypes.TOOL_CALL,
      ContentTypes.TEXT,
    ],
    expectedSavedContent: 'Sunny and 18C.',
    expectedReplayedReasoning: 'Look up Berlin. Wait for result.',
  },
  {
    name: 'OpenRouter mixed chunk with reasoning_details on final chunk (registered handler)',
    provider: Providers.OPENROUTER,
    reasoningKey: 'reasoning',
    registerStreamHandler: true,
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning_details: [
              { type: 'reasoning.text', text: 'OR thought 1. ', index: 0 },
            ],
          },
        },
        {
          delta: {
            reasoning_details: [
              { type: 'reasoning.text', text: 'OR thought 2.', index: 0 },
            ],
            content: 'OR answer.',
          },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'OR thought 1. OR thought 2.',
    expectedText: 'OR answer.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: 'OR answer.',
    expectedSavedReasoning: 'OR thought 1. OR thought 2.',
    assertReasoningBeforeText: true,
  },
  {
    name: 'OpenRouter consecutive mixed chunks with reasoning_details on final chunk (registered handler)',
    provider: Providers.OPENROUTER,
    reasoningKey: 'reasoning',
    registerStreamHandler: true,
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning_details: [
              { type: 'reasoning.text', text: 'OR A. ', index: 0 },
            ],
            content: 'Ans A. ',
          },
        },
        {
          delta: {
            reasoning_details: [
              { type: 'reasoning.text', text: 'OR B.', index: 0 },
            ],
            content: 'Ans B.',
          },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'OR A. OR B.',
    expectedText: 'Ans A. Ans B.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: 'Ans A. Ans B.',
    expectedSavedReasoning: 'OR A. OR B.',
  },
  {
    name: 'DeepSeek mixed chunk with tool continuation replaying reasoning_content',
    provider: Providers.DEEPSEEK,
    withTool: true,
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning_content: 'DS step 1. ',
          },
        },
        {
          delta: {
            reasoning_content: 'DS step 2.',
            content: 'Calling weather.',
            tool_calls: [
              {
                index: 0,
                id: 'call_ds_1',
                type: 'function',
                function: {
                  name: 'get_weather',
                  arguments: '{"city":"Berlin"}',
                },
              },
            ],
          },
          finish_reason: 'tool_calls',
        },
      ],
      [
        {
          delta: {
            role: 'assistant',
            reasoning_content: 'DS final.',
            content: '18C in Berlin.',
          },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'DS step 1. DS step 2.DS final.',
    expectedText: 'Calling weather.18C in Berlin.',
    expectedTypes: [
      ContentTypes.THINK,
      ContentTypes.TEXT,
      ContentTypes.TOOL_CALL,
      ContentTypes.THINK,
      ContentTypes.TEXT,
    ],
    expectedSavedContent: '18C in Berlin.',
    expectedSavedReasoning: 'DS final.',
    expectedReplayedReasoning: 'DS step 1. DS step 2.',
  },
  {
    name: 'mixed chunk whose text also carries inline <think> tags',
    rounds: [
      [
        {
          delta: {
            role: 'assistant',
            reasoning: 'Structured thought. ',
            content: '<think>Inline thought.</think>Visible answer.',
          },
          finish_reason: 'stop',
        },
      ],
    ],
    expectedThink: 'Structured thought. <think>Inline thought.</think>',
    expectedText: 'Visible answer.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: '<think>Inline thought.</think>Visible answer.',
    expectedSavedReasoning: 'Structured thought. ',
  },
  {
    name: 'non-streamed response with delta-equivalent reasoning + content',
    disableStreaming: true,
    rounds: [
      {
        role: 'assistant',
        reasoning: 'Non-streamed thought.',
        reasoning_content: '',
        content: 'Non-streamed answer.',
      },
    ],
    expectedThink: 'Non-streamed thought.',
    expectedText: 'Non-streamed answer.',
    expectedTypes: [ContentTypes.THINK, ContentTypes.TEXT],
    expectedSavedContent: 'Non-streamed answer.',
    expectedSavedReasoning: 'Non-streamed thought.',
    assertReasoningBeforeText: true,
  },
  {
    name: 'non-streamed response with reasoning, content, and tool call',
    disableStreaming: true,
    includeReasoningContent: true,
    withTool: true,
    rounds: [
      {
        role: 'assistant',
        reasoning: 'Non-streamed plan.',
        reasoning_content: '',
        content: 'Calling weather.',
        tool_calls: [
          {
            id: 'call_ns_1',
            type: 'function',
            function: { name: 'get_weather', arguments: '{"city":"Berlin"}' },
          },
        ],
      },
      {
        role: 'assistant',
        reasoning: 'Non-streamed wrap-up.',
        reasoning_content: '',
        content: '18C in Berlin.',
      },
    ],
    expectedThink: 'Non-streamed plan.Non-streamed wrap-up.',
    expectedText: 'Calling weather.18C in Berlin.',
    expectedTypes: [
      ContentTypes.THINK,
      ContentTypes.TEXT,
      ContentTypes.TOOL_CALL,
      ContentTypes.THINK,
      ContentTypes.TEXT,
    ],
    expectedSavedContent: '18C in Berlin.',
    expectedSavedReasoning: 'Non-streamed wrap-up.',
    expectedReplayedReasoning: 'Non-streamed plan.',
  },
];

describe('mixed reasoning and content stream chunks', () => {
  it.each(CASES)('$name', async (testCase) => {
    const provider = testCase.provider ?? Providers.OPENAI;
    const modelName =
      provider === Providers.DEEPSEEK ? 'deepseek-reasoner' : 'qwen3-thinking';
    const requests: CapturedRequest[] = [];
    let callIndex = 0;

    const fakeFetch = jest.fn<ReturnType<typeof globalThis.fetch>, FetchArgs>(
      async (_input, init) => {
        const parsed = JSON.parse(
          String(init?.body ?? '{}')
        ) as CapturedRequest;
        requests.push(parsed);
        const round =
          testCase.rounds[Math.min(callIndex, testCase.rounds.length - 1)];
        callIndex += 1;
        if (Array.isArray(round)) {
          return toSseResponse(round, modelName);
        }
        return toJsonResponse(round, modelName);
      }
    );

    const getWeather = new DynamicStructuredTool({
      name: 'get_weather',
      description: 'Get weather for a city',
      schema: {
        type: 'object',
        properties: { city: { type: 'string' } },
        required: ['city'],
      },
      func: async (input: unknown): Promise<string> =>
        JSON.stringify({ city: (input as { city?: string }).city, temp_c: 18 }),
    });

    const eventOrder: Array<'think' | 'text'> = [];
    const collectedUsage: UsageMetadata[] = [];
    const { contentParts, aggregateContent } = createContentAggregator();
    const aggregate = (event: GraphEvents, data: t.StreamEventData): void => {
      aggregateContent({
        event,
        data: data as
          | t.RunStep
          | t.MessageDeltaEvent
          | t.ReasoningDeltaEvent
          | t.RunStepDeltaEvent
          | { result: t.ToolEndEvent },
      });
    };

    const customHandlers: Record<string | GraphEvents, t.EventHandler> = {
      ...(testCase.registerStreamHandler === true
        ? { [GraphEvents.CHAT_MODEL_STREAM]: new ChatModelStreamHandler() }
        : {}),
      [GraphEvents.CHAT_MODEL_END]: new ModelEndHandler(collectedUsage),
      [GraphEvents.TOOL_END]: new ToolEndHandler(),
      [GraphEvents.ON_RUN_STEP]: {
        handle: (event: GraphEvents.ON_RUN_STEP, data: t.StreamEventData) =>
          aggregate(event, data),
      },
      [GraphEvents.ON_RUN_STEP_DELTA]: {
        handle: (
          event: GraphEvents.ON_RUN_STEP_DELTA,
          data: t.StreamEventData
        ) => aggregate(event, data),
      },
      [GraphEvents.ON_RUN_STEP_COMPLETED]: {
        handle: (
          event: GraphEvents.ON_RUN_STEP_COMPLETED,
          data: t.StreamEventData
        ) => aggregate(event, data),
      },
      [GraphEvents.ON_REASONING_DELTA]: {
        handle: (
          event: GraphEvents.ON_REASONING_DELTA,
          data: t.StreamEventData
        ) => {
          eventOrder.push('think');
          aggregate(event, data);
        },
      },
      [GraphEvents.ON_MESSAGE_DELTA]: {
        handle: (
          event: GraphEvents.ON_MESSAGE_DELTA,
          data: t.StreamEventData
        ) => {
          eventOrder.push('text');
          aggregate(event, data);
        },
      },
    };

    const llmConfig: Record<string, unknown> = {
      provider,
      model: modelName,
      apiKey: 'test-key',
      streaming: testCase.disableStreaming !== true,
      disableStreaming: testCase.disableStreaming === true,
      streamUsage: testCase.expectedUsageTotals != null,
      maxRetries: 0,
      _lc_stream_delay: 0,
      configuration: {
        baseURL: BASE_URL,
        fetch: fakeFetch,
      },
      ...(testCase.includeReasoningContent === true
        ? { includeReasoningContent: true }
        : {}),
    };

    const run = await Run.create<t.IState>({
      runId: `mixed-reasoning-${testCase.name.slice(0, 24)}`,
      graphConfig: {
        type: 'standard',
        llmConfig: llmConfig as t.LLMConfig,
        ...(testCase.reasoningKey != null
          ? { reasoningKey: testCase.reasoningKey }
          : {}),
        tools: testCase.withTool === true ? [getWeather] : [],
      },
      returnContent: true,
      skipCleanup: true,
      customHandlers,
    });

    const returnedContent = await run.processStream(
      { messages: [new HumanMessage('Solve this step by step')] },
      {
        configurable: { thread_id: `thread-${testCase.name.slice(0, 24)}` },
        version: 'v2',
      }
    );

    const parts = contentParts.filter(
      (part): part is t.MessageContentComplex => part != null
    );
    const think = parts
      .filter((part) => part.type === ContentTypes.THINK)
      .map((part) => (part as t.ReasoningContentText).think)
      .join('');
    const text = parts
      .filter((part) => part.type === ContentTypes.TEXT)
      .map((part) => (part as t.MessageDeltaUpdate).text)
      .join('');

    expect(think).toBe(testCase.expectedThink);
    expect(text).toBe(testCase.expectedText);
    expect(parts.map((part) => part.type)).toEqual(testCase.expectedTypes);

    if (testCase.assertReasoningBeforeText === true) {
      const lastThinkIndex = eventOrder.lastIndexOf('think');
      const firstTextIndex = eventOrder.indexOf('text');
      expect(lastThinkIndex).toBeGreaterThanOrEqual(0);
      expect(firstTextIndex).toBeGreaterThan(lastThinkIndex);
    }

    const aiMessages = (run.getRunMessages() ?? []).filter(
      (message): message is AIMessage => message.getType() === 'ai'
    );
    const lastAi = aiMessages.at(-1);
    expect(lastAi).toBeDefined();
    expect(lastAi?.content).toBe(testCase.expectedSavedContent);
    if (testCase.expectedSavedReasoning != null) {
      const savedReasoning =
        lastAi?.additional_kwargs.reasoning_content ??
        lastAi?.additional_kwargs.reasoning;
      expect(savedReasoning).toBe(testCase.expectedSavedReasoning);
    }

    if (
      testCase.withTool !== true &&
      !testCase.expectedSavedContent.includes('<think>')
    ) {
      expect(returnedContent).toEqual(parts);
    }

    if (testCase.expectedReplayedReasoning != null) {
      expect(requests.length).toBeGreaterThanOrEqual(2);
      const secondRoundAssistant = requests[1]?.messages?.find(
        (msg) => msg.role === 'assistant'
      );
      expect(secondRoundAssistant?.reasoning_content).toBe(
        testCase.expectedReplayedReasoning
      );
    }

    if (testCase.expectedUsageTotals != null) {
      expect(collectedUsage.map((u) => u.total_tokens)).toEqual(
        testCase.expectedUsageTotals
      );
    }
  });
});

import { once } from 'node:events';
import { createServer } from 'node:http';
import { DynamicStructuredTool } from '@langchain/core/tools';
import { ChatGoogleGenerativeAI } from '@langchain/google-genai';
import { AIMessage, HumanMessage } from '@langchain/core/messages';
import type { UsageMetadata } from '@langchain/core/messages';
import type { RequestListener } from 'node:http';
import type * as t from '@/types';
import { ChatModelStreamHandler, createContentAggregator } from '@/stream';
import { ContentTypes, GraphEvents, Providers, StepTypes } from '@/common';
import { ModelEndHandler, ToolEndHandler } from '@/events';
import { ChatVertexAI } from '@/llm/vertexai';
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

type OpenToolContinuationCase = {
  name: string;
  toolCallId: string;
  secondToolCallId: string;
  round1: WireChunkSpec[];
  expectedThink: string;
  expectedText: string;
  expectedLiveTextBeforeCompletion?: string;
};

const OPEN_TOOL_CONTINUATION_CASES: OpenToolContinuationCase[] = [
  {
    name: 'reasoning before first fragment + mixed whitespace continuation stays on open tool step',
    toolCallId: 'call_open_1',
    secondToolCallId: 'call_open_1_b',
    round1: [
      { delta: { role: 'assistant', reasoning: 'a' } },
      {
        delta: {
          tool_calls: [
            {
              index: 0,
              id: 'call_open_1',
              type: 'function',
              function: { name: 'get_weather', arguments: '{"city":' },
            },
          ],
        },
      },
      {
        delta: {
          reasoning: 'b',
          content: '\n',
          tool_calls: [{ index: 0, function: { arguments: '"Berlin"}' } }],
        },
      },
      {
        delta: {
          tool_calls: [
            {
              index: 1,
              id: 'call_open_1_b',
              type: 'function',
              function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
            },
          ],
        },
        finish_reason: 'tool_calls',
      },
    ],
    expectedThink: 'ab',
    expectedText: '\nSunny 18C.',
    expectedLiveTextBeforeCompletion: '\n',
  },
  {
    name: 'no reasoning before first fragment (tokenTypeSwitch undefined) + mixed continuation without text',
    toolCallId: 'call_open_2',
    secondToolCallId: 'call_open_2_b',
    round1: [
      {
        delta: {
          role: 'assistant',
          tool_calls: [
            {
              index: 0,
              id: 'call_open_2',
              type: 'function',
              function: { name: 'get_weather', arguments: '{"city":' },
            },
          ],
        },
      },
      {
        delta: {
          reasoning: 'b',
          content: '',
          tool_calls: [{ index: 0, function: { arguments: '"Berlin"}' } }],
        },
      },
      {
        delta: {
          tool_calls: [
            {
              index: 1,
              id: 'call_open_2_b',
              type: 'function',
              function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
            },
          ],
        },
        finish_reason: 'tool_calls',
      },
    ],
    expectedThink: 'b',
    expectedText: 'Sunny 18C.',
  },
  {
    name: 'no reasoning before first fragment (tokenTypeSwitch undefined) + mixed whitespace continuation',
    toolCallId: 'call_open_3',
    secondToolCallId: 'call_open_3_b',
    round1: [
      {
        delta: {
          role: 'assistant',
          tool_calls: [
            {
              index: 0,
              id: 'call_open_3',
              type: 'function',
              function: { name: 'get_weather', arguments: '{"city":' },
            },
          ],
        },
      },
      {
        delta: {
          reasoning: 'b',
          content: '\n',
          tool_calls: [{ index: 0, function: { arguments: '"Berlin"}' } }],
        },
      },
      {
        delta: {
          tool_calls: [
            {
              index: 1,
              id: 'call_open_3_b',
              type: 'function',
              function: { name: 'get_weather', arguments: '{"city":"Paris"}' },
            },
          ],
        },
        finish_reason: 'tool_calls',
      },
    ],
    expectedThink: 'b',
    expectedText: '\nSunny 18C.',
    expectedLiveTextBeforeCompletion: '\n',
  },
];

describe('mixed reasoning with open tool-call continuation fragments', () => {
  it.each(OPEN_TOOL_CONTINUATION_CASES)('$name', async (testCase) => {
    const rounds: WireChunkSpec[][] = [
      testCase.round1,
      [
        {
          delta: { role: 'assistant', content: 'Sunny 18C.' },
          finish_reason: 'stop',
        },
      ],
    ];
    let roundIndex = 0;
    const fakeFetch = jest.fn<ReturnType<typeof globalThis.fetch>, FetchArgs>(
      async () => {
        const round = rounds[Math.min(roundIndex, rounds.length - 1)];
        roundIndex += 1;
        return toSseResponse(round, 'gpt-4.1');
      }
    );

    const { contentParts, aggregateContent } = createContentAggregator();
    const runSteps: t.RunStep[] = [];
    const stepDeltas: t.RunStepDeltaEvent[] = [];
    const messageStepsWithDeltas = new Set<string>();
    const executedBatches: Array<
      Array<{ id: string; name: string; args: unknown; eager: boolean }>
    > = [];
    let preCompletionParts: Array<t.MessageContentComplex | undefined> | undefined;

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

    const run = await Run.create<t.IState>({
      runId: `open-tool-continuation-${testCase.toolCallId}`,
      graphConfig: {
        type: 'standard',
        agents: [
          {
            agentId: 'agent',
            provider: Providers.OPENAI,
            clientOptions: {
              model: 'gpt-4.1',
              apiKey: 'test-key',
              streaming: true,
              maxRetries: 0,
              _lc_stream_delay: 0,
              configuration: {
                fetch: fakeFetch,
              },
            },
            toolDefinitions: [
              {
                name: 'get_weather',
                description: 'Get weather for a city',
                parameters: {
                  type: 'object',
                  properties: { city: { type: 'string' } },
                  required: ['city'],
                } as unknown as t.JsonSchemaType,
              },
            ],
          },
        ],
      },
      eagerEventToolExecution: { enabled: true },
      returnContent: true,
      skipCleanup: true,
      customHandlers: {
        [GraphEvents.TOOL_END]: new ToolEndHandler(),
        [GraphEvents.ON_RUN_STEP]: {
          handle: (event: GraphEvents.ON_RUN_STEP, data: t.StreamEventData) => {
            runSteps.push(data as t.RunStep);
            aggregate(event, data);
          },
        },
        [GraphEvents.ON_RUN_STEP_DELTA]: {
          handle: (
            event: GraphEvents.ON_RUN_STEP_DELTA,
            data: t.StreamEventData
          ) => {
            stepDeltas.push(data as t.RunStepDeltaEvent);
            aggregate(event, data);
          },
        },
        [GraphEvents.ON_RUN_STEP_COMPLETED]: {
          handle: (
            event: GraphEvents.ON_RUN_STEP_COMPLETED,
            data: t.StreamEventData
          ) => {
            const payload = data as unknown as {
              result: t.ToolEndEvent;
            };
            if (payload.result.tool_call.id === testCase.toolCallId) {
              preCompletionParts ??= structuredClone(contentParts);
            }
            aggregate(event, data);
          },
        },
        [GraphEvents.ON_REASONING_DELTA]: {
          handle: (
            event: GraphEvents.ON_REASONING_DELTA,
            data: t.StreamEventData
          ) => {
            messageStepsWithDeltas.add((data as t.ReasoningDeltaEvent).id);
            aggregate(event, data);
          },
        },
        [GraphEvents.ON_MESSAGE_DELTA]: {
          handle: (
            event: GraphEvents.ON_MESSAGE_DELTA,
            data: t.StreamEventData
          ) => {
            messageStepsWithDeltas.add((data as t.MessageDeltaEvent).id);
            aggregate(event, data);
          },
        },
        [GraphEvents.ON_TOOL_EXECUTE]: {
          handle: (_event, data, _metadata, graph): void => {
            const batch = data as unknown as t.ToolExecuteBatchRequest;
            executedBatches.push(
              batch.toolCalls.map(({ id, name, args }) => ({
                id,
                name,
                args,
                eager: graph?.eagerEventToolExecutions.has(id) === true,
              }))
            );
            batch.resolve(
              batch.toolCalls.map(({ id, args }) => ({
                toolCallId: id,
                status: 'success' as const,
                content: JSON.stringify({
                  city: (args as { city?: string }).city,
                  temp_c: 18,
                }),
              }))
            );
          },
        },
      },
    });

    await run.processStream(
      { messages: [new HumanMessage('Weather in Berlin and Paris?')] },
      {
        configurable: { thread_id: `thread-${testCase.toolCallId}` },
        version: 'v2',
      }
    );

    const toolSteps = runSteps.filter(
      (step) => step.stepDetails.type === StepTypes.TOOL_CALLS
    );
    expect(toolSteps).toHaveLength(2);
    const unnamedToolSteps = toolSteps.filter(
      (step) => ((step.stepDetails as t.ToolCallsDetails).tool_calls?.length ?? 0) === 0
    );
    expect(unnamedToolSteps).toHaveLength(0);
    expect(
      (toolSteps[0].stepDetails as t.ToolCallsDetails).tool_calls
    ).toMatchObject([{ id: testCase.toolCallId, name: 'get_weather' }]);
    expect(
      (toolSteps[1].stepDetails as t.ToolCallsDetails).tool_calls
    ).toMatchObject([{ id: testCase.secondToolCallId, name: 'get_weather' }]);
    expect(stepDeltas.map((delta) => delta.id)).toEqual([
      toolSteps[0].id,
      toolSteps[0].id,
      toolSteps[1].id,
    ]);

    const emptyMessageSteps = runSteps.filter(
      (step) =>
        step.stepDetails.type === StepTypes.MESSAGE_CREATION &&
        !messageStepsWithDeltas.has(step.id)
    );
    expect(emptyMessageSteps).toHaveLength(1);

    expect(preCompletionParts).toBeDefined();
    const firstPreCompletionTool = (preCompletionParts ?? []).find(
      (part): part is t.ToolCallContent =>
        part?.type === ContentTypes.TOOL_CALL &&
        part.tool_call?.id === testCase.toolCallId
    );
    expect(firstPreCompletionTool?.tool_call).toMatchObject({
      id: testCase.toolCallId,
      name: 'get_weather',
      args: '{"city":"Berlin"}',
    });

    if (testCase.expectedLiveTextBeforeCompletion != null) {
      const preText = (preCompletionParts ?? [])
        .filter((part): part is t.MessageDeltaUpdate => part?.type === ContentTypes.TEXT)
        .map((part) => part.text)
        .join('');
      expect(preText).toBe(testCase.expectedLiveTextBeforeCompletion);
    }

    const executedById = new Map(
      executedBatches.flat().map((entry) => [entry.id, entry])
    );
    expect(executedById.get(testCase.toolCallId)).toEqual({
      id: testCase.toolCallId,
      name: 'get_weather',
      args: { city: 'Berlin' },
      eager: true,
    });
    expect(executedById.get(testCase.secondToolCallId)).toEqual({
      id: testCase.secondToolCallId,
      name: 'get_weather',
      args: { city: 'Paris' },
      eager: true,
    });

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
    const trailingHoles = contentParts
      .slice(toolSteps[0].index)
      .filter((part) => part == null);
    expect(trailingHoles).toHaveLength(0);
  });
});

type GeminiWirePart =
  | { thought?: boolean; text: string }
  | {
      functionCall: {
        id?: string;
        name: string;
        args: Record<string, unknown>;
      };
    };

type GeminiWireResponse = {
  candidates: Array<{
    index: number;
    content: { role: 'model'; parts: GeminiWirePart[] };
    finishReason?: string;
  }>;
};

function geminiChunk(
  parts: GeminiWirePart[],
  finishReason?: string
): GeminiWireResponse {
  return {
    candidates: [
      {
        index: 0,
        content: { role: 'model', parts },
        ...(finishReason != null ? { finishReason } : {}),
      },
    ],
  };
}

function fcPart(city: string, id?: string): GeminiWirePart {
  return {
    functionCall: {
      ...(id != null ? { id } : {}),
      name: 'get_weather',
      args: { city },
    },
  };
}

async function withLocalServer(
  handler: RequestListener,
  fn: (baseUrl: string) => Promise<void>
): Promise<void> {
  const server = createServer(handler);
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const address = server.address();
  if (address == null || typeof address === 'string') {
    throw new Error('Missing port');
  }
  try {
    await fn(`http://127.0.0.1:${address.port}/gateway`);
  } finally {
    server.closeAllConnections();
    await new Promise<void>((resolve, reject) => {
      server.close((error) => (error ? reject(error) : resolve()));
    });
  }
}

function summarizeRunSteps(runSteps: t.RunStep[]): Array<Record<string, unknown>> {
  return runSteps.map((step) => {
    if (step.stepDetails.type === StepTypes.MESSAGE_CREATION) {
      return {
        index: step.index,
        type: step.type,
        contentType: step.stepDetails.message_creation.content_type,
      };
    }
    return {
      index: step.index,
      type: step.type,
      toolCalls: (step.stepDetails.tool_calls ?? []).map((call) => ({
        id: call.id,
        name: 'function' in call ? call.function.name : call.name,
      })),
    };
  });
}

describe('Google and Vertex thought + functionCall chunks', () => {
  const makeWeatherTool = (): DynamicStructuredTool =>
    new DynamicStructuredTool({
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

  async function runWithAggregator({
    runId,
    provider,
    llmConfig,
    overrideModel,
  }: {
    runId: string;
    provider: t.ProviderName;
    llmConfig: Record<string, unknown>;
    overrideModel?: t.ChatModel;
  }): Promise<{
    runSteps: t.RunStep[];
    contentParts: Array<t.MessageContentComplex | undefined>;
    warnings: string[];
  }> {
    const warnings: string[] = [];
    const warnSpy = jest
      .spyOn(console, 'warn')
      .mockImplementation((...args: unknown[]) => {
        warnings.push(args.map(String).join(' '));
      });
    try {
      const { contentParts, aggregateContent } = createContentAggregator();
      const runSteps: t.RunStep[] = [];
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

      const run = await Run.create<t.IState>({
        runId,
        graphConfig: {
          type: 'standard',
          llmConfig: { provider, ...llmConfig } as t.LLMConfig,
          tools: [makeWeatherTool()],
        },
        returnContent: true,
        skipCleanup: true,
        customHandlers: {
          [GraphEvents.TOOL_END]: new ToolEndHandler(),
          [GraphEvents.ON_RUN_STEP]: {
            handle: (
              event: GraphEvents.ON_RUN_STEP,
              data: t.StreamEventData
            ) => {
              runSteps.push(data as t.RunStep);
              aggregate(event, data);
            },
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
            ) => aggregate(event, data),
          },
          [GraphEvents.ON_MESSAGE_DELTA]: {
            handle: (
              event: GraphEvents.ON_MESSAGE_DELTA,
              data: t.StreamEventData
            ) => aggregate(event, data),
          },
        },
      });
      if (overrideModel != null && run.Graph != null) {
        run.Graph.overrideModel = overrideModel;
      }

      await run.processStream(
        { messages: [new HumanMessage('Weather in Berlin and Paris?')] },
        { configurable: { thread_id: `thread-${runId}` }, version: 'v2' }
      );

      return { runSteps, contentParts, warnings };
    } finally {
      warnSpy.mockRestore();
    }
  }

  it('CustomChatGoogleGenerativeAI: thought + functionCall chunks match main step shape with no extra holes', async () => {
    const runGoogleRounds = async (
      runId: string,
      rounds: GeminiWireResponse[][]
    ) => {
      let roundIndex = 0;
      let result!: Awaited<ReturnType<typeof runWithAggregator>>;
      await withLocalServer(
        (request, response) => {
          request.resume();
          const round = rounds[Math.min(roundIndex, rounds.length - 1)];
          roundIndex += 1;
          response.writeHead(200, { 'content-type': 'text/event-stream' });
          for (const payload of round) {
            response.write(`data: ${JSON.stringify(payload)}\n\n`);
          }
          response.end();
        },
        async (baseUrl) => {
          result = await runWithAggregator({
            runId,
            provider: Providers.GOOGLE,
            llmConfig: {
              model: 'gemini-2.5-flash',
              apiKey: 'test-key',
              baseUrl,
              _lc_stream_delay: 0,
              maxRetries: 0,
            },
          });
        }
      );
      return result;
    };

    const round2 = [geminiChunk([{ text: 'Google done.' }], 'STOP')];

    const baseline = await runGoogleRounds('google-separate-baseline', [
      [
        geminiChunk([{ thought: true, text: 'T1 ' }]),
        geminiChunk([fcPart('Berlin', 'call_g1')]),
        geminiChunk([fcPart('Paris', 'call_g2')], 'STOP'),
      ],
      round2,
    ]);

    const mixed = await runGoogleRounds('google-mixed-thought-fc', [
      [
        geminiChunk([{ thought: true, text: 'T1 ' }, fcPart('Berlin', 'call_g1')]),
        geminiChunk(
          [{ thought: true, text: 'T2' }, fcPart('Paris', 'call_g2')],
          'STOP'
        ),
      ],
      round2,
    ]);

    expect(mixed.warnings).toEqual([]);
    expect(summarizeRunSteps(mixed.runSteps)).toEqual(
      summarizeRunSteps(baseline.runSteps)
    );
    expect(mixed.contentParts.map((part) => part?.type)).toEqual(
      baseline.contentParts.map((part) => part?.type)
    );
    const think = mixed.contentParts
      .filter((part): part is t.ReasoningContentText => part?.type === ContentTypes.THINK)
      .map((part) => part.think)
      .join('');
    const text = mixed.contentParts
      .filter((part): part is t.MessageDeltaUpdate => part?.type === ContentTypes.TEXT)
      .map((part) => part.text)
      .join('');
    expect(think).toBe('T1 T2');
    expect(text).toBe('Google done.');

    const withText = await runGoogleRounds('google-mixed-thought-text-fc', [
      [
        geminiChunk(
          [
            { thought: true, text: 'T1' },
            { text: 'Checking.' },
            fcPart('Berlin', 'call_g3'),
          ],
          'STOP'
        ),
      ],
      round2,
    ]);
    expect(withText.contentParts.map((part) => part?.type)).toEqual([
      ContentTypes.THINK,
      ContentTypes.TEXT,
      ContentTypes.TOOL_CALL,
      ContentTypes.TEXT,
    ]);
    expect(
      (withText.contentParts[0] as t.ReasoningContentText).think
    ).toBe('T1');
    expect((withText.contentParts[1] as t.MessageDeltaUpdate).text).toBe(
      'Checking.'
    );
  });

  it('@langchain/google-genai ChatGoogleGenerativeAI: thought + functionCall chunks preserve thoughts without holes', async () => {
    const model = new ChatGoogleGenerativeAI({
      apiKey: 'test-key',
      model: 'gemini-2.5-flash',
      maxRetries: 0,
    });
    const rounds: GeminiWireResponse[][] = [
      [
        geminiChunk([{ thought: true, text: 'LG1 ' }, fcPart('Berlin', 'call_lg1')]),
        geminiChunk(
          [{ thought: true, text: 'LG2' }, fcPart('Paris', 'call_lg2')],
          'STOP'
        ),
      ],
      [geminiChunk([{ text: 'LangChain Google done.' }], 'STOP')],
    ];
    let roundIndex = 0;
    (
      model as unknown as {
        client: { generateContentStream: unknown };
      }
    ).client.generateContentStream = jest.fn(async () => {
      const chunks = rounds[Math.min(roundIndex, rounds.length - 1)];
      roundIndex += 1;
      return {
        stream: (async function* () {
          for (const chunk of chunks) {
            yield chunk;
          }
        })(),
      };
    });

    const result = await runWithAggregator({
      runId: 'langchain-google-genai-mixed',
      provider: Providers.GOOGLE,
      llmConfig: { model: 'gemini-2.5-flash', apiKey: 'test-key' },
      overrideModel: model as unknown as t.ChatModel,
    });

    expect(result.warnings).toEqual([]);
    expect(result.contentParts.map((part) => part?.type)).toEqual([
      ContentTypes.THINK,
      undefined,
      ContentTypes.TOOL_CALL,
      ContentTypes.TOOL_CALL,
      ContentTypes.TEXT,
    ]);
    expect((result.contentParts[0] as t.ReasoningContentText).think).toBe(
      'LG1 LG2'
    );
    expect((result.contentParts[4] as t.MessageDeltaUpdate).text).toBe(
      'LangChain Google done.'
    );
  });

  it.each(['gemini-2.5-flash', 'gemini-3-flash'])(
    'ChatVertexAI (%s): thought + functionCall and thought + text chunks preserve thoughts without holes or mismatches',
    async (modelName) => {
      const model = new ChatVertexAI({
        model: modelName,
        authOptions: {
          projectId: 'test-project',
          credentials: { client_email: 'test@test', private_key: 'test' },
        },
        maxRetries: 0,
      });

      const rounds: GeminiWireResponse[][] = [
        [
          geminiChunk([{ thought: true, text: 'VT1 ' }, fcPart('Berlin')]),
          geminiChunk([{ thought: true, text: 'VT2' }, fcPart('Paris')], 'STOP'),
        ],
        [
          geminiChunk(
            [{ thought: true, text: 'VT3' }, { text: 'Vertex done.' }],
            'STOP'
          ),
        ],
      ];
      let roundIndex = 0;
      (
        model as unknown as {
          streamedConnection: { request: unknown };
        }
      ).streamedConnection.request = jest.fn(async () => {
        const outputs = rounds[Math.min(roundIndex, rounds.length - 1)];
        roundIndex += 1;
        let idx = 0;
        return {
          data: {
            get streamDone(): boolean {
              return idx > outputs.length;
            },
            async nextChunk(): Promise<unknown> {
              const output = idx < outputs.length ? outputs[idx] : null;
              idx += 1;
              return output;
            },
          },
        };
      });

      const result = await runWithAggregator({
        runId: `vertex-mixed-${modelName}`,
        provider: Providers.VERTEXAI,
        llmConfig: { model: modelName },
        overrideModel: model as unknown as t.ChatModel,
      });

      expect(result.warnings).toEqual([]);
      expect(result.contentParts.map((part) => part?.type)).toEqual([
        ContentTypes.THINK,
        undefined,
        ContentTypes.TOOL_CALL,
        ContentTypes.TOOL_CALL,
        ContentTypes.THINK,
        ContentTypes.TEXT,
      ]);
      expect((result.contentParts[0] as t.ReasoningContentText).think).toBe(
        'VT1 VT2'
      );
      expect((result.contentParts[4] as t.ReasoningContentText).think).toBe(
        'VT3'
      );
      expect((result.contentParts[5] as t.MessageDeltaUpdate).text).toBe(
        'Vertex done.'
      );
    }
  );
});

import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import {
  buildTranscriptMessage,
  isToolDefinitionsRequiredError,
} from '@/summarization/transcript';
import { TRANSCRIPT_PREFIX } from '@/summarization/traceMarker';
import { createSummarizeNode } from '@/summarization/node';
import { resolveStreamLimits } from '@/llm/streamLimits';
import { AgentContext } from '@/agents/AgentContext';
import * as events from '@/utils/events';
import { Providers } from '@/common';

const BEDROCK_TOOL_CONFIG =
  'The toolConfig field must be defined when using toolUse and toolResult content blocks.';

const count: t.TokenCounter = (message) =>
  Math.ceil(JSON.stringify(message.content).length / 4) + 4;

type Body = {
  stream?: boolean;
  tools?: unknown[];
  tool_choice?: unknown;
  messages: Array<{
    role: string;
    content?: unknown;
    tool_calls?: unknown[];
  }>;
};

const listFiles = tool(async () => 'unused', {
  name: 'list_files',
  description: 'Lists files in a directory',
  schema: z.object({ path: z.string() }),
});

function toolHistory(): BaseMessage[] {
  return [
    new HumanMessage({ id: 'u0', content: 'Which files are in src?' }),
    new AIMessage({
      id: 'a0',
      content: [
        { type: 'thinking', thinking: 'PRIVATE_THOUGHT', signature: 'sig' },
        { type: 'text', text: 'Let me look.' },
      ],
      tool_calls: [{ id: 'call_1', name: 'list_files', args: { path: 'src' } }],
    }),
    new ToolMessage({
      id: 't0',
      name: 'list_files',
      tool_call_id: 'call_1',
      content: 'index.ts\nrouter.ts',
    }),
    new AIMessage({ id: 'a1', content: 'src holds index.ts and router.ts.' }),
  ];
}

function completion(stream: boolean | undefined, text: string): Response {
  const base = { id: 'offline', created: 0, model: 'gpt-daybreak-blue-6-sol' };
  if (stream !== true)
    return Response.json({
      ...base,
      object: 'chat.completion',
      choices: [
        {
          index: 0,
          message: { role: 'assistant', content: text },
          finish_reason: 'stop',
          logprobs: null,
        },
      ],
      usage: { prompt_tokens: 100, completion_tokens: 10, total_tokens: 110 },
    });
  const chunks = [
    {
      index: 0,
      delta: { role: 'assistant', content: text },
      finish_reason: null,
    },
    { index: 0, delta: {}, finish_reason: 'stop' },
  ].map((choice) => ({
    ...base,
    object: 'chat.completion.chunk',
    choices: [{ ...choice, logprobs: null }],
  }));
  return new Response(
    chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('') +
      'data: [DONE]\n\n',
    { headers: { 'Content-Type': 'text/event-stream' } }
  );
}

function badRequest(message: string): Response {
  return Response.json(
    { error: { message, type: 'invalid_request_error', code: null } },
    { status: 400 }
  );
}

/**
 * Runs a self-summary through the real OpenAI client against a fake
 * OpenAI-compatible gateway. `reply` sees each parsed request body.
 */
async function summarizeThroughGateway({
  tools,
  reply,
}: {
  tools?: t.GraphTools;
  reply: (body: Body, index: number) => Response;
}): Promise<{
  bodies: Body[];
  agentContext: AgentContext;
  logs: Array<{ level: string; message: string }>;
}> {
  const bodies: Body[] = [];
  const fetch = jest.fn<
    ReturnType<typeof globalThis.fetch>,
    Parameters<typeof globalThis.fetch>
  >(async (_input, init) => {
    if (typeof init?.body !== 'string')
      throw new Error('Expected a JSON request body');
    const body = JSON.parse(init.body) as Body;
    bodies.push(body);
    return reply(body, bodies.length - 1);
  });
  const agentContext = AgentContext.fromConfig(
    {
      agentId: 'agent',
      provider: Providers.OPENAI,
      clientOptions: {
        model: 'gpt-daybreak-blue-6-sol',
        apiKey: 'offline-test',
        useResponsesApi: false,
        configuration: { baseURL: 'https://gateway.invalid/v1', fetch },
      } as t.ClientOptions,
      tools,
      instructions: 'The turn system prompt',
      maxContextTokens: 32_000,
      summarizationEnabled: true,
      summarizationConfig: {
        maxSummaryTokens: 128,
        retainRecent: { turns: 0 },
      },
    },
    count
  );
  const logs: Array<{ level: string; message: string }> = [];
  jest
    .spyOn(events, 'safeDispatchCustomEvent')
    .mockImplementation(async () => {});
  jest.spyOn(events, 'emitAgentLog').mockImplementation(((
    _config: unknown,
    level: string,
    _scope: string,
    message: string
  ) => {
    logs.push({ level, message });
  }) as never);
  const node = createSummarizeNode({
    agentContext,
    graph: {
      contentData: [] as t.RunStep[],
      contentIndexMap: new Map<string, number>(),
      isMultiAgent: false,
      streamLimits: resolveStreamLimits({}),
      dispatchRunStep: jest.fn(async (): Promise<void> => {}),
      dispatchRunStepCompleted: jest.fn(async (): Promise<void> => {}),
      closeRunStep: jest.fn(async (): Promise<void> => {}),
    },
    generateStepId: () => ['summary-step', 0],
  });
  const messages = toolHistory();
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
  return { bodies, agentContext, logs };
}

function userText(body: Body): string {
  return body.messages
    .filter((message) => message.role === 'user')
    .map((message) =>
      typeof message.content === 'string'
        ? message.content
        : JSON.stringify(message.content)
    )
    .join('\n');
}

function expectNoToolBlocks(body: Body): void {
  expect(body.tools).toBeUndefined();
  expect(body.tool_choice).toBeUndefined();
  for (const message of body.messages) {
    expect(message.role).not.toBe('tool');
    expect(message.tool_calls ?? []).toHaveLength(0);
  }
}

afterEach(() => {
  jest.restoreAllMocks();
});

describe('summaries without tool definitions', () => {
  it('retries a gateway that drops tools sent with tool_choice none as a text transcript', async () => {
    const { bodies, agentContext, logs } = await summarizeThroughGateway({
      tools: [listFiles],
      reply: (body, index) =>
        index === 0
          ? badRequest(BEDROCK_TOOL_CONFIG)
          : completion(body.stream, 'CLEAN_SUMMARY'),
    });

    expect(bodies).toHaveLength(2);
    const [cacheHit, transcript] = bodies;
    expect(cacheHit.tools).toHaveLength(1);
    expect(cacheHit.tool_choice).toBe('none');
    expect(cacheHit.messages.some((message) => message.role === 'tool')).toBe(
      true
    );

    expectNoToolBlocks(transcript);
    const text = userText(transcript);
    expect(text.startsWith(TRANSCRIPT_PREFIX)).toBe(true);
    expect(text).toContain('[Tool call] list_files (id: call_1)');
    expect(text).toContain('{"path":"src"}');
    expect(text).toContain('[Tool result] list_files (id: call_1)');
    expect(text).toContain('index.ts\nrouter.ts');
    expect(text).toContain('Let me look.');
    expect(text).not.toContain('PRIVATE_THOUGHT');
    expect(transcript.messages[0]).toEqual(
      expect.objectContaining({ role: 'system' })
    );
    expect(transcript.messages.filter((m) => m.role === 'user')).toHaveLength(
      1
    );

    expect(agentContext.getSummaryText()).toBe('CLEAN_SUMMARY');
    expect(
      logs.some(
        ({ level, message }) =>
          level === 'warn' && message.includes('text transcript')
      )
    ).toBe(true);
    expect(logs.some(({ level }) => level === 'error')).toBe(false);
  });

  it('retries an agent without tools whose provider rejects bare tool blocks', async () => {
    const { bodies, agentContext } = await summarizeThroughGateway({
      reply: (body, index) =>
        index === 0
          ? badRequest(
            'Requests which include `tool_use` or `tool_result` blocks must define tools.'
          )
          : completion(body.stream, 'CLEAN_SUMMARY'),
    });

    expect(bodies).toHaveLength(2);
    expect(bodies[0].tools).toBeUndefined();
    expect(bodies[0].messages.some((message) => message.role === 'tool')).toBe(
      true
    );
    expectNoToolBlocks(bodies[1]);
    expect(userText(bodies[1])).toContain('[Tool result] list_files');
    expect(agentContext.getSummaryText()).toBe('CLEAN_SUMMARY');
  });

  it('leaves a request without tools unchanged when the provider accepts it', async () => {
    const { bodies, agentContext } = await summarizeThroughGateway({
      reply: (body) => completion(body.stream, 'CLEAN_SUMMARY'),
    });

    expect(bodies).toHaveLength(1);
    expect(bodies[0].messages.some((message) => message.role === 'tool')).toBe(
      true
    );
    expect(agentContext.getSummaryText()).toBe('CLEAN_SUMMARY');
  });

  it('keeps the cache-aligned request when the provider accepts it', async () => {
    const { bodies, agentContext } = await summarizeThroughGateway({
      tools: [listFiles],
      reply: (body) => completion(body.stream, 'CLEAN_SUMMARY'),
    });

    expect(bodies).toHaveLength(1);
    expect(bodies[0].tools).toHaveLength(1);
    expect(bodies[0].tool_choice).toBe('none');
    expect(bodies[0].messages.map((message) => message.role)).toEqual([
      'system',
      'user',
      'assistant',
      'tool',
      'assistant',
      'user',
    ]);
    expect(userText(bodies[0])).not.toContain('<conversation>');
    expect(agentContext.getSummaryText()).toBe('CLEAN_SUMMARY');
  });

  it('does not fall back to a transcript for an unrelated bad request', async () => {
    const { bodies, agentContext, logs } = await summarizeThroughGateway({
      tools: [listFiles],
      reply: () => badRequest('Unsupported value: reasoning_effort'),
    });

    expect(bodies).toHaveLength(1);
    expect(agentContext.getSummaryText()).toBeUndefined();
    expect(logs.some(({ level }) => level === 'error')).toBe(true);
  });
});

describe('isToolDefinitionsRequiredError', () => {
  it.each([
    BEDROCK_TOOL_CONFIG,
    'Requests which include `tool_use` or `tool_result` blocks must define tools.',
  ])('recognizes %s', (message) => {
    expect(isToolDefinitionsRequiredError(new Error(`400 ${message}`))).toBe(
      true
    );
    expect(
      isToolDefinitionsRequiredError({ error: { error: { message } } })
    ).toBe(true);
  });

  it('ignores other failures', () => {
    expect(isToolDefinitionsRequiredError(new Error('400 Bad Request'))).toBe(
      false
    );
    expect(isToolDefinitionsRequiredError(undefined)).toBe(false);
  });
});

describe('buildTranscriptMessage', () => {
  it('renders tool calls, results and images as text', () => {
    const message = buildTranscriptMessage(
      [
        new HumanMessage({
          content: [
            { type: 'text', text: 'What is in this picture?' },
            {
              type: 'image_url',
              image_url: { url: 'data:image/png;base64,x' },
            },
          ],
        }),
        new AIMessage({
          content: [
            { type: 'text', text: 'Checking.' },
            { type: 'tool_use', id: 'tu_1', name: 'inspect', input: {} },
          ],
          tool_calls: [{ id: 'tu_1', name: 'inspect', args: {} }],
          invalid_tool_calls: [
            { id: 'tu_2', name: 'broken', args: '{"x":', error: 'bad json' },
          ],
        }),
        new ToolMessage({
          tool_call_id: 'tu_1',
          name: 'inspect',
          content: [{ type: 'text', text: 'a cat' }],
        }),
      ],
      'INSTRUCTION'
    );
    const text = message.content as string;

    expect(text).toBe(
      [
        TRANSCRIPT_PREFIX,
        '[User]\nWhat is in this picture?\n[image]',
        '',
        '[Assistant]\nChecking.\n[Tool call] inspect (id: tu_1)\n{}\n[Tool call] broken (id: tu_2)\n{"x":',
        '',
        '[Tool result] inspect (id: tu_1)\na cat',
        '',
        '</conversation-transcript>',
        '',
        'INSTRUCTION',
      ].join('\n')
    );
  });

  it('renders tool results carried as content blocks', () => {
    const text = buildTranscriptMessage(
      [
        new AIMessage({
          content: [
            { type: 'tool_use', id: 'tu_1', name: 'lookup', input: { q: 'x' } },
            {
              type: 'server_tool_use',
              id: 'srv_1',
              name: 'web_search',
              input: { query: 'docs' },
            },
            {
              type: 'web_search_tool_result',
              tool_use_id: 'srv_1',
              content: [{ type: 'web_search_result', url: 'https://a.test' }],
            },
          ],
        }),
        new HumanMessage({
          content: [
            {
              type: 'tool_result',
              tool_use_id: 'tu_1',
              content: [{ type: 'text', text: 'LOOKUP_OUTPUT' }],
            },
          ],
        }),
        new AIMessage({
          content: '',
          additional_kwargs: {
            tool_calls: [
              {
                id: 'raw_1',
                type: 'function',
                function: { name: 'raw_tool', arguments: '{"a":1}' },
              },
            ],
          },
        }),
      ],
      'INSTRUCTION'
    ).content as string;

    expect(text).toContain('[Tool call] lookup (id: tu_1)\n{"q":"x"}');
    expect(text).toContain(
      '[Tool call] web_search (id: srv_1)\n{"query":"docs"}'
    );
    expect(text).toContain('[Tool result] web_search (id: srv_1)\n');
    expect(text).toContain('https://a.test');
    expect(text).toContain('[Tool result] lookup (id: tu_1)\nLOOKUP_OUTPUT');
    expect(text).toContain('[Tool call] raw_tool (id: raw_1)\n{"a":1}');
  });
});

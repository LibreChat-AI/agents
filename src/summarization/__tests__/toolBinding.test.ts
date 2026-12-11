import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { isToolBindingRejection } from '@/summarization/retry';
import { createSummarizeNode } from '@/summarization/node';
import { AgentContext } from '@/agents/AgentContext';
import * as events from '@/utils/events';
import { Providers } from '@/common';

type ChatRequest = {
  model?: string;
  tools?: unknown[];
  tool_choice?: unknown;
  reasoning_effort?: string;
};

const count: t.TokenCounter = (message) =>
  Math.ceil(JSON.stringify(message.content).length / 4) + 4;

const bash = tool(async () => 'ok', {
  name: 'bash_tool',
  description: 'Runs a shell command.',
  schema: z.object({ command: z.string() }),
});

const NONE_REJECTED =
  'Unsupported value: \'reasoning_effort\' does not support \'none\' with this model. Supported values are: \'low\', \'medium\', \'high\', and \'xhigh\'.';

/** The ClickHouse gateway's gpt-6.2-sol on Chat Completions: function tools
 *  beside `tool_choice: 'none'` resolve to effort `none`, which it refuses. */
function gateway(reject: (request: ChatRequest) => string | undefined): {
  fetch: typeof globalThis.fetch;
  requests: ChatRequest[];
} {
  const requests: ChatRequest[] = [];
  const fetch = jest.fn<
    ReturnType<typeof globalThis.fetch>,
    Parameters<typeof globalThis.fetch>
  >(async (_input, init) => {
    if (typeof init?.body !== 'string') {
      throw new Error('Expected a JSON request body');
    }
    const request = JSON.parse(init.body) as ChatRequest;
    requests.push(request);
    const message = reject(request);
    if (message != null) {
      return Response.json(
        { error: { message, type: 'Bad Request' } },
        { status: 400 }
      );
    }
    return Response.json({
      id: 'chatcmpl_offline',
      object: 'chat.completion',
      created: 0,
      model: request.model,
      choices: [
        {
          index: 0,
          message: { role: 'assistant', content: 'CHECKPOINT' },
          finish_reason: 'stop',
        },
      ],
      usage: { prompt_tokens: 100, completion_tokens: 10, total_tokens: 110 },
    });
  });
  return { fetch, requests };
}

const refusesToolsAtNone = (request: ChatRequest): string | undefined =>
  request.tools != null && request.tool_choice === 'none'
    ? NONE_REJECTED
    : undefined;

function history(): BaseMessage[] {
  return [
    new HumanMessage({ id: 'head', content: 'List the files.' }),
    new AIMessage({
      id: 'call',
      content: '',
      tool_calls: [
        { id: 'call_1', name: 'bash_tool', args: { command: 'ls' } },
      ],
    }),
    new ToolMessage({ id: 'result', tool_call_id: 'call_1', content: 'a.txt' }),
    new HumanMessage({ id: 'tail', content: 'Now summarize.' }),
  ];
}

async function summarize(
  fetch: typeof globalThis.fetch,
  options: Partial<t.OpenAIClientOptions> = {}
): Promise<string | undefined> {
  const agentContext = AgentContext.fromConfig(
    {
      agentId: 'lia',
      provider: Providers.OPENAI,
      clientOptions: {
        model: 'gpt-6.2-sol',
        apiKey: 'offline-test',
        streaming: false,
        configuration: { fetch, baseURL: 'https://gateway.test/v1' },
        ...options,
      } as t.ClientOptions,
      tools: [bash],
      instructions: 'Preserve the working context.',
      maxContextTokens: 200_000,
      summarizationEnabled: true,
      summarizationConfig: {
        prompt: 'Write a checkpoint.',
        retainRecent: { turns: 0 },
      },
    },
    count
  );
  jest.spyOn(events, 'safeDispatchCustomEvent').mockResolvedValue(undefined);
  const node = createSummarizeNode({
    agentContext,
    graph: {
      contentData: [],
      contentIndexMap: new Map<string, number>(),
      isMultiAgent: false,
      dispatchRunStep: jest.fn(async (): Promise<void> => {}),
      dispatchRunStepCompleted: jest.fn(async (): Promise<void> => {}),
      closeRunStep: jest.fn(async (): Promise<void> => {}),
    },
    generateStepId: () => ['summary', 0],
  });
  const messages = history();
  await node(
    {
      messages,
      summarizationRequest: {
        agentId: 'lia',
        reason: 'manual',
        remainingContextTokens: 0,
        windowMessages: messages,
      },
    },
    {}
  );
  return agentContext.getSummaryText();
}

afterEach(() => jest.restoreAllMocks());

describe('self-summary tool binding', () => {
  it('retries without tools when the model refuses tool_choice none', async () => {
    const { fetch, requests } = gateway(refusesToolsAtNone);
    const summary = await summarize(fetch);

    expect(requests).toHaveLength(2);
    expect(requests[0]).toMatchObject({
      model: 'gpt-6.2-sol',
      tool_choice: 'none',
    });
    expect(requests[0].tools).toHaveLength(1);
    expect(requests[0]).not.toHaveProperty('reasoning_effort');
    expect(requests[1].model).toBe('gpt-6.2-sol');
    expect(requests[1]).not.toHaveProperty('tools');
    expect(requests[1]).not.toHaveProperty('tool_choice');
    expect(requests[1]).not.toHaveProperty('reasoning_effort');
    expect(summary).toBe('CHECKPOINT');
  });

  it('keeps a configured effort on the toolless retry', async () => {
    const { fetch, requests } = gateway(refusesToolsAtNone);
    const summary = await summarize(fetch, {
      reasoning: { effort: 'low' },
    });

    expect(requests).toHaveLength(2);
    expect(requests[0]).toMatchObject({
      tool_choice: 'none',
      reasoning_effort: 'low',
    });
    expect(requests[1]).toMatchObject({ reasoning_effort: 'low' });
    expect(requests[1]).not.toHaveProperty('tools');
    expect(summary).toBe('CHECKPOINT');
  });

  it('keeps the bound tools when the model accepts them', async () => {
    const { fetch, requests } = gateway(() => undefined);
    const summary = await summarize(fetch);

    expect(requests).toHaveLength(1);
    expect(requests[0]).toMatchObject({ tool_choice: 'none' });
    expect(requests[0].tools).toHaveLength(1);
    expect(summary).toBe('CHECKPOINT');
  });

  it('does not retry a bad request unrelated to the tools', async () => {
    const { fetch, requests } = gateway(() => 'Invalid image URL.');
    const summary = await summarize(fetch);

    expect(requests).toHaveLength(1);
    expect(summary).toBeUndefined();
  });

  it('retries only once when the toolless request fails too', async () => {
    const { fetch, requests } = gateway(() => NONE_REJECTED);
    const summary = await summarize(fetch);

    expect(requests).toHaveLength(2);
    expect(requests[1]).not.toHaveProperty('tools');
    expect(summary).toBeUndefined();
  });
});

describe('isToolBindingRejection', () => {
  const status = (code: number, message: string): Error =>
    Object.assign(new Error(message), { status: code });

  it.each([
    NONE_REJECTED,
    'Function tools with reasoning_effort are not supported for gpt-6.2-sol in /v1/chat/completions.',
    'model does not support tool use: gpt-6.1-sol',
    'Invalid value for \'tool_choice\'.',
  ])('recognizes a 400 that refuses the tools: %s', (message) => {
    expect(isToolBindingRejection(status(400, message))).toBe(true);
  });

  it('reads the status and message through a wrapped cause', () => {
    const error = new Error('Summarization failed', {
      cause: status(400, NONE_REJECTED),
    });
    expect(isToolBindingRejection(error)).toBe(true);
  });

  it.each([
    [500, NONE_REJECTED],
    [429, 'tool use rate limit'],
    [400, 'Invalid image URL.'],
    [400, 'This model maximum context length is 1000 tokens; reduce tool use.'],
  ])('ignores %s %s', (code, message) => {
    expect(isToolBindingRejection(status(code, message))).toBe(false);
  });
});

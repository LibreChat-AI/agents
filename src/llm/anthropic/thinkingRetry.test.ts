import { z } from 'zod';
import { randomUUID } from 'node:crypto';
import { tool } from '@langchain/core/tools';
import {
  AIMessage,
  HumanMessage,
  ToolMessage,
} from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { isThinkingRejection } from './utils/thinkingRetry';
import { initializeModel } from '@/llm/init';
import { Providers } from '@/common';
import { Run } from '@/run';

const MODEL = 'claude-opus-5-6';
const BINDING_BETA = 'thinking-binding-controls-2026-08-01';
const MOVED =
  'messages.1.content.0: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to "drop_block".';
const UNKNOWN_FIELD =
  'thinking.adaptive.block_binding: Extra inputs are not permitted';
const MISSING_THINKING =
  'messages.1.content.0.type: Expected `thinking` or `redacted_thinking`, but found `tool_use`.';

type Block = { type: string; [key: string]: unknown };
type Body = {
  stream?: boolean;
  thinking?: object;
  messages: Array<{ role: string; content: string | Block[] }>;
};
type Reply = { reject: string; status?: number } | { blocks: Block[] };
type Sent = { body: Body; beta: string };

const thought = (id: number): Block => ({
  type: 'thinking',
  thinking: `Thought ${id}`,
  signature: `signed-${id}`,
});
const call = (id: number): Block => ({
  type: 'tool_use',
  id: `toolu_${id}`,
  name: 'look',
  input: {},
});
const done: Reply = { blocks: [{ type: 'text', text: 'Done' }] };

function startOf(block: Block): Block {
  if (block.type === 'thinking') {
    return { type: 'thinking', thinking: '', signature: '' };
  }
  return block.type === 'text' ? { type: 'text', text: '' } : block;
}

function deltasOf(block: Block): object[] {
  if (block.type === 'thinking') {
    return [
      { type: 'thinking_delta', thinking: block.thinking },
      { type: 'signature_delta', signature: block.signature },
    ];
  }
  return block.type === 'text'
    ? [{ type: 'text_delta', text: block.text }]
    : [{ type: 'input_json_delta', partial_json: '{}' }];
}

function stream(blocks: Block[], ending?: Block): Response {
  const usage = { input_tokens: 1, output_tokens: 1 };
  const hasCall = blocks.some(({ type }) => type === 'tool_use');
  const events: Block[] = [
    {
      type: 'message_start',
      message: { id: `msg_${randomUUID()}`, type: 'message', role: 'assistant', content: [], usage },
    },
    ...blocks.flatMap((block, index) => [
      {
        type: 'content_block_start',
        index,
        content_block: startOf(block),
      },
      ...deltasOf(block).map((delta) => ({
        type: 'content_block_delta',
        index,
        delta,
      })),
      { type: 'content_block_stop', index },
    ]),
    ...(ending != null
      ? [ending]
      : [
        {
          type: 'message_delta',
          delta: { stop_reason: hasCall ? 'tool_use' : 'end_turn' },
          usage,
        },
        { type: 'message_stop' },
      ]),
  ];
  return new Response(
    events
      .map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`)
      .join(''),
    { headers: { 'content-type': 'text/event-stream' } }
  );
}

const failure = (message: string): Block => ({
  type: 'error',
  error: { type: 'invalid_request_error', message },
});

/** Client options whose requests are recorded and answered with `replies`, in order. */
function serve(
  replies: Array<Reply | Response>,
  options: Partial<t.AnthropicClientOptions> = {}
): { sent: Sent[]; clientOptions: t.AnthropicClientOptions } {
  const sent: Sent[] = [];
  const fetch = async (_url: unknown, init?: RequestInit): Promise<Response> => {
    const body = JSON.parse(String(init?.body)) as Body;
    sent.push({
      body,
      beta: new Headers(init?.headers).get('anthropic-beta') ?? '',
    });
    const reply = replies.shift() ?? done;
    if (reply instanceof Response) {
      return reply;
    }
    if ('reject' in reply) {
      return Response.json(failure(reply.reject), {
        status: reply.status ?? 400,
      });
    }
    if (body.stream === true) {
      return stream(reply.blocks);
    }
    return Response.json({
      id: `msg_${randomUUID()}`,
      type: 'message',
      role: 'assistant',
      model: MODEL,
      content: reply.blocks,
      stop_reason: 'end_turn',
      usage: { input_tokens: 1, output_tokens: 1 },
    });
  };
  const clientOptions = {
    model: MODEL,
    apiKey: 'test',
    thinking: { type: 'adaptive' },
    ...options,
    clientOptions: { fetch, ...options.clientOptions },
  } as t.AnthropicClientOptions;
  return { sent, clientOptions };
}

const build = (clientOptions: t.AnthropicClientOptions): t.ChatModelInstance =>
  initializeModel({
    provider: Providers.ANTHROPIC,
    clientOptions,
  }) as t.ChatModelInstance;

const typesOf = ({ body }: Sent): string[][] =>
  body.messages.map(({ content }) =>
    typeof content === 'string' ? ['text'] : content.map(({ type }) => type)
  );

const history = (): BaseMessage[] => [
  new HumanMessage('First'),
  new AIMessage({ content: [thought(1), { type: 'text', text: 'One' }] }),
  new HumanMessage('Second'),
  new AIMessage({
    content: [thought(2), { type: 'redacted_thinking', data: 'x' }, call(2)],
    tool_calls: [{ id: 'toolu_2', name: 'look', args: {} }],
  }),
  new ToolMessage({ content: 'seen', tool_call_id: 'toolu_2' }),
];

describe('one retry without returned thinking', () => {
  it.each([
    ['streamed', true],
    ['not streamed', false],
  ])('sends a rejected request again without it, %s', async (_, streaming) => {
    const { sent, clientOptions } = serve([{ reject: MOVED }, done], {
      streaming,
    });

    const answer = await build(clientOptions).invoke(history());

    expect(answer.text).toBe('Done');
    expect(sent).toHaveLength(2);
    expect(typesOf(sent[0])[3]).toEqual([
      'thinking',
      'redacted_thinking',
      'tool_use',
    ]);
    expect(sent[0].beta).toContain(BINDING_BETA);
    expect(typesOf(sent[1])).toEqual([
      ['text'],
      ['text'],
      ['text'],
      ['tool_use'],
      ['tool_result'],
    ]);
    expect(sent[1].body.thinking).toEqual({ type: 'adaptive' });
    expect(sent[1].beta).not.toContain(BINDING_BETA);
  });

  it('keeps the other beta headers', async () => {
    const { sent, clientOptions } = serve([{ reject: UNKNOWN_FIELD }, done], {
      clientOptions: { defaultHeaders: { 'anthropic-beta': 'host-a' } },
    });

    await build(clientOptions).invoke('Hi');

    expect(sent.map(({ beta }) => beta)).toEqual([
      `${BINDING_BETA},host-a`,
      'host-a',
    ]);
  });

  it('leaves the thinking out of every later step of a run at once', async () => {
    const { sent, clientOptions } = serve([
      { blocks: [thought(1), call(1)] },
      { reject: MOVED },
      { blocks: [thought(2), call(2)] },
      done,
    ]);
    const look = tool(async () => 'seen', {
      name: 'look',
      description: 'Looks.',
      schema: z.object({}),
    });
    const run = await Run.create<t.IState>({
      runId: 'thinking-retry',
      graphConfig: {
        type: 'standard',
        llmConfig: { provider: Providers.ANTHROPIC, ...clientOptions },
        tools: [look],
      },
      returnContent: true,
    } as t.RunConfig);

    await run.processStream(
      { messages: [new HumanMessage('Look twice')] },
      { version: 'v2', configurable: { thread_id: 'thinking-retry' } }
    );

    expect(sent.map((request) => typesOf(request).flat())).toEqual([
      ['text'],
      ['text', 'thinking', 'tool_use', 'tool_result'],
      ['text', 'tool_use', 'tool_result'],
      ['text', 'tool_use', 'tool_result', 'tool_use', 'tool_result'],
    ]);
  });

  it('reports the second rejection instead of trying again', async () => {
    const { sent, clientOptions } = serve([
      { reject: MOVED },
      { reject: MISSING_THINKING },
    ]);

    await expect(build(clientOptions).invoke(history())).rejects.toThrow(
      'Expected `thinking`'
    );
    expect(sent).toHaveLength(2);
  });

  it('does not repeat a request that has nothing to leave out', async () => {
    const { sent, clientOptions } = serve([{ reject: MOVED }], {
      dropMismatchedThinkingBlocks: false,
    });

    await expect(build(clientOptions).invoke('Hi')).rejects.toThrow(
      'Invalid `signature`'
    );
    expect(sent).toHaveLength(1);
  });

  it('does not repeat a request whose answer has started', async () => {
    const broken = stream([{ type: 'text', text: 'Half' }], failure(MOVED));
    const { sent, clientOptions } = serve([broken], { streaming: true });
    const received: string[] = [];

    await expect(
      (async (): Promise<void> => {
        for await (const chunk of await build(clientOptions).stream(history())) {
          received.push(chunk.text);
        }
      })()
    ).rejects.toThrow('Invalid `signature`');
    expect(received.join('')).toBe('Half');
    expect(sent).toHaveLength(1);
  });
});

describe('isThinkingRejection', () => {
  const error = (message: string, status = 400): Error =>
    Object.assign(new Error(`${status} ${JSON.stringify(failure(message))}`), {
      status,
    });

  it.each([
    MOVED,
    UNKNOWN_FIELD,
    'messages.3.content.1: Invalid `signature` in `thinking` block',
    'messages.3.content.1: Invalid `data` in `redacted_thinking` block',
    'messages.3.content.0: `thinking` or `redacted_thinking` blocks in the latest assistant message cannot be modified. These blocks must remain as they were in the original response.',
    `Unexpected value(s) \`${BINDING_BETA}\` for the \`anthropic-beta\` header.`,
  ])('recognizes: %s', (message) => {
    expect(isThinkingRejection(error(message))).toBe(true);
  });

  it.each([
    MISSING_THINKING,
    'messages.1.content.0.thinking.thinking: Field required',
    'messages.1.content.0.thinking: cache_control cannot be set for thinking blocks',
    '`max_tokens` must be greater than `thinking.budget_tokens`.',
    'thinking.type: "enabled" is not supported by this model.',
    'metadata.signature: Extra inputs are not permitted',
    'Unexpected value(s) `other-beta` for the `anthropic-beta` header.',
    'prompt is too long: 250000 tokens > 200000 maximum',
  ])('leaves alone: %s', (message) => {
    expect(isThinkingRejection(error(message))).toBe(false);
  });

  it.each([401, 403, 413, 429, 500, 529])('leaves status %i alone', (status) => {
    expect(isThinkingRejection(error(MOVED, status))).toBe(false);
  });
});

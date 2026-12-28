import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import {
  AIMessage,
  HumanMessage,
  SystemMessage,
} from '@langchain/core/messages';
import {
  ConverseCommand,
  ConverseStreamCommand,
} from '@aws-sdk/client-bedrock-runtime';
import type { BaseMessage } from '@langchain/core/messages';
import type { BedrockRuntimeClient } from '@aws-sdk/client-bedrock-runtime';
import type { GraphTools } from '@/types';
import { partitionAndMarkBedrockToolCache } from './toolCache';
import { CustomChatBedrockConverse } from './index';

const point = { cachePoint: { type: 'default', ttl: '1h' } };
const lookup = tool(async () => 'ok', {
  name: 'lookup',
  description: 'Look a record up.',
  schema: z.object({ id: z.string() }),
});

const converseResponse = {
  output: { message: { role: 'assistant', content: [{ text: 'Hi' }] } },
  stopReason: 'end_turn',
  usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
};
const streamResponse = (): { stream: AsyncIterable<unknown> } => ({
  stream: (async function* streamChunks() {
    yield {
      contentBlockDelta: { contentBlockIndex: 0, delta: { text: 'Hi' } },
    };
  })(),
});

const marked = (text: string): { type: string; text: string }[] =>
  [{ type: 'text', text }, point] as never;
const system = (cached: boolean): SystemMessage =>
  new SystemMessage({
    content: cached ? marked('Rules') : [{ type: 'text', text: 'Rules' }],
  } as never);
/** The previous turn's point, the end of the history and the latest question. */
const history = (points: number): BaseMessage[] => {
  const messages = [
    new HumanMessage('Q1'),
    new AIMessage('A1'),
    new HumanMessage('Q2'),
    new AIMessage('A2'),
    new HumanMessage('Q3'),
  ];
  for (const index of [1, 3, 4].slice(3 - points)) {
    const message = messages[index];
    messages[index] =
      message.getType() === 'ai'
        ? new AIMessage({ content: marked(message.content as string) })
        : new HumanMessage({ content: marked(message.content as string) });
  }
  return messages;
};

type Input = (ConverseCommand | ConverseStreamCommand)['input'];
const count = (input: Input): { tools: number; total: number } => {
  const tools = (input.toolConfig?.tools ?? []).filter(
    (entry) => 'cachePoint' in entry
  ).length;
  const blocks = [
    ...(input.system ?? []),
    ...(input.messages ?? []).flatMap((message) => message.content ?? []),
  ].filter((block) => 'cachePoint' in block).length;
  return { tools, total: tools + blocks };
};

async function send(
  messages: BaseMessage[],
  mode: 'invoke' | 'stream',
  tools: GraphTools = [lookup],
  callOptions: Record<string, unknown> = {}
): Promise<Input> {
  const client = jest
    .fn()
    .mockResolvedValue(mode === 'invoke' ? converseResponse : streamResponse());
  const chat = new CustomChatBedrockConverse({
    region: 'us-east-1',
    credentials: { accessKeyId: 'test', secretAccessKey: 'test' },
    model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
    promptCache: true,
    client: { send: client } as unknown as BedrockRuntimeClient,
    _lc_stream_delay: 0,
  }).bindTools(tools as never);
  if (mode === 'invoke') {
    await chat.invoke(messages, callOptions);
  } else {
    for await (const _chunk of await chat.stream(messages, callOptions)) {
      // drain
    }
  }
  return (client.mock.calls[0][0] as ConverseCommand | ConverseStreamCommand)
    .input;
}

describe.each(['invoke', 'stream'] as const)(
  'Bedrock tools cache point on %s',
  (mode) => {
    it('gives way to the system point when the messages need the rest', async () => {
      const input = await send([system(true), ...history(3)], mode);

      expect(count(input)).toEqual({ tools: 0, total: 4 });
      expect(input.toolConfig?.tools).toHaveLength(1);
    });

    it('stays while the request holds four', async () => {
      const input = await send([system(true), ...history(2)], mode);

      expect(count(input)).toEqual({ tools: 1, total: 4 });
    });

    it('still strips the cache markers of tools that yield their point', async () => {
      const marked = partitionAndMarkBedrockToolCache([lookup], () => false);
      const yielded = await send([system(true), ...history(3)], mode, marked);
      const kept = await send([system(true), ...history(2)], mode, marked);

      expect(count(yielded).tools).toBe(0);
      expect(count(kept).tools).toBe(1);
      expect(JSON.stringify([yielded.toolConfig, kept.toolConfig])).not.toContain(
        '__lc_bedrock'
      );
    });

    it('keeps the limit when the call also asks for cache control', async () => {
      const cache_control = { type: 'ephemeral', ttl: '1h' };
      const full = await send([system(true), ...history(3)], mode, [lookup], {
        cache_control,
      });
      const room = await send([system(true), ...history(2)], mode, [lookup], {
        cache_control,
      });

      expect(count(full)).toEqual({ tools: 0, total: 4 });
      expect(count(room)).toEqual({ tools: 1, total: 4 });
    });

    it('stays when the system has no point of its own to read the tools back', async () => {
      const input = await send([system(false), ...history(3)], mode);

      expect(count(input)).toEqual({ tools: 1, total: 4 });
    });
  }
);

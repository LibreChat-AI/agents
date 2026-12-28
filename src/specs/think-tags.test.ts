import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { HumanMessage } from '@langchain/core/messages';
import type { RunnableConfig } from '@langchain/core/runnables';
import type * as t from '@/types';
import { ContentTypes, GraphEvents, Providers } from '@/common';
import { createContentAggregator } from '@/stream';
import { FakeChatModel } from '@/llm/fake';
import { Run } from '@/run';

const CHUNK_BREAK = '|';

const config: Partial<RunnableConfig> & {
  version: 'v1' | 'v2';
  streamMode: string;
} = {
  configurable: { thread_id: 'think-tags' },
  streamMode: 'values',
  version: 'v2',
};

const echo = tool(async () => 'ok', {
  name: 'echo',
  description: 'Echo',
  schema: z.object({}),
});

/**
 * Streams `chunks` through a real run and returns the content a host would persist.
 * With `afterTool`, the first reply ends in a tool call and `afterTool` is the next one.
 */
async function streamChunks(
  chunks: string[],
  afterTool?: string[]
): Promise<{ think: string; text: string; types: string[] }> {
  const { contentParts, aggregateContent } = createContentAggregator();
  const aggregate: t.EventHandler = {
    handle: (event, data) => {
      aggregateContent({
        event: event as GraphEvents,
        data: data as t.RunStep,
      });
    },
  };
  const run = await Run.create<t.IState>({
    runId: 'think-tags',
    graphConfig: {
      type: 'standard',
      llmConfig: { provider: Providers.OPENAI },
      tools: afterTool ? [echo] : [],
    },
    returnContent: true,
    skipCleanup: true,
    customHandlers: {
      [GraphEvents.ON_RUN_STEP]: aggregate,
      [GraphEvents.ON_MESSAGE_DELTA]: aggregate,
      [GraphEvents.ON_REASONING_DELTA]: aggregate,
    },
  });
  if (!run.Graph) {
    throw new Error('Expected a graph');
  }
  run.Graph.overrideModel = new FakeChatModel({
    responses: [chunks, afterTool ?? []].map((reply) =>
      reply.join(CHUNK_BREAK)
    ),
    splitStrategy: { type: 'regex', value: /\|/ },
    toolCalls: afterTool ? [{ name: 'echo', args: {}, id: 'call_1' }] : [],
  });
  await run.processStream({ messages: [new HumanMessage('hi')] }, config);

  const parts = contentParts.filter((part) => part != null);
  const join = (type: ContentTypes.THINK | ContentTypes.TEXT): string =>
    parts
      .map((part) => (part as Partial<Record<typeof type, string>>)[type] ?? '')
      .join('');
  return {
    think: join(ContentTypes.THINK),
    text: join(ContentTypes.TEXT),
    types: parts.map((part) => part.type ?? ''),
  };
}

const THEN_ANSWER = {
  think: '<think>Plan it.</think>',
  text: '\n\nThe answer.',
  types: [ContentTypes.THINK, ContentTypes.TEXT],
};

describe('inline <think> tags', () => {
  it.each([
    ['tags in their own chunks', ['<think>', 'Plan it.', '</think>', '\n\nThe answer.']],
    ['the whole reply in one chunk', ['<think>Plan it.</think>\n\nThe answer.']],
    ['the answer glued to the closing tag', ['<think>', 'Plan it.</think>\n\nThe', ' answer.']],
    ['the closing tag split', ['<think>', 'Plan it.</', 'think', '>\n\nThe answer.']],
    ['the opening tag split', ['<', 'think', '>Plan it.', '</think>', '\n\nThe answer.']],
    [
      'whitespace streamed before a split opening tag',
      ['\n', '<', 'think>Plan it.</think>', '\n\nThe answer.'],
    ],
    ['one character per chunk', [...'<think>Plan it.</think>\n\nThe answer.']],
  ])('separates the answer from the reasoning with %s', async (_, chunks) => {
    await expect(streamChunks(chunks)).resolves.toEqual(THEN_ANSWER);
  });

  it.each([
    ['plain text', ['The ans', 'wer.']],
    ['text that starts like a tag', ['<', 'table> is', ' HTML.']],
    ['whitespace before the text', ['\n\n', 'The answer.']],
    ['a reply that ends inside a tag prefix', ['<thi']],
  ])('keeps %s as the answer', async (_, chunks) => {
    await expect(streamChunks(chunks)).resolves.toEqual({
      think: '',
      text: chunks.join(''),
      types: [ContentTypes.TEXT],
    });
  });

  it('keeps an unclosed block as reasoning', async () => {
    await expect(
      streamChunks(['<think>', 'Plan it.</', 'thin'])
    ).resolves.toEqual({
      think: '<think>Plan it.</thin',
      text: '',
      types: [ContentTypes.THINK],
    });
  });

  it('does not carry an unclosed block into the reply after a tool call', async () => {
    await expect(
      streamChunks(['<think>', 'Plan it.'], ['The ans', 'wer.'])
    ).resolves.toEqual({
      think: '<think>Plan it.',
      text: 'The answer.',
      types: [ContentTypes.THINK, ContentTypes.TOOL_CALL, ContentTypes.TEXT],
    });
  });

  it('keeps a tag prefix that turns out to precede a tool call', async () => {
    await expect(streamChunks(['<'], ['The answer.'])).resolves.toEqual({
      think: '',
      text: '<The answer.',
      types: [ContentTypes.TEXT, ContentTypes.TOOL_CALL, ContentTypes.TEXT],
    });
  });
});

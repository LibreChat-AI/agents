import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { AIMessageChunk, HumanMessage } from '@langchain/core/messages';
import type { RunnableConfig } from '@langchain/core/runnables';
import type * as t from '@/types';
import { ChatModelStreamHandler, createContentAggregator } from '@/stream';
import { filterSubagentResult } from '@/tools/subagent/SubagentExecutor';
import { ContentTypes, GraphEvents, Providers } from '@/common';
import { ModelEndHandler } from '@/events';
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
  afterTool?: string[],
  options?: { abortAfter?: number; invokeOnly?: boolean; hostHandlers?: boolean }
): Promise<{
  think: string;
  text: string;
  types: string[];
  parts: t.MessageContentComplex[];
  stored?: t.MessageContentComplex[];
}> {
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
      llmConfig: {
        provider: Providers.OPENAI,
        ...(options?.invokeOnly === true ? { disableStreaming: true } : {}),
      },
      tools: afterTool ? [echo] : [],
    },
    returnContent: true,
    skipCleanup: true,
    customHandlers: {
      ...(options?.hostHandlers === true
        ? { [GraphEvents.CHAT_MODEL_STREAM]: new ChatModelStreamHandler(), [GraphEvents.CHAT_MODEL_END]: new ModelEndHandler() }
        : {}),
      [GraphEvents.ON_RUN_STEP]: aggregate,
      [GraphEvents.ON_MESSAGE_DELTA]: aggregate,
      [GraphEvents.ON_REASONING_DELTA]: aggregate,
    },
  });
  if (!run.Graph) {
    throw new Error('Expected a graph');
  }
  const ac = new AbortController();
  if (options?.invokeOnly === true) {
    run.Graph.overrideModel = { invoke: async () => new AIMessageChunk({ content: chunks.join('') }) } as unknown as t.ChatModelInstance;
  } else if (options?.abortAfter != null) {
    let seen = 0;
    run.Graph.overrideModel = {
      async *stream() {
        for (const piece of chunks) {
          yield new AIMessageChunk({ content: piece });
          if (++seen >= options.abortAfter!) {
            ac.abort();
            throw Object.assign(new Error('Aborted'), { name: 'AbortError' });
          }
        }
      },
      invoke: async () => new AIMessageChunk({ content: '' }),
    } as unknown as t.ChatModelInstance;
  } else {
    run.Graph.overrideModel = new FakeChatModel({
      responses: [chunks, afterTool ?? []].map((reply) => reply.join(CHUNK_BREAK)),
      splitStrategy: { type: 'regex', value: /\|/ },
      toolCalls: afterTool ? [{ name: 'echo', args: {}, id: 'call_1' }] : [],
    });
  }
  let stored: t.MessageContentComplex[] | undefined;
  try {
    stored = await run.processStream({ messages: [new HumanMessage('hi')] }, { ...config, signal: ac.signal });
  } catch (err) {
    if (options?.abortAfter == null) throw err;
  }

  const parts = contentParts.filter(
    (part): part is t.MessageContentComplex => part != null
  );
  const join = (type: ContentTypes.THINK | ContentTypes.TEXT): string =>
    parts
      .map((part) => (part as Partial<Record<typeof type, string>>)[type] ?? '')
      .join('');
  return {
    think: join(ContentTypes.THINK),
    text: join(ContentTypes.TEXT),
    types: parts.map((part) => part.type ?? ''),
    parts,
    stored,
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
    ['<thinking> tags split per char', [...'<thinking>Plan it.</thinking>\n\nThe answer.']],
    ['<thinking> tags whole', ['<thinking>Plan it.</thinking>\n\nThe answer.']],
    ['uppercase <THINK> split', ['<', 'THINK', '>Plan it.</', 'THINK>', '\n\nThe answer.']],
    ['mixed-case <Thinking> split', ['<Think', 'ing>Plan it.</', 'THINKING>', '\n\nThe answer.']],
  ])('separates the answer from the reasoning with %s', async (_, chunks) => {
    const res = await streamChunks(chunks);
    expect({ think: res.think, text: res.text, types: res.types }).toEqual(THEN_ANSWER);
    expect(res.stored).toEqual(res.parts);
  });

  it.each([
    ['plain text', ['The ans', 'wer.']],
    ['text that starts like a tag', ['<', 'table> is', ' HTML.']],
    ['lookalike <thinking_mode>', ['<thinking', '_mode>on</thinking_mode>']],
    ['closing tag alone', ['</', 'thinking', '>Hello']],
    ['whitespace before the text', ['\n\n', 'The answer.']],
    ['a reply that ends inside a tag prefix', ['<thi']],
    ['a trailing tag prefix after text', ['Hello\n', '<thi']],
    ['fenced HTML code block', [...'Example:\n```html\n<think>demo</think>\n<thinking>x</thinking>\n```\nDone.']],
    ['tilde fenced code block', ['Example:\n~~~xml\n<think>demo</think>\n~~~\nDone.']],
    ['inline code span', ['Use `<think>demo</think>` and `<thinking>x</thinking>`.']],
    ['multiline inline code span', [...'Use `\n<think>demo</think>\n` here.']],
    ['mid-line HTML explanation', ['In HTML, write <think>note</think> like <div>note</div>.']],
    ['indented HTML snippet', ['HTML:\n<div>\n  <thinking>note</thinking>\n</div>']],
  ])('keeps %s as the answer', async (_, chunks) => {
    const res = await streamChunks(chunks);
    expect({ think: res.think, text: res.text, types: res.types }).toEqual({
      think: '',
      text: chunks.join(''),
      types: [ContentTypes.TEXT],
    });
    expect(res.stored).toEqual(res.parts);
  });

  it('keeps an unclosed block as reasoning', async () => {
    const res = await streamChunks(['<thinking>', 'Plan it.</', 'thin']);
    expect({ think: res.think, text: res.text, types: res.types }).toEqual({
      think: '<think>Plan it.</thin',
      text: '',
      types: [ContentTypes.THINK],
    });
    expect(res.stored).toEqual(res.parts);
  });

  it('matches only the matching closing tag name', async () => {
    const res = await streamChunks(['<thinking>a</think>b</thinking>c']);
    expect(res.parts).toEqual([
      { type: ContentTypes.THINK, think: '<think>a</think>b</think>' },
      { type: ContentTypes.TEXT, text: 'c' },
    ]);
    expect(res.stored).toEqual(res.parts);
  });

  it('preserves order across text before, between, after, and split multi-blocks', async () => {
    const chunks = ['Intro.\n', '<', 'think>First</think>\nMid.\n', '<think', 'ing>Second</thinking>\nEnd.'];
    const res = await streamChunks(chunks);
    expect(res.parts).toEqual([
      { type: ContentTypes.TEXT, text: 'Intro.\n' },
      { type: ContentTypes.THINK, think: '<think>First</think>' },
      { type: ContentTypes.TEXT, text: '\nMid.\n' },
      { type: ContentTypes.THINK, think: '<think>Second</think>' },
      { type: ContentTypes.TEXT, text: '\nEnd.' },
    ]);
    expect(res.stored).toEqual(res.parts);
  });

  it('does not double-emit a closed thought before a tool call and resets unclosed blocks', async () => {
    const closed = await streamChunks(['<thinking>', 'Plan it.', '</thinking>'], ['The ans', 'wer.']);
    expect({ think: closed.think, text: closed.text, types: closed.types }).toEqual({
      think: '<think>Plan it.</think>',
      text: 'The answer.',
      types: [ContentTypes.THINK, ContentTypes.TOOL_CALL, ContentTypes.TEXT],
    });
    const unclosed = await streamChunks(['<thinking>', 'Plan it.</', 'thin'], ['The ans', 'wer.']);
    expect({ think: unclosed.think, text: unclosed.text, types: unclosed.types }).toEqual({
      think: '<think>Plan it.</thin',
      text: 'The answer.',
      types: [ContentTypes.THINK, ContentTypes.TOOL_CALL, ContentTypes.TEXT],
    });
  });

  it('keeps a tag prefix that turns out to precede a tool call', async () => {
    const res = await streamChunks(['<'], ['The answer.']);
    expect({ think: res.think, text: res.text, types: res.types }).toEqual({
      think: '',
      text: '<The answer.',
      types: [ContentTypes.TEXT, ContentTypes.TOOL_CALL, ContentTypes.TEXT],
    });
  });

  it('flushes held prefixes when stopped mid-stream', async () => {
    const midThink = await streamChunks(['<thinking>', 'Step 1.</', 'thin', 'king>'], undefined, { abortAfter: 3 });
    expect(midThink.parts).toEqual([{ type: ContentTypes.THINK, think: '<think>Step 1.</thin' }]);
    const midOpen = await streamChunks(['Hello\n', '<thi', 'nk>'], undefined, { abortAfter: 2 });
    expect(midOpen.parts).toEqual([{ type: ContentTypes.TEXT, text: 'Hello\n<thi' }]);
  });

  it('splits inline tags when not streamed and strips them from subagent results', async () => {
    const res = await streamChunks(['<thinking>Plan it.</thinking>\n\nThe answer.'], undefined, { invokeOnly: true });
    expect({ think: res.think, text: res.text, types: res.types }).toEqual(THEN_ANSWER);
    expect(res.stored).toEqual(res.parts);
    expect(filterSubagentResult([new AIMessageChunk({ content: '<thinking>Plan</thinking>\n\nResult.' })])).toBe('\n\nResult.');
    expect(filterSubagentResult([new AIMessageChunk({ content: [{ type: ContentTypes.TEXT, text: '<thinking>Plan</thinking>\n\nResult.' }] })])).toBe('\n\nResult.');
  });

  it('recognizes a thinking block after a closed code fence and with host handlers', async () => {
    const afterFence = await streamChunks([...'```html\n<think>demo</think>\n```\n<thinking>real</thinking>\nDone.']);
    expect(afterFence.parts).toEqual([
      { type: ContentTypes.TEXT, text: '```html\n<think>demo</think>\n```\n' },
      { type: ContentTypes.THINK, think: '<think>real</think>' },
      { type: ContentTypes.TEXT, text: '\nDone.' },
    ]);
    expect(afterFence.stored).toEqual(afterFence.parts);
    expect((await streamChunks(['<thi'], undefined, { hostHandlers: true })).parts).toEqual([
      { type: ContentTypes.TEXT, text: '<thi' },
    ]);
    const host = await streamChunks(['<thinking>', 'Plan.', '</thinking>'], ['Done.'], { hostHandlers: true });
    expect({ think: host.think, text: host.text, types: host.types }).toEqual({
      think: '<think>Plan.</think>', text: 'Done.', types: [ContentTypes.THINK, ContentTypes.TOOL_CALL, ContentTypes.TEXT],
    });
  });
});

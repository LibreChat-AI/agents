import type { AIMessageChunk } from '@langchain/core/messages';
import type * as t from '@/types';
import { ChatModelStreamHandler, createContentAggregator } from '@/stream';
import { ContentTypes, GraphEvents, Providers } from '@/common';
import { ChatOpenAI } from '@/llm/openai';
import { Run } from '@/run';

type Chunk = Partial<AIMessageChunk>;

async function stream(
  chunks: Chunk[],
  provider: Providers = Providers.OPENAI,
  disableStreaming = false
) {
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
    runId: 'mixed',
    streamLimits: { maxDeltaEventsPerTurn: chunks.length },
    graphConfig: {
      type: 'standard',
      llmConfig: { provider, disableStreaming },
      reasoningKey:
        provider === Providers.OPENAI ? 'reasoning_content' : 'reasoning',
    },
    customHandlers: {
      [GraphEvents.ON_RUN_STEP]: aggregate,
      [GraphEvents.ON_RUN_STEP_DELTA]: aggregate,
      [GraphEvents.ON_MESSAGE_DELTA]: aggregate,
      [GraphEvents.ON_REASONING_DELTA]: aggregate,
    },
  });
  const graph = run.Graph;
  if (!graph) throw new Error('Missing graph');
  const metadata = {
    thread_id: 'mixed',
    langgraph_node: 'agent=default',
    langgraph_step: 1,
    checkpoint_ns: '',
  };
  graph.config = { configurable: { thread_id: 'mixed' }, metadata };
  const handler = new ChatModelStreamHandler();
  for (const chunk of chunks) {
    await handler.handle(
      GraphEvents.CHAT_MODEL_STREAM,
      { chunk: chunk as AIMessageChunk },
      metadata,
      graph
    );
  }
  return Array.from(contentParts, (part) => {
    if (part?.type === ContentTypes.THINK) return 'think:' + part.think;
    if (part?.type === ContentTypes.TEXT) return 'text:' + part.text;
    return part?.type;
  });
}

const delta = (reasoning_content: string, content = ''): Chunk => ({
  content,
  additional_kwargs: { reasoning_content },
});
const start = [{ index: 0, id: 'call', name: 'lookup', args: '' }];
const thought = { type: 'reasoning', reasoning: 'r' };
const text = { type: 'text', text: 'a' };
const tool = ContentTypes.TOOL_CALL;

it.each<[string, Chunk[], string[], Providers?]>([
  [
    'middle',
    [delta('r1'), delta('r2', 'a1'), { content: 'a2' }],
    ['think:r1r2', 'text:a1a2'],
  ],
  ['first', [delta('r1', 'a1'), { content: 'a2' }], ['think:r1', 'text:a1a2']],
  ['last', [delta('r1'), delta('r2', 'a')], ['think:r1r2', 'text:a']],
  [
    'consecutive',
    [delta('r1', 'a1'), delta('r2', 'a2')],
    ['think:r1', 'text:a1a2'],
  ],
  [
    'OpenRouter word',
    [delta('r1', 'Hel'), delta('r2', 'lo')],
    ['think:r1', 'text:Hello'],
    Providers.OPENROUTER,
  ],
  [
    'word before a tool',
    [{ content: 'Hel' }, { ...delta('r', 'lo'), tool_call_chunks: start }],
    ['text:Hello', tool],
  ],
  [
    'reasoning inside inline tags',
    [{ content: '<think>a' }, delta('x', 'b</think>answer')],
    ['think:<think>ab</think>', 'text:answer'],
  ],
  ['array', [{ content: [thought, text] }], ['think:r', 'text:a']],
  [
    'array with string reasoning',
    [{ content: [text], additional_kwargs: { reasoning: 'r' } }],
    ['think:r', 'text:a'],
  ],
  [
    'tags',
    [{ content: '<think>r</think>a' }],
    ['think:<think>r</think>', 'text:a'],
  ],
  ['mirrored', [delta('a', 'a')], ['text:a']],
  [
    'empty and usage',
    [
      delta(''),
      delta('', 'a'),
      {
        content: '',
        usage_metadata: { input_tokens: 1, output_tokens: 1, total_tokens: 2 },
      },
    ],
    ['text:a'],
  ],
])('streams %s', async (_, chunks, expected, provider = Providers.OPENAI) => {
  expect(await stream(chunks, provider)).toEqual(expected);
});

it.each(['a', ''])('keeps reasoning and "%s" before a tool', async (answer) => {
  const parts = await stream([
    { ...delta('r', answer), tool_call_chunks: start },
  ]);
  expect(parts.filter(Boolean)).toEqual(
    answer ? ['think:r', 'text:a', tool] : ['think:r', tool]
  );
});

it('shows the text after a tool continuation carrying reasoning', async () => {
  const parts = await stream([
    delta('r1'),
    { content: '', tool_call_chunks: start },
    { ...delta('r2'), tool_call_chunks: [{ index: 0, args: '{}' }] },
    { content: 'a' },
  ]);
  expect(parts.filter(Boolean)).toEqual(['think:r1', tool, 'text:a']);
});

it.each([Providers.GOOGLE, Providers.VERTEXAI])(
  'keeps %s thoughts beside non-text parts',
  async (provider) => {
    for (const type of ['executableCode', 'inlineData']) {
      const parts = await stream(
        [{ content: [{ type }], additional_kwargs: { reasoning: 'r' } }],
        provider
      );
      expect(parts).toEqual(['text:r']);
    }
    const call = {
      content: [
        { type: 'functionCall', functionCall: { name: 'lookup', args: {} } },
      ],
      tool_call_chunks: start,
    };
    const parts = await stream(
      [{ ...call, additional_kwargs: { reasoning: 'r' } }],
      provider
    );
    expect(parts).toEqual(
      await stream(
        [{ content: '', additional_kwargs: { reasoning: 'r' } }, call],
        provider
      )
    );
    expect(parts.filter(Boolean)).toEqual(['think:r', tool]);
  }
);

it('defers non-streamed and OpenRouter final reasoning', async () => {
  expect(await stream([delta('r', 'a')], Providers.OPENAI, true)).toEqual([]);
  expect(
    await stream(
      [
        {
          content: 'a',
          additional_kwargs: {
            reasoning: 'r',
            reasoning_details: [{ type: 'reasoning.text', text: 'r' }],
          },
        },
      ],
      Providers.OPENROUTER
    )
  ).toEqual([]);
});

it.each([true, false])(
  'uses the populated OpenAI reasoning alias (streaming %s)',
  async (streaming) => {
    const message = {
      role: 'assistant',
      content: 'a',
      reasoning: 'r',
      reasoning_content: '',
    };
    const payload = JSON.stringify({
      id: 'id',
      model: 'custom',
      created: 0,
      choices: [
        {
          index: 0,
          finish_reason: 'stop',
          [streaming ? 'delta' : 'message']: message,
        },
      ],
    });
    const model = new ChatOpenAI({
      model: 'custom',
      apiKey: 'test',
      streaming,
      maxRetries: 0,
      configuration: {
        baseURL: 'http://vllm.local/v1',
        fetch: async () =>
          new Response(
            streaming ? 'data: ' + payload + '\n\ndata: [DONE]\n\n' : payload,
            {
              headers: {
                'content-type': streaming
                  ? 'text/event-stream'
                  : 'application/json',
              },
            }
          ),
      },
    });
    const result = await model.invoke('hi');
    expect(result.additional_kwargs.reasoning_content).toBe('r');
  }
);

it.each([Providers.GOOGLE, Providers.VERTEXAI, Providers.OPENAI])(
  'keeps the same tool slots as separate reasoning and call chunks for %s',
  async (provider) => {
    const key =
      provider === Providers.OPENAI ? 'reasoning_content' : 'reasoning';
    const reason = { content: '', additional_kwargs: { [key]: 'r' } };
    const calls = ['one', 'two'].map((id) => ({
      content: '',
      tool_calls: [{ id, name: 'lookup', args: {} }],
      tool_call_chunks: [{ id, name: 'lookup', args: '{}', index: 0 }],
    }));
    const mixed = calls.map((call) => ({ ...call, ...reason }));
    const separate = calls.flatMap((call) => [reason, call]);
    const parts = await stream(mixed, provider);
    expect(parts).toEqual(await stream(separate, provider));
    expect(parts).toEqual(['think:rr', undefined, tool, undefined, tool]);
  }
);

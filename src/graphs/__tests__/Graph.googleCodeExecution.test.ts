import { AIMessageChunk, HumanMessage } from '@langchain/core/messages';
import type { EnhancedGenerateContentResponse } from '@google/generative-ai';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import {
  mapGenerateContentResultToChatResult,
  convertResponseContentToChatGenerationChunk,
} from '@/llm/google/utils/common';
import { ContentTypes, GraphEvents, Providers } from '@/common';
import { createContentAggregator } from '@/stream';
import { Run } from '@/run';

const model = 'gemini-3.5-flash';
const parts = [
  {
    executableCode: { language: 'PYTHON', code: 'print(1 + 1)' },
    thoughtSignature: 'code-signature',
  },
  { codeExecutionResult: { outcome: 'OUTCOME_OK', output: '2\n' } },
  { inlineData: { mimeType: 'image/png', data: 'iVBORw0=' } },
  { text: 'The answer is 2.' },
];
const expected = [
  {
    type: ContentTypes.TEXT,
    text: '\n```PYTHON\nprint(1 + 1)\n```\n\n```\n2\n\n```\nThe answer is 2.',
  },
];

function response(
  responseParts: Array<Record<string, unknown>>
): EnhancedGenerateContentResponse {
  return {
    candidates: [
      { content: { role: 'model', parts: responseParts }, index: 0 },
    ],
  } as unknown as EnhancedGenerateContentResponse;
}

class FixedModel implements t.ChatModel {
  constructor(
    private readonly chunks: AIMessageChunk[],
    private readonly streaming: boolean
  ) {}

  async invoke(_messages: BaseMessage[]): Promise<AIMessageChunk> {
    return this.chunks.reduce((acc, chunk) => acc.concat(chunk));
  }

  get stream():
    | ((messages: BaseMessage[]) => Promise<AsyncIterable<AIMessageChunk>>)
    | undefined {
    if (!this.streaming) return undefined;
    const chunks = this.chunks;
    return async () =>
      (async function* streamChunks(): AsyncGenerator<AIMessageChunk> {
        for (const chunk of chunks) {
          yield chunk;
        }
      })();
  }
}

async function runWith(chat: t.ChatModel): Promise<unknown[]> {
  const { contentParts, aggregateContent } = createContentAggregator();
  const aggregate = {
    handle: (event: string, data: t.StreamEventData): void =>
      aggregateContent({ event, data } as Parameters<
        typeof aggregateContent
      >[0]),
  };
  const run = await Run.create<t.IState>({
    runId: 'google-code-execution',
    graphConfig: {
      type: 'standard',
      llmConfig: { provider: Providers.GOOGLE, streamUsage: false },
    },
    returnContent: true,
    skipCleanup: true,
    customHandlers: {
      [GraphEvents.ON_RUN_STEP]: aggregate,
      [GraphEvents.ON_MESSAGE_DELTA]: aggregate,
    },
  });
  if (!run.Graph) throw new Error('Expected graph to be initialized');
  run.Graph.overrideModel = chat;
  await run.processStream(
    { messages: [new HumanMessage('compute')] },
    {
      configurable: { thread_id: 'google-code-execution' },
      version: 'v2',
    }
  );
  return contentParts;
}

describe('Gemini code execution output', () => {
  it('renders streamed code, output and answer as one text part', async () => {
    const chunks = [[parts[0]], [parts[1], parts[2]], [parts[3]]].map(
      (chunkParts, index) =>
        convertResponseContentToChatGenerationChunk(response(chunkParts), {
          index,
          model,
        })?.message as AIMessageChunk
    );

    expect(await runWith(new FixedModel(chunks, true))).toEqual(expected);
  });

  it('renders the same text when the model is invoked without streaming', async () => {
    const message = mapGenerateContentResultToChatResult(response(parts), {
      model,
      usageMetadata: undefined,
    }).generations[0].message as AIMessageChunk;

    expect(await runWith(new FixedModel([message], false))).toEqual(expected);
  });
});

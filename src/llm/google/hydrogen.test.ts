import { afterEach, describe, expect, jest, test } from '@jest/globals';
import {
  AIMessage,
  AIMessageChunk,
  HumanMessage,
} from '@langchain/core/messages';
import type { EnhancedGenerateContentResponse } from '@google/generative-ai';
import type { UsageMetadata } from '@langchain/core/messages';
import { toLangChainContent } from '@/messages/langchain';
import { CustomChatGoogleGenerativeAI } from './index';
import { GoogleTransport } from './transport';

const response: EnhancedGenerateContentResponse = {
  text: () => 'Answer.',
  functionCall: () => undefined,
  functionCalls: () => [],
  candidates: [
    {
      content: {
        role: 'model',
        parts: [{ text: 'Answer.' }],
      },
      index: 0,
    },
  ],
};

function createModel(): CustomChatGoogleGenerativeAI {
  return new CustomChatGoogleGenerativeAI({
    model: 'gemini-4-hydrogen',
    apiKey: 'test-key',
    thinkingConfig: { thinkingLevel: 'XHIGH' },
    _lc_stream_delay: 0,
  });
}

async function usageOf(
  stream: boolean,
  usageMetadata: NonNullable<EnhancedGenerateContentResponse['usageMetadata']>
): Promise<UsageMetadata | undefined> {
  const responseWithUsage = { ...response, usageMetadata };
  const model = createModel();
  if (!stream) {
    jest
      .spyOn(GoogleTransport.prototype, 'generateContent')
      .mockResolvedValue({ response: responseWithUsage });
    const result = await model._generate([new HumanMessage('Question.')], {});
    return (result.generations[0].message as AIMessage).usage_metadata;
  }
  async function* responses(): AsyncGenerator<EnhancedGenerateContentResponse> {
    yield responseWithUsage;
  }
  jest
    .spyOn(GoogleTransport.prototype, 'generateContentStream')
    .mockResolvedValue({
      stream: responses(),
    });
  let combined = new AIMessageChunk('');
  for await (const chunk of model._streamResponseChunks(
    [new HumanMessage('Question.')],
    {}
  )) {
    if (!(chunk.message instanceof AIMessageChunk))
      throw new Error('Expected AI chunk');
    combined = combined.concat(chunk.message);
  }
  return combined.usage_metadata;
}

describe('Google Hydrogen request configuration', () => {
  test.each([false, true])(
    'counts thinking as output and cached input on stream=%s @scenario:google-thinking-usage',
    async (stream) => {
      const usageMetadata = {
        promptTokenCount: 3,
        candidatesTokenCount: 2,
        totalTokenCount: 9,
        thoughtsTokenCount: 4,
        cachedContentTokenCount: 1,
        promptTokensDetails: [],
      };
      const usage = await usageOf(stream, usageMetadata);
      expect(usage).toMatchObject({
        input_tokens: 3,
        output_tokens: 6,
        total_tokens: 9,
        input_token_details: { cache_read: 1 },
      });
    }
  );

  test.each([false, true])(
    'reports a missing cached count as zero reads on stream=%s',
    async (stream) => {
      const usage = await usageOf(stream, {
        promptTokenCount: 3,
        candidatesTokenCount: 2,
        totalTokenCount: 5,
      });
      expect(usage?.input_token_details).toEqual({ cache_read: 0 });
    }
  );

  test.each(['application/pdf', 'image/png', 'audio/wav', 'video/mp4'])(
    'serializes supported media %s @scenario:google-hydrogen-media',
    async (mimeType) => {
      const model = createModel();
      const generate = jest
        .spyOn(GoogleTransport.prototype, 'generateContent')
        .mockResolvedValue({ response });
      const message = new HumanMessage({
        content: toLangChainContent([
          { type: 'text', text: 'Describe.' },
          { type: 'media', mimeType, data: 'AA==' },
        ]),
      });
      await model._generate([message], {});
      expect(generate.mock.calls[0][0]).toMatchObject({
        contents: [
          {
            role: 'user',
            parts: [
              { text: 'Describe.' },
              { inlineData: { mimeType, data: 'AA==' } },
            ],
          },
        ],
      });
    }
  );

  afterEach(() => {
    jest.restoreAllMocks();
  });
  test('forwards XHIGH and strips trailing model prefill on invoke @scenario:google-hydrogen-invoke', async () => {
    const model = createModel();
    const generate = jest
      .spyOn(GoogleTransport.prototype, 'generateContent')
      .mockResolvedValue({ response });
    await model._generate(
      [new HumanMessage('Question.'), new AIMessage('Draft.')],
      {}
    );
    expect(generate.mock.calls[0][0]).toMatchObject({
      contents: [{ role: 'user', parts: [{ text: 'Question.' }] }],
    });
    expect(generate.mock.calls[0][0]).toMatchObject({
      generationConfig: { thinkingConfig: { thinkingLevel: 'XHIGH' } },
    });
  });

  test('strips trailing model prefill on stream @scenario:google-hydrogen-stream', async () => {
    const model = createModel();
    async function* responses(): AsyncGenerator<EnhancedGenerateContentResponse> {
      yield response;
    }
    const generate = jest
      .spyOn(GoogleTransport.prototype, 'generateContentStream')
      .mockResolvedValue({
        stream: responses(),
      });
    const chunks = [];
    for await (const chunk of model._streamResponseChunks(
      [new HumanMessage('Question.'), new AIMessage('Draft.')],
      {}
    ))
      chunks.push(chunk);
    expect(chunks).toHaveLength(1);
    expect(generate.mock.calls[0][0]).toMatchObject({
      contents: [{ role: 'user', parts: [{ text: 'Question.' }] }],
    });
  });
});

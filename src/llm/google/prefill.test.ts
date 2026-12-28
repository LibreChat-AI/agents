import { once } from 'node:events';
import { createServer } from 'node:http';
import { describe, expect, test } from '@jest/globals';
import {
  AIMessage,
  HumanMessage,
  SystemMessage,
} from '@langchain/core/messages';
import type { GenerateContentRequest } from '@google/generative-ai';
import type { GeminiRequest } from '@langchain/google-common';
import type { BaseMessage } from '@langchain/core/messages';
import { CustomChatGoogleGenerativeAI } from './index';
import { ChatVertexAI } from '@/llm/vertexai';

const question = { role: 'user', parts: [{ text: 'Question.' }] };
const draft = { role: 'model', parts: [{ text: 'Draft.' }] };

/** What "continue this reply" and "edit this reply" hand to the model. */
const prefilled: BaseMessage[] = [
  new SystemMessage('Be brief.'),
  new HumanMessage('Question.'),
  new AIMessage('Draft.'),
];

const answer = JSON.stringify({
  candidates: [
    { index: 0, content: { role: 'model', parts: [{ text: 'Answer.' }] } },
  ],
});

class InspectableVertex extends ChatVertexAI {
  format(messages: BaseMessage[]): Promise<GeminiRequest> {
    return this.connection.formatData(
      messages,
      this.invocationParams({})
    ) as Promise<GeminiRequest>;
  }
}

async function answerText(
  client: CustomChatGoogleGenerativeAI,
  streaming: boolean
): Promise<string> {
  if (!streaming) {
    return (await client.invoke(prefilled)).text;
  }
  let text = '';
  for await (const chunk of await client.stream(prefilled)) {
    text += chunk.text;
  }
  return text;
}

/** Runs one real request against a local server and returns the body it got. */
async function googleBody(
  model: string,
  streaming: boolean
): Promise<GenerateContentRequest> {
  let body = '';
  const server = createServer((request, response) => {
    request.setEncoding('utf8');
    request.on('data', (chunk: string) => {
      body += chunk;
    });
    request.on('end', () => {
      response.writeHead(200, {
        'content-type': streaming ? 'text/event-stream' : 'application/json',
      });
      response.end(streaming ? `data: ${answer}\n\n` : answer);
    });
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const address = server.address();
  if (address == null || typeof address === 'string') {
    throw new Error('Missing port');
  }
  const client = new CustomChatGoogleGenerativeAI({
    model,
    apiKey: 'test-key',
    baseUrl: `http://127.0.0.1:${address.port}`,
    _lc_stream_delay: 0,
    maxRetries: 0,
  });
  try {
    expect(await answerText(client, streaming)).toBe('Answer.');
  } finally {
    server.closeAllConnections();
    server.close();
  }
  return JSON.parse(body) as GenerateContentRequest;
}

async function vertexBody(model: string): Promise<GeminiRequest> {
  return new InspectableVertex({
    model,
    apiKey: 'test-key',
    location: 'global',
  }).format(prefilled);
}

describe('history ending with a model turn', () => {
  describe.each([
    'gemini-4-carbon',
    'gemini-4-neon',
    'gemini-4-argon',
    'gemini-4-hydrogen',
    'gemini-helium',
    'gemini-3.5-flash-lite',
    'gemini-3.8-flash',
  ])('%s', (model) => {
    test.each([false, true])(
      'is sent to Google without it, streaming=%s',
      async (streaming) => {
        const body = await googleBody(model, streaming);
        expect(body.contents).toEqual([question]);
      }
    );

    test('is formatted for Vertex without it', async () => {
      const body = await vertexBody(model);
      expect(body.contents).toEqual([question]);
    });
  });

  describe.each(['gemini-2.5-pro', 'gemini-3.5-flash'])('%s', (model) => {
    test.each([false, true])(
      'is sent to Google unchanged, streaming=%s',
      async (streaming) => {
        const body = await googleBody(model, streaming);
        expect(body.contents).toEqual([question, draft]);
      }
    );

    test('is formatted for Vertex unchanged', async () => {
      const body = await vertexBody(model);
      expect(body.contents).toEqual([question, draft]);
    });
  });
});

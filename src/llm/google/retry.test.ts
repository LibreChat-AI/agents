import { once } from 'node:events';
import { createServer } from 'node:http';
import { HumanMessage } from '@langchain/core/messages';
import { setTimeout as sleep } from 'node:timers/promises';
import { describe, expect, jest, test } from '@jest/globals';
import type { OutgoingHttpHeaders, ServerResponse } from 'node:http';
import { CustomChatGoogleGenerativeAI } from './index';
import { ChatVertexAI } from '@/llm/vertexai';

const question = [new HumanMessage('Question.')];
/** Google sends this sentence for a per-minute limit as well as for a spent daily one. */
const QUOTA_SENTENCE =
  'You exceeded your current quota, please check your plan and billing details.';

type Refusal = {
  message?: string;
  headers?: OutgoingHttpHeaders;
  details?: object[];
  /** Sends the body wrapped in a list, as Google's REST streaming and some gateways do. */
  list?: boolean;
};

const retryInfo = (retryDelay: string): object => ({
  '@type': 'type.googleapis.com/google.rpc.RetryInfo',
  retryDelay,
});
const quota = (quotaId: string, quotaValue?: string): object => ({
  '@type': 'type.googleapis.com/google.rpc.QuotaFailure',
  violations: [{ quotaId, quotaValue }],
});
const perMinute = quota('GenerateRequestsPerMinutePerProjectPerModel-FreeTier');
const perDay = quota('GenerateRequestsPerDayPerProjectPerModel-FreeTier');

const answer = {
  candidates: [
    { index: 0, content: { role: 'model', parts: [{ text: 'Answer.' }] } },
  ],
};

function refuse(response: ServerResponse, refusal: Refusal): void {
  response.writeHead(429, {
    'content-type': 'application/json',
    ...refusal.headers,
  });
  const body = {
    error: {
      code: 429,
      message: refusal.message ?? 'Resource has been exhausted.',
      status: 'RESOURCE_EXHAUSTED',
      details: refusal.details,
    },
  };
  response.end(JSON.stringify(refusal.list === true ? [body] : body));
}

function reply(response: ServerResponse, streaming: boolean): void {
  if (!streaming) {
    response.writeHead(200, { 'content-type': 'application/json' });
    response.end(JSON.stringify(answer));
    return;
  }
  response.writeHead(200, { 'content-type': 'text/event-stream' });
  response.end(`data: ${JSON.stringify(answer)}\n\n`);
}

/** Refuses the first `refusals` requests and answers the rest, counting both. */
async function withProvider(
  refusal: Refusal,
  refusals: number,
  run: (
    model: CustomChatGoogleGenerativeAI,
    requests: number[]
  ) => Promise<void>
): Promise<void> {
  const requests: number[] = [];
  const server = createServer((request, response) => {
    requests.push(performance.now());
    if (requests.length <= refusals) return refuse(response, refusal);
    reply(response, request.url?.includes('streamGenerateContent') === true);
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  const address = server.address();
  if (address == null || typeof address === 'string')
    throw new Error('Missing port');
  try {
    await run(
      new CustomChatGoogleGenerativeAI({
        baseUrl: `http://127.0.0.1:${address.port}`,
        apiKey: 'test-key',
        model: 'gemini-2.5-flash',
        _lc_stream_delay: 0,
        maxRetries: 2,
      }),
      requests
    );
  } finally {
    server.closeAllConnections();
    server.close();
  }
}

async function ask(
  model: CustomChatGoogleGenerativeAI,
  streaming: boolean,
  signal?: AbortSignal
): Promise<string> {
  if (!streaming) {
    const result = await model._generate(question, { signal });
    return result.generations[0].text;
  }
  let text = '';
  for await (const chunk of model._streamResponseChunks(question, { signal })) {
    text += chunk.text;
  }
  return text;
}

describe.each([
  ['streamed', true],
  ['plain', false],
])('Google 429 on a %s request', (_name, streaming) => {
  test.each<[string, Refusal]>([
    ['a Retry-After header', { headers: { 'retry-after': '3' } }],
    ['the delay in the body', { details: [retryInfo('3s')] }],
    ['the delay in a listed body', { details: [retryInfo('3s')], list: true }],
    [
      'a per-minute quota, in the sentence a spent quota uses',
      { message: QUOTA_SENTENCE, details: [perMinute, retryInfo('3s')] },
    ],
  ])('waits as long as %s asks and tries again', async (_case, refusal) => {
    await withProvider(refusal, 1, async (model, requests) => {
      await expect(ask(model, streaming)).resolves.toBe('Answer.');
      expect(requests).toHaveLength(2);
      expect(requests[1] - requests[0]).toBeGreaterThanOrEqual(2990);
    });
  });

  test.each<[string, Refusal]>([
    ['no waiting time', {}],
    ['a wait over 60 seconds', { headers: { 'retry-after': '600' } }],
    ['a delay over 60 seconds in the body', { details: [retryInfo('3600s')] }],
    [
      'a daily limit',
      { headers: { 'retry-after': '1' }, details: [perDay, retryInfo('1s')] },
    ],
    [
      'a spent quota with no window named',
      { message: QUOTA_SENTENCE, headers: { 'retry-after': '1' } },
    ],
    [
      'a model the plan does not include',
      {
        message: `${QUOTA_SENTENCE} limit: 0`,
        details: [perMinute, retryInfo('1s')],
      },
    ],
    [
      'a spending cap',
      {
        message: 'Your project has exceeded its spending cap.',
        headers: { 'retry-after': '1' },
      },
    ],
    [
      'spent prepaid credits',
      {
        message: 'Your prepayment credits are depleted.',
        details: [retryInfo('1s')],
      },
    ],
    [
      'a daily limit whose sentence says when to try again',
      {
        message: 'Resource has been exhausted. Please try again in 1s.',
        details: [perDay],
      },
    ],
    [
      'a daily limit written in lower case',
      {
        headers: { 'retry-after': '1' },
        details: [quota('generate_requests_per_day')],
      },
    ],
    [
      'a quota of zero',
      { details: [quota('GenerateRequestsPerMinute', '0'), retryInfo('1s')] },
    ],
  ])('fails at once for %s', async (_case, refusal) => {
    await withProvider(refusal, 3, async (model, requests) => {
      await expect(ask(model, streaming)).rejects.toMatchObject({
        status: 429,
        lc_error_code: 'MODEL_RATE_LIMIT',
      });
      expect(requests).toHaveLength(1);
    });
  });

  test('gives up after two repeats', async () => {
    await withProvider(
      { headers: { 'retry-after': '1' } },
      5,
      async (model, requests) => {
        await expect(ask(model, streaming)).rejects.toMatchObject({
          status: 429,
        });
        expect(requests).toHaveLength(3);
      }
    );
  }, 20000);

  test('sends nothing after a Stop during the wait', async () => {
    await withProvider(
      { headers: { 'retry-after': '2' } },
      3,
      async (model, requests) => {
        const stop = new AbortController();
        setTimeout(() => stop.abort(), 300);
        await expect(ask(model, streaming, stop.signal)).rejects.toThrow(
          /abort/i
        );
        await sleep(4500);
        expect(requests).toHaveLength(1);
      }
    );
  }, 20000);
});

describe('the error a Google 429 raises', () => {
  test('carries the header the wait needs and no other', async () => {
    const headers = {
      'retry-after': '600',
      'set-cookie': 'session=made-up',
      'x-goog-api-key': 'made-up',
    };
    await withProvider({ headers }, 1, async (model) => {
      await expect(ask(model, true)).rejects.toMatchObject({
        headers: { 'retry-after': '600' },
      });
      await withProvider({ headers }, 1, async (other) => {
        const error = await ask(other, true).catch((e: Error) => e);
        expect(JSON.stringify(error)).not.toContain('made-up');
      });
    });
  });
});

/** Vertex has its own client and its own rules for repeating, which stay as they were. */
describe.each([
  ['streamed', true],
  ['plain', false],
])('Vertex 429 on a %s request', (_name, streaming) => {
  async function run(
    refusal: Refusal,
    refusals: number
  ): Promise<{ requests: number[]; answered: Promise<unknown> }> {
    const requests: number[] = [];
    const spy = jest.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      requests.push(performance.now());
      const error = {
        code: 429,
        message: refusal.message ?? 'Resource exhausted.',
        status: 'RESOURCE_EXHAUSTED',
        details: refusal.details,
      };
      if (requests.length <= refusals) {
        return new Response(JSON.stringify({ error }), {
          status: 429,
          headers: refusal.headers as Record<string, string> | undefined,
        });
      }
      return new Response(JSON.stringify(streaming ? [answer] : answer), {
        status: 200,
      });
    });
    const model = new ChatVertexAI({
      model: 'gemini-2.5-flash',
      apiKey: 'test-key',
      location: 'us-central1',
      maxRetries: 2,
      _lc_stream_delay: 0,
    });
    const answered = (async (): Promise<void> => {
      if (!streaming) {
        await model.invoke(question);
        return;
      }
      for await (const chunk of model._streamResponseChunks(question, {})) {
        void chunk;
      }
    })();
    await answered.catch(() => undefined);
    spy.mockRestore();
    return { requests, answered };
  }

  test.each<[string, Refusal]>([
    ['a Retry-After header', { headers: { 'retry-after': '3' } }],
    ['the delay in the body', { details: [retryInfo('3s')] }],
  ])('waits as long as %s asks and tries again', async (_case, refusal) => {
    const { requests, answered } = await run(refusal, 1);
    await expect(answered).resolves.toBeUndefined();
    expect(requests).toHaveLength(2);
    expect(requests[1] - requests[0]).toBeGreaterThanOrEqual(2990);
  });

  test.each<[string, Refusal]>([
    ['a wait over 60 seconds', { details: [retryInfo('600s')] }],
    ['a daily limit', { details: [perDay, retryInfo('1s')] }],
    ['a spending cap', { message: 'Your spending cap is reached.' }],
  ])('gives up at once on %s', async (_case, refusal) => {
    const { requests, answered } = await run(refusal, 1);
    await expect(answered).rejects.toMatchObject({
      lc_error_code: 'MODEL_RATE_LIMIT',
    });
    expect(requests).toHaveLength(1);
  });

  test('keeps repeating a 429 that names no wait', async () => {
    const { requests, answered } = await run({}, 1);
    await expect(answered).resolves.toBeUndefined();
    expect(requests).toHaveLength(2);
  });
});

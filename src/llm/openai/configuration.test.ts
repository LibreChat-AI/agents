import { expect, test } from '@jest/globals';
import { ChatDeepSeek, ChatMoonshot, ChatOpenAI, ChatXAI } from './index';
import { ChatOpenRouter } from '@/llm/openrouter';

function capture(): {
  requests: { url: URL; init?: RequestInit }[];
  fetch: typeof fetch;
  } {
  const requests: { url: URL; init?: RequestInit }[] = [];
  return {
    requests,
    fetch: async (input, init): Promise<Response> => {
      requests.push({ url: new URL(String(input)), init });
      throw new Error('Intercepted test request');
    },
  };
}

test.each([ChatOpenAI, ChatDeepSeek, ChatMoonshot, ChatOpenRouter, ChatXAI])(
  '%p sends its requests with the whole configuration',
  async (Client) => {
    const { requests, fetch } = capture();
    /** Carries the proxy and the response time limits. */
    const dispatcher = { dispatch: (): boolean => false };
    const fetchOptions: Record<string, unknown> = { dispatcher };
    const model = new Client({
      model: 'test-model',
      apiKey: 'test-key',
      maxRetries: 0,
      configuration: {
        fetch,
        fetchOptions,
        project: 'team-project',
        organization: 'team-organization',
        baseURL: 'https://gateway.example/v1',
        defaultQuery: { tag: 'blue' },
        defaultHeaders: { 'X-Team': 'blue' },
      },
    });

    await expect(model.invoke('hello')).rejects.toThrow('Connection error.');

    const [{ url, init }] = requests;
    const headers = new Headers(init?.headers);
    expect(url.href).toBe(
      'https://gateway.example/v1/chat/completions?tag=blue'
    );
    expect(init).toMatchObject(fetchOptions);
    expect(headers.get('x-team')).toBe('blue');
    expect(headers.get('authorization')).toBe('Bearer test-key');
    expect(headers.get('openai-project')).toBe('team-project');
    expect(headers.get('openai-organization')).toBe('team-organization');
  }
);

test('xAI keeps its own address when the configuration names none', async () => {
  const { requests, fetch } = capture();
  const model = new ChatXAI({
    model: 'grok-4',
    apiKey: 'test-key',
    maxRetries: 0,
    configuration: { fetch },
  });

  await expect(model.invoke('hello')).rejects.toThrow('Connection error.');

  expect(requests[0].url.href).toBe('https://api.x.ai/v1/chat/completions');
});

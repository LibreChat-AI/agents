import { HumanMessage } from '@langchain/core/messages';
import { AzureChatOpenAI, ChatOpenAI } from './index';
import { ChatOpenRouter } from '@/llm/openrouter';

type Fields = {
  model: string;
  useResponsesApi?: boolean;
  reasoning?: { summary: 'auto' };
};

const tool = {
  type: 'function' as const,
  function: { name: 'noop', parameters: { type: 'object', properties: {} } },
};

/** Sends one request and returns the path it went to. */
async function requestedPath(
  provider: 'openai' | 'compatible' | 'azure' | 'openrouter',
  fields: Fields,
  streaming: boolean,
  withTool = false
): Promise<string> {
  let requested = '';
  const common = {
    ...fields,
    streaming,
    apiKey: 'offline',
    maxRetries: 0,
    configuration: {
      baseURL:
        provider === 'openai'
          ? 'https://api.openai.com/v1'
          : 'https://offline.invalid/v1',
      fetch: async (url: RequestInfo | URL): Promise<Response> => {
        requested = new URL(String(url)).pathname;
        return Response.json(
          { error: { message: 'Captured' } },
          { status: 400 }
        );
      },
    },
  };
  const create = {
    openai: () => new ChatOpenAI(common),
    compatible: () => new ChatOpenAI(common),
    openrouter: () => new ChatOpenRouter(common),
    azure: () =>
      new AzureChatOpenAI({
        ...common,
        azureOpenAIApiKey: 'offline',
        azureOpenAIApiInstanceName: 'offline',
        azureOpenAIApiDeploymentName: 'deployment',
        azureOpenAIApiVersion: '2025-04-01-preview',
      }),
  };
  const model = create[provider]();
  await expect(
    (withTool ? model.bindTools([tool]) : model).invoke([
      new HumanMessage('Hi'),
    ])
  ).rejects.toThrow('Captured');
  return requested;
}

const providers = ['openai', 'compatible', 'azure', 'openrouter'] as const;

describe.each(providers)('which API serves a request: %s', (provider) => {
  it.each([
    'gpt-5.5',
    'gpt-5.6',
    'gpt-5.6-luna',
    'openai/gpt-5.6-sol',
    'gpt-6-luna',
  ])('follows useResponsesApi for %s', async (model) => {
    for (const streaming of [false, true]) {
      for (const useResponsesApi of [undefined, false]) {
        expect(
          await requestedPath(provider, { model, useResponsesApi }, streaming)
        ).toMatch(/\/chat\/completions$/);
      }
      expect(
        await requestedPath(
          provider,
          { model, useResponsesApi: true },
          streaming
        )
      ).toMatch(/\/responses$/);
    }
  });

  it.each([false, true])(
    'keeps the chosen API with a bound tool, streaming=%s',
    async (streaming) => {
      const model = 'gpt-5.6-luna';
      expect(
        await requestedPath(
          provider,
          { model, useResponsesApi: false },
          streaming,
          true
        )
      ).toMatch(/\/chat\/completions$/);
      expect(
        await requestedPath(
          provider,
          { model, useResponsesApi: true },
          streaming,
          true
        )
      ).toMatch(/\/responses$/);
    }
  );

  it('still sends what only the Responses API has to the Responses API', async () => {
    const requests: Fields[] = [{ model: 'gpt-5.6-codex' }];
    /** OpenRouter takes `reasoning` on Chat Completions too. */
    if (provider !== 'openrouter') {
      requests.push({ model: 'gpt-5.6', reasoning: { summary: 'auto' } });
    }
    for (const fields of requests) {
      expect(await requestedPath(provider, fields, false)).toMatch(
        /\/responses$/
      );
    }
  });
});

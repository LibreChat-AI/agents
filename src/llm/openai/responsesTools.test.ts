import { HumanMessage } from '@langchain/core/messages';
import { AzureChatOpenAI, ChatOpenAI } from './index';

type ModelCtor = typeof ChatOpenAI | typeof AzureChatOpenAI;

type WireTool = {
  type: string;
  name?: string;
  description?: string;
  parameters?: Record<string, unknown>;
  strict?: boolean | null;
  defer_loading?: boolean;
};

type CapturedBody = {
  stream?: boolean;
  tools?: WireTool[];
};

const weatherTool = {
  type: 'function' as const,
  function: {
    name: 'get_weather',
    description: 'Return weather for a city',
    parameters: {
      type: 'object',
      properties: { city: { type: 'string' } },
      required: ['city'],
    },
  },
};

const deferredTool = {
  type: 'function' as const,
  function: {
    name: 'lookup_later',
    description: 'Deferred tool loaded on demand',
    parameters: {
      type: 'object',
      properties: { query: { type: 'string' } },
      required: ['query'],
    },
  },
  defer_loading: true,
};

const builtInSearch = { type: 'web_search' as const };

async function captureResponsesBody(
  Model: ModelCtor,
  options: {
    streaming: boolean;
    strict?: boolean | null;
    modelKwargs?: Record<string, unknown>;
    bind?: boolean;
  }
): Promise<CapturedBody> {
  let capturedUrl = '';
  let capturedBody: CapturedBody | undefined;
  const fetch: typeof globalThis.fetch = async (url, init) => {
    capturedUrl = String(url);
    capturedBody = JSON.parse(String(init?.body)) as CapturedBody;
    return Response.json(
      { error: { message: 'Wire capture complete' } },
      { status: 400 }
    );
  };
  const model = new Model({
    apiKey: 'offline-test',
    azureOpenAIApiKey: 'offline-test',
    azureOpenAIApiInstanceName: 'offline-instance',
    azureOpenAIApiDeploymentName: 'offline-deployment',
    azureOpenAIApiVersion: '2025-04-01-preview',
    model: 'gpt-4.1',
    useResponsesApi: true,
    streaming: options.streaming,
    maxRetries: 0,
    ...(options.modelKwargs != null
      ? { modelKwargs: options.modelKwargs }
      : {}),
    configuration: {
      baseURL: 'https://offline.invalid/v1',
      fetch,
      maxRetries: 0,
    },
  });
  let runnable: {
    stream: typeof model.stream;
    invoke: typeof model.invoke;
  } = model;
  if (options.bind !== false) {
    const bindOptions =
      options.strict === undefined
        ? undefined
        : { strict: options.strict as boolean };
    runnable = model.bindTools(
      [weatherTool, deferredTool, builtInSearch],
      bindOptions
    );
  }
  const run = async (): Promise<void> => {
    if (options.streaming) {
      const stream = await runnable.stream([
        new HumanMessage('Weather in Rome?'),
      ]);
      for await (const chunk of stream) {
        void chunk;
      }
      return;
    }
    await runnable.invoke([new HumanMessage('Weather in Rome?')]);
  };
  await expect(run()).rejects.toThrow('Wire capture complete');
  expect(new URL(capturedUrl).pathname).toMatch(/\/responses$/);
  expect(capturedBody).toBeDefined();
  return capturedBody!;
}

test('sends strict false instead of null on Responses tools while preserving booleans, built-ins, and omitted modelKwargs', async () => {
  const expectedWeather = {
    type: 'function',
    name: 'get_weather',
    description: 'Return weather for a city',
    parameters: weatherTool.function.parameters,
  };
  const expectedDeferred = {
    type: 'function',
    name: 'lookup_later',
    description: 'Deferred tool loaded on demand',
    parameters: deferredTool.function.parameters,
    defer_loading: true,
  };

  for (const Model of [ChatOpenAI, AzureChatOpenAI] as const) {
    for (const streaming of [false, true]) {
      const unsetBody = await captureResponsesBody(Model, { streaming });
      expect(unsetBody.stream).toBe(streaming);
      expect(unsetBody.tools).toEqual([
        { ...expectedWeather, strict: false },
        { ...expectedDeferred, strict: false },
        builtInSearch,
      ]);
      expect('strict' in unsetBody.tools![2]).toBe(false);

      const nullBody = await captureResponsesBody(Model, {
        streaming,
        strict: null,
      });
      expect(nullBody.tools).toEqual([
        { ...expectedWeather, strict: false },
        { ...expectedDeferred, strict: false },
        builtInSearch,
      ]);
      expect('strict' in nullBody.tools![2]).toBe(false);

      for (const strict of [true, false]) {
        const explicitBody = await captureResponsesBody(Model, {
          streaming,
          strict,
        });
        expect(explicitBody.tools).toEqual([
          { ...expectedWeather, strict },
          { ...expectedDeferred, strict },
          builtInSearch,
        ]);
        expect('strict' in explicitBody.tools![2]).toBe(false);
      }
    }

    const kwargsBody = await captureResponsesBody(Model, {
      streaming: false,
      bind: false,
      modelKwargs: {
        tools: [
          { ...expectedWeather, strict: null },
          { ...expectedWeather, name: 'without_strict' },
          { ...expectedDeferred, strict: undefined },
          { ...expectedWeather, name: 'strict_on', strict: true },
          { ...expectedWeather, name: 'strict_off', strict: false },
          builtInSearch,
        ],
      },
    });
    expect(kwargsBody.tools).toEqual([
      { ...expectedWeather, strict: false },
      { ...expectedWeather, name: 'without_strict' },
      expectedDeferred,
      { ...expectedWeather, name: 'strict_on', strict: true },
      { ...expectedWeather, name: 'strict_off', strict: false },
      builtInSearch,
    ]);
    expect('strict' in kwargsBody.tools![1]).toBe(false);
    expect('strict' in kwargsBody.tools![2]).toBe(false);
    expect('strict' in kwargsBody.tools![5]).toBe(false);
  }
});

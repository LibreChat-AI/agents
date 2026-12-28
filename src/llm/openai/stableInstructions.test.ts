import { HumanMessage } from '@langchain/core/messages';
import type { ManagedRequestOptions } from '@/types/llm';
import { AzureChatOpenAI, ChatOpenAI } from './index';
import { AgentContext } from '@/agents/AgentContext';
import { Providers } from '@/common';

async function request(
  options: ManagedRequestOptions & { model: string },
  streaming = false,
  instructions = 'Stable',
  useResponsesApi = true
) {
  const azure = options.promptCacheBreakpoint === 'azure-standard';
  const clientOptions = { ...options, useResponsesApi, promptCacheKey: 'key' };
  const ctx = AgentContext.fromConfig({
    agentId: 'cache',
    provider: azure ? Providers.AZURE : Providers.OPENAI,
    clientOptions,
    instructions,
    conversation_instructions: 'Conversation',
    additional_instructions: 'Today',
  });
  const messages = await ctx.systemRunnable!.invoke([new HumanMessage('Hi')]);
  let body = '';
  const fields = {
    ...clientOptions,
    apiKey: 'offline',
    streaming,
    maxRetries: 0,
    configuration: {
      baseURL: 'https://offline.invalid/v1',
      fetch: async (_url: RequestInfo | URL, init?: RequestInit) => {
        body = String(init?.body);
        return Response.json(
          { error: { message: 'Captured' } },
          { status: 400 }
        );
      },
    },
  };
  const model = azure
    ? new AzureChatOpenAI({
      ...fields,
      azureOpenAIApiKey: 'offline',
      azureOpenAIApiInstanceName: 'offline',
      azureOpenAIApiDeploymentName: 'production',
      azureOpenAIApiVersion: '2025-04-01-preview',
    })
    : new ChatOpenAI(fields);
  await expect(model.invoke(messages)).rejects.toThrow('Captured');
  return JSON.parse(body) as { input?: object[]; messages?: object[] };
}

const native = {
  firstPartyEndpoint: true,
  model: 'gpt-5.6',
  promptCacheBreakpoint: 'openai',
} as const;

it.each([
  native,
  {
    ...native,
    model: 'production',
    promptCacheBreakpoint: 'azure-standard',
  } as const,
])(
  'marks only the stable Responses prefix for $model, retaining implicit caching',
  async (options) => {
    for (const streaming of [false, true]) {
      const body = await request(options, streaming);
      expect(body).not.toHaveProperty('prompt_cache_options');
      expect(body.input).toMatchObject([
        {
          content: [
            {
              type: 'input_text',
              text: 'Stable',
              prompt_cache_breakpoint: { mode: 'explicit' },
            },
            { type: 'input_text', text: '\n\nConversation\n\nToday' },
          ],
        },
        { role: 'user', content: 'Hi' },
      ]);
      expect(
        JSON.stringify(body).match(/prompt_cache_breakpoint/g)
      ).toHaveLength(1);
    }
  }
);

it.each([
  { ...native, firstPartyEndpoint: false },
  { ...native, model: 'gpt-5.5' },
  { ...native, promptCacheBreakpoint: undefined },
])('keeps the original Responses content for %j', async (options) => {
  const body = await request(options);
  expect(body.input?.[0]).toMatchObject({
    content: 'Stable\n\nConversation\n\nToday',
  });
});

it('leaves Chat Completions and dynamic-only prompts alone', async () => {
  expect(
    (await request(native, false, 'Stable', false)).messages?.[0]
  ).toMatchObject({
    content: 'Stable\n\nConversation\n\nToday',
  });
  expect((await request(native, false, '')).input?.[0]).toMatchObject({
    content: 'Conversation\n\nToday',
  });
});

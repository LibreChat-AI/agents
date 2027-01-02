// src/llm/invoke.alternation.test.ts
/**
 * `attemptInvoke` is the single funnel for primary, fallback and
 * summarization model calls, and it keys the alternation pass on the provider
 * ACTUALLY serving the call. This is the seam that protects a fallback: an
 * OpenAI primary that failed after a boundary injected two human turns hands
 * the same array to a Bedrock fallback, which rejects consecutive user turns.
 */
import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { RunnableLambda } from '@langchain/core/runnables';
import { convertMessagesToResponsesInput } from '@langchain/openai';
import {
  AIMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from '@langchain/core/messages';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import type { ChatGenerationChunk } from '@langchain/core/outputs';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import {
  addBedrockTailCacheControl,
  addTailCacheControl,
  isSyntheticMetaMessage,
  isVolatileCacheBlock,
  markVolatileCacheBlock,
} from '@/messages/cache';
import { _convertMessagesToAnthropicPayload } from '@/llm/anthropic/utils/message_inputs';
import {
  isFirstPartyAzureEndpoint,
  isOfficialOpenAIBaseURL,
} from '@/llm/endpointUrls';
import { prepareProviderRequest } from '@/llm/prepareProviderRequest';
import { getProviderMessageProvenance } from '@/messages/provenance';
import { _convertMessagesToOpenAIParams } from '@/llm/openai/utils';
import { coalesceAdjacentUserTurns } from '@/messages/alternation';
import { convertToConverseMessages } from '@/llm/bedrock/utils';
import { requiresStrictAlternation } from '@/llm/providers';
import { AzureChatOpenAI, ChatOpenAI } from '@/llm/openai';
import { formatAgentMessages } from '@/messages/format';
import { OMITTED_IMAGE_TEXT } from '@/messages/vision';
import { AgentContext } from '@/agents/AgentContext';
import { ContentTypes, Providers } from '@/common';
import { CustomAnthropic } from '@/llm/anthropic';
import { ChatOpenRouter } from '@/llm/openrouter';
import { StandardGraph } from '@/graphs/Graph';
import { FakeChatModel } from '@/llm/fake';
import { attemptInvoke } from './invoke';
import * as init from '@/llm/init';

const loadMistralModule = (): typeof import('@langchain/mistralai') => {
  const nodeModule = process.getBuiltinModule(
    'node:module'
  ) as typeof import('node:module');
  return nodeModule.createRequire(__filename)(
    '@langchain/mistralai'
  ) as typeof import('@langchain/mistralai');
};
const { convertMessagesToMistralMessages } = loadMistralModule();

class CapturingChatModel extends FakeChatModel {
  readonly invocations: BaseMessage[][] = [];
  clientConfig?: { baseURL?: string };
  azureOpenAIBasePath?: string;
  apiUrl?: string;
  clientOptions?: { baseURL?: string };
  useResponsesApi?: boolean;

  constructor(options?: {
    baseURL?: string;
    azureOpenAIBasePath?: string;
    apiUrl?: string;
    anthropicBaseURL?: string;
    useResponsesApi?: boolean;
  }) {
    super({ responses: ['ok'] });
    if (options?.baseURL != null) {
      this.clientConfig = { baseURL: options.baseURL };
    }
    this.azureOpenAIBasePath = options?.azureOpenAIBasePath;
    this.apiUrl = options?.apiUrl;
    if (options?.anthropicBaseURL != null) {
      this.clientOptions = { baseURL: options.anthropicBaseURL };
    }
    this.useResponsesApi = options?.useResponsesApi;
  }

  _useResponsesApi(): boolean {
    return this.useResponsesApi === true;
  }

  override async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun
  ): AsyncGenerator<ChatGenerationChunk> {
    this.invocations.push(messages);
    yield* super._streamResponseChunks(messages, options, runManager);
  }
}

const adjacentUserPayload = (): BaseMessage[] => [
  new HumanMessage({ content: 'question' }),
  new AIMessage({ content: 'partial answer' }),
  new HumanMessage({ content: 'hook context' }),
  new HumanMessage({ content: 'steer' }),
];

async function invokeAs(
  provider: Providers,
  messages: BaseMessage[] = adjacentUserPayload(),
  modelOptions?: ConstructorParameters<typeof CapturingChatModel>[0]
): Promise<BaseMessage[]> {
  const model = new CapturingChatModel(modelOptions);
  await attemptInvoke({
    model: model as unknown as t.ChatModel,
    messages,
    provider,
    onChunk: async () => undefined,
  });
  expect(model.invocations).toHaveLength(1);
  return model.invocations[0];
}

describe('attemptInvoke alternation funnel', () => {
  const ISOLATED_ENV_VARS = [
    'OPENAI_BASE_URL',
    'AZURE_OPENAI_BASE_PATH',
    'AZURE_OPENAI_ENDPOINT',
    'ANTHROPIC_BASE_URL',
  ];
  const originalEnv = new Map(
    ISOLATED_ENV_VARS.map((name) => [name, process.env[name]])
  );

  beforeEach(() => {
    for (const name of ISOLATED_ENV_VARS) {
      delete process.env[name];
    }
  });

  afterAll(() => {
    for (const [name, value] of originalEnv) {
      if (value == null) {
        delete process.env[name];
      } else {
        process.env[name] = value;
      }
    }
  });

  it('coalesces adjacent user turns when the serving provider is strict', async () => {
    const sent = await invokeAs(Providers.BEDROCK);
    expect(sent.map((m) => m.getType())).toEqual(['human', 'ai', 'human']);
    expect(sent[2].content).toEqual([
      { type: 'text', text: 'hook context' },
      { type: 'text', text: 'steer' },
    ]);
  });

  it('leaves the payload alone for a tolerant provider', async () => {
    const sent = await invokeAs(Providers.OPENAI);
    expect(sent.map((m) => m.getType())).toEqual([
      'human',
      'ai',
      'human',
      'human',
    ]);
  });

  it('is idempotent when the graph already coalesced for the primary', async () => {
    const model = new CapturingChatModel();
    const once = await invokeAs(Providers.BEDROCK);
    await attemptInvoke({
      model: model as unknown as t.ChatModel,
      messages: once,
      provider: Providers.BEDROCK,
      onChunk: async () => undefined,
    });
    expect(model.invocations[0].map((m) => m.getType())).toEqual([
      'human',
      'ai',
      'human',
    ]);
    expect(model.invocations[0][2].content).toEqual([
      { type: 'text', text: 'hook context' },
      { type: 'text', text: 'steer' },
    ]);
  });

  it.each([
    [
      'custom OpenAI chat endpoint',
      Providers.OPENAI,
      { baseURL: 'http://127.0.0.1:8000/v1' },
    ],
    [
      'custom OpenAI Responses endpoint',
      Providers.OPENAI,
      { baseURL: 'http://127.0.0.1:8000/v1', useResponsesApi: true },
    ],
    [
      'non-first-party Azure endpoint',
      Providers.AZURE,
      { azureOpenAIBasePath: 'https://foundry.services.ai.azure.com/models' },
    ],
    [
      'custom Anthropic proxy endpoint',
      Providers.ANTHROPIC,
      { apiUrl: 'https://proxy.example.com/anthropic' },
    ],
    ['OpenRouter', Providers.OPENROUTER, undefined],
    ['DeepSeek', Providers.DEEPSEEK, undefined],
    ['Google', Providers.GOOGLE, undefined],
    ['VertexAI', Providers.VERTEXAI, undefined],
    ['Mistral', Providers.MISTRAL, undefined],
  ])(
    'coalesces consecutive user turns after a dropped empty reply on %s',
    async (_label, provider, modelOptions) => {
      const { messages } = formatAgentMessages(
        [
          { role: 'user', content: 'Turn 1 prompt' },
          { role: 'assistant', content: [] },
          { role: 'user', content: 'Turn 2 after stop' },
        ],
        undefined,
        undefined,
        undefined,
        { legacyContent: true }
      );
      const sent = await invokeAs(provider, messages, modelOptions);
      expect(sent.map((m) => m.getType())).toEqual(['human']);
      const expectsBlocks =
        provider === Providers.ANTHROPIC ||
        provider === Providers.OPENROUTER ||
        provider === Providers.BEDROCK;
      expect(sent[0].content).toEqual(
        expectsBlocks
          ? [
            { type: 'text', text: 'Turn 1 prompt' },
            { type: 'text', text: 'Turn 2 after stop' },
          ]
          : 'Turn 1 prompt\n\nTurn 2 after stop'
      );
    }
  );

  it.each([
    [
      'official OpenAI',
      Providers.OPENAI,
      { baseURL: 'https://api.openai.com/v1' },
    ],
    [
      'official OpenAI Responses',
      Providers.OPENAI,
      { baseURL: 'https://api.openai.com/v1', useResponsesApi: true },
    ],
    [
      'first-party Azure',
      Providers.AZURE,
      {
        azureOpenAIBasePath:
          'https://my-org.openai.azure.com/openai/deployments',
      },
    ],
    [
      'official Anthropic',
      Providers.ANTHROPIC,
      { apiUrl: 'https://api.anthropic.com' },
    ],
  ])(
    'keeps first-party tolerant endpoints unchanged for %s',
    async (_label, provider, modelOptions) => {
      const sent = await invokeAs(
        provider,
        adjacentUserPayload(),
        modelOptions
      );
      expect(sent.map((m) => m.getType())).toEqual([
        'human',
        'ai',
        'human',
        'human',
      ]);
    }
  );

  it('preserves text, quotes, images, and files in order across dropped empty replies', async () => {
    const { messages } = formatAgentMessages([
      {
        role: 'user',
        content: [
          { type: ContentTypes.TEXT, text: '> quoted 1\n\nFirst message' },
          {
            type: 'image_url',
            image_url: { url: 'data:image/png;base64,AAAA' },
          },
          {
            type: 'file',
            source_type: 'base64',
            mime_type: 'application/pdf',
            data: 'JVBERi0=',
            metadata: { name: 'first.pdf' },
          },
        ],
      },
      {
        role: 'assistant',
        content: [{ type: ContentTypes.THINK, think: 'thinking before stop' }],
      },
      {
        role: 'user',
        content: [
          { type: ContentTypes.TEXT, text: '> quoted 2\n\nSecond message' },
          {
            type: 'image_url',
            image_url: { url: 'data:image/png;base64,BBBB' },
          },
        ],
      },
      {
        role: 'assistant',
        content: [{ type: ContentTypes.ERROR, error: 'provider failed' }],
      },
      {
        role: 'user',
        content: 'Third message after error',
      },
    ]);

    const sent = await invokeAs(Providers.OPENAI, messages, {
      baseURL: 'http://127.0.0.1:8000/v1',
    });

    expect(sent.map((m) => m.getType())).toEqual(['human']);
    expect(sent[0].content).toEqual([
      { type: 'text', text: '> quoted 1\n\nFirst message' },
      { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } },
      {
        type: 'file',
        source_type: 'base64',
        mime_type: 'application/pdf',
        data: 'JVBERi0=',
        metadata: { name: 'first.pdf' },
      },
      { type: 'text', text: '> quoted 2\n\nSecond message' },
      { type: 'image_url', image_url: { url: 'data:image/png;base64,BBBB' } },
      { type: 'text', text: 'Third message after error' },
    ]);
  });

  it('leaves already-alternating histories untouched on strict custom endpoints', async () => {
    const alternating = [
      new SystemMessage('System rules'),
      new HumanMessage('First question'),
      new AIMessage('First answer'),
      new HumanMessage('Second question'),
    ];
    const sent = await invokeAs(Providers.OPENAI, alternating, {
      baseURL: 'http://127.0.0.1:8000/v1',
    });
    expect(sent).toHaveLength(alternating.length);
    for (let index = 0; index < alternating.length; index++) {
      expect(sent[index]).toBe(alternating[index]);
    }
  });

  it('coalesces summary user carrier with the first user turn on strict endpoints', async () => {
    const ctx = AgentContext.fromConfig({
      agentId: 'custom-vllm',
      provider: Providers.OPENAI,
      clientOptions: {
        model: 'mistral-vllm',
        configuration: { baseURL: 'http://127.0.0.1:8000/v1' },
      },
      instructions: 'Be concise.',
    });
    ctx.setSummary('Earlier summary', 12);

    const result = await ctx.systemRunnable!.invoke([
      new HumanMessage('Question after summary and stop'),
    ]);

    expect(result.map((m) => m.getType())).toEqual(['system', 'human']);
    expect(result[1].content).toContain('Earlier summary');
    expect(result[1].content).toContain('Question after summary and stop');
  });

  it('unwraps RunnableSequence and RunnableBinding to detect custom baseURL', async () => {
    const inner = new CapturingChatModel({
      baseURL: 'http://127.0.0.1:8000/v1',
    });
    const wrapped = RunnableLambda.from((msgs: BaseMessage[]) => msgs)
      .pipe(inner)
      .withConfig({ runName: 'agent-model' });

    await attemptInvoke({
      model: wrapped as unknown as t.ChatModel,
      messages: [new HumanMessage('first'), new HumanMessage('second')],
      provider: Providers.OPENAI,
      onChunk: async () => undefined,
    });

    expect(inner.invocations).toHaveLength(1);
    expect(inner.invocations[0].map((m) => m.getType())).toEqual(['human']);
    expect(inner.invocations[0][0].content).toBe('first\n\nsecond');
  });

  it('serializes coalesced multimodal user turns cleanly for Responses API', async () => {
    const { messages } = formatAgentMessages([
      {
        role: 'user',
        content: [
          { type: ContentTypes.TEXT, text: 'First with image' },
          {
            type: 'image_url',
            image_url: { url: 'data:image/png;base64,AAAA' },
          },
        ],
      },
      { role: 'assistant', content: [] },
      {
        role: 'user',
        content: [
          { type: ContentTypes.TEXT, text: 'Second with pdf' },
          {
            type: 'file',
            source_type: 'base64',
            mime_type: 'application/pdf',
            data: 'JVBERi0=',
            metadata: { name: 'report.pdf' },
          },
        ],
      },
    ]);

    const sent = await invokeAs(Providers.OPENAI, messages, {
      baseURL: 'http://127.0.0.1:8000/v1',
      useResponsesApi: true,
    });
    const responsesInput = convertMessagesToResponsesInput({
      messages: sent,
      model: 'custom-model',
      zdrEnabled: false,
    });

    expect(responsesInput).toEqual([
      {
        type: 'message',
        role: 'user',
        content: [
          { type: 'input_text', text: 'First with image' },
          {
            type: 'input_image',
            image_url: 'data:image/png;base64,AAAA',
            detail: undefined,
          },
          { type: 'input_text', text: 'Second with pdf' },
          {
            type: 'input_file',
            file_data: 'data:application/pdf;base64,JVBERi0=',
            filename: 'report.pdf',
          },
        ],
      },
    ]);
  });

  it('handles tool calls without results: coalesces dropped nameless calls and keeps paired tool messages', async () => {
    const droppedCall = formatAgentMessages([
      { role: 'user', content: 'Run tool' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: { id: 'call_empty', name: '', args: '' },
          },
        ],
      },
      { role: 'user', content: 'Retry please' },
    ]).messages;
    const sentDropped = await invokeAs(Providers.OPENAI, droppedCall, {
      baseURL: 'http://127.0.0.1:8000/v1',
    });
    expect(sentDropped.map((m) => m.getType())).toEqual(['human']);
    expect(sentDropped[0].content).toEqual([
      { type: 'text', text: 'Run tool' },
      { type: 'text', text: 'Retry please' },
    ]);

    const namedCallNoOutput = formatAgentMessages([
      { role: 'user', content: 'Run search' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: { id: 'call_1', name: 'search', args: '{}' },
          },
        ],
      },
      { role: 'user', content: 'Never mind' },
    ]).messages;
    const sentNamed = await invokeAs(Providers.OPENAI, namedCallNoOutput, {
      baseURL: 'http://127.0.0.1:8000/v1',
    });
    expect(sentNamed.map((m) => m.getType())).toEqual([
      'human',
      'ai',
      'tool',
      'ai',
      'human',
    ]);
    expect(sentNamed[2]).toBeInstanceOf(ToolMessage);
    expect((sentNamed[2] as ToolMessage).tool_call_id).toBe('call_1');
  });

  it('keeps Azure Responses API first-party URLs uncoalesced without changing tool-call stamping', () => {
    const azureResponsesUrl = 'https://my-instance.openai.azure.com/openai/v1';
    const azureCogUrl =
      'https://my-instance.cognitiveservices.azure.com/openai/v1';
    const proxyUrl = 'https://proxy.example.com/openai/v1';

    expect(
      requiresStrictAlternation(Providers.AZURE, {
        clientOptions: { configuration: { baseURL: azureResponsesUrl } },
      })
    ).toBe(false);
    expect(
      requiresStrictAlternation(Providers.AZURE, {
        model: { clientConfig: { baseURL: azureCogUrl } },
      })
    ).toBe(false);
    expect(
      requiresStrictAlternation(Providers.AZURE, {
        clientOptions: { configuration: { baseURL: proxyUrl } },
      })
    ).toBe(true);

    // Sequential tool-call stamp helper keeps main behavior: non-empty baseURL returns false.
    expect(
      isFirstPartyAzureEndpoint({
        baseURL: azureResponsesUrl,
        azureOpenAIBasePath: undefined,
      })
    ).toBe(false);
  });

  it('recognizes regional OpenAI, sovereign Azure, and trailing-dot hosts only for joining and leaves Foundry joined', () => {
    for (const url of [
      'https://eu.api.openai.com/v1',
      'https://us.api.openai.com/v1',
      'https://api.openai.com./v1',
      'https://eu.api.openai.com./v1',
      'https://us.api.openai.com./v1',
    ]) {
      expect(
        requiresStrictAlternation(Providers.OPENAI, {
          clientOptions: { configuration: { baseURL: url } },
        })
      ).toBe(false);
    }
    // Tool-call stamping helper remains strictly api.openai.com as on main.
    expect(isOfficialOpenAIBaseURL('https://eu.api.openai.com/v1')).toBe(false);
    expect(isOfficialOpenAIBaseURL('https://api.openai.com./v1')).toBe(false);

    for (const url of [
      'https://gov.openai.azure.us/openai/v1',
      'https://cn.openai.azure.cn/openai/v1',
      'https://my-org.openai.azure.com./openai/v1',
      'https://gov.openai.azure.us./openai/deployments',
    ]) {
      expect(
        requiresStrictAlternation(Providers.AZURE, {
          clientOptions: { configuration: { baseURL: url } },
        })
      ).toBe(false);
      expect(
        requiresStrictAlternation(Providers.AZURE, {
          clientOptions: { azureOpenAIBasePath: url },
        })
      ).toBe(false);
    }

    expect(
      requiresStrictAlternation(Providers.ANTHROPIC, {
        clientOptions: { anthropicApiUrl: 'https://api.anthropic.com.' },
      })
    ).toBe(false);
    expect(
      requiresStrictAlternation(Providers.XAI, {
        clientOptions: { configuration: { baseURL: 'https://api.x.ai.' } },
      })
    ).toBe(false);

    // Azure AI Foundry serves models from many makers, so it stays joined.
    for (const foundryTarget of [
      {
        clientOptions: {
          configuration: {
            baseURL: 'https://my-project.services.ai.azure.com/models',
          },
        },
      },
      {
        clientOptions: {
          azureOpenAIBasePath:
            'https://my-project.services.ai.azure.com/models',
        },
      },
    ]) {
      expect(requiresStrictAlternation(Providers.AZURE, foundryTarget)).toBe(
        true
      );
    }
  });

  it('preserves first-turn cache breakpoint and byte-identical next-turn prefix when hook context follows user text on OpenRouter, custom Anthropic, and Bedrock', async () => {
    const turn1Messages = (): BaseMessage[] => [
      new HumanMessage({ id: 'u1', content: 'Analyze the repository' }),
      new HumanMessage({
        content: 'Volatile hook context for turn 1',
        additional_kwargs: { isMeta: true, source: 'hook' },
      }),
    ];
    const turn2Messages = (): BaseMessage[] => [
      new HumanMessage({ id: 'u1', content: 'Analyze the repository' }),
      new AIMessage({ id: 'a1', content: 'Repository analyzed.' }),
      new HumanMessage({ id: 'u2', content: 'Check test coverage' }),
      new HumanMessage({
        content: 'Volatile hook context for turn 2',
        additional_kwargs: { isMeta: true, source: 'hook' },
      }),
    ];

    const runGraphTurns = async (
      provider: Providers,
      clientOptions: Record<string, unknown>,
      instructions?: string
    ): Promise<[BaseMessage[], BaseMessage[]]> => {
      const model1 = new CapturingChatModel(
        provider === Providers.ANTHROPIC
          ? { apiUrl: clientOptions.anthropicApiUrl as string }
          : undefined
      );
      const model2 = new CapturingChatModel(
        provider === Providers.ANTHROPIC
          ? { apiUrl: clientOptions.anthropicApiUrl as string }
          : undefined
      );
      const spy = jest
        .spyOn(init, 'initializeModel')
        .mockReturnValueOnce(model1)
        .mockReturnValueOnce(model2);
      try {
        const graph1 = new StandardGraph({
          runId: `cache-t1-${provider}`,
          agents: [
            {
              agentId: 'default',
              provider,
              clientOptions: clientOptions as t.ClientOptions,
              instructions,
            },
          ],
        });
        await graph1
          .createWorkflow()
          .invoke(
            { messages: turn1Messages() },
            { configurable: { thread_id: `t1-${provider}` } }
          );

        const graph2 = new StandardGraph({
          runId: `cache-t2-${provider}`,
          agents: [
            {
              agentId: 'default',
              provider,
              clientOptions: clientOptions as t.ClientOptions,
              instructions,
            },
          ],
        });
        await graph2
          .createWorkflow()
          .invoke(
            { messages: turn2Messages() },
            { configurable: { thread_id: `t2-${provider}` } }
          );

        return [model1.invocations[0], model2.invocations[0]];
      } finally {
        spy.mockRestore();
      }
    };

    const normalizeContentBlocks = (
      content: unknown
    ): Array<Record<string, unknown>> =>
      typeof content === 'string'
        ? [{ type: 'text', text: content }]
        : (content as Array<Record<string, unknown>>);

    // 1. OpenRouter (both without instructions and with stable instructions)
    const [orTurn1, orTurn2] = await runGraphTurns(
      Providers.OPENROUTER,
      { model: 'anthropic/claude-sonnet-4-5', promptCache: true },
      'Stable system prompt'
    );
    expect(orTurn1.map((m) => m.getType())).toEqual(['system', 'human']);
    expect(isSyntheticMetaMessage(orTurn1[1])).toBe(false);
    const orWire1 = _convertMessagesToOpenAIParams(
      orTurn1,
      'anthropic/claude-sonnet-4-5',
      { preserveToolCacheControl: true }
    );
    const orWire2 = _convertMessagesToOpenAIParams(
      orTurn2,
      'anthropic/claude-sonnet-4-5',
      { preserveToolCacheControl: true }
    );
    const orBlocks1 = normalizeContentBlocks(orWire1[1].content);
    const orMarkerIdx = orBlocks1.findIndex((b) => 'cache_control' in b);
    expect(orMarkerIdx).toBe(0);
    expect(orBlocks1[1]).toEqual({
      type: 'text',
      text: 'Volatile hook context for turn 1',
    });
    const orPrefix1 = orBlocks1.slice(0, orMarkerIdx + 1).map((b) => {
      const copy = { ...b };
      delete copy.cache_control;
      return copy;
    });
    expect(JSON.stringify(orPrefix1)).toBe(
      JSON.stringify(normalizeContentBlocks(orWire2[1].content))
    );

    // 2. Custom Anthropic proxy
    const [anthTurn1, anthTurn2] = await runGraphTurns(
      Providers.ANTHROPIC,
      {
        model: 'claude-sonnet-4-5',
        anthropicApiUrl: 'https://proxy.example.com/anthropic',
        promptCache: true,
      },
      'Stable system prompt'
    );
    expect(anthTurn1.map((m) => m.getType())).toEqual(['system', 'human']);
    expect(isSyntheticMetaMessage(anthTurn1[1])).toBe(false);
    const anthWire1 = _convertMessagesToAnthropicPayload(anthTurn1);
    const anthWire2 = _convertMessagesToAnthropicPayload(anthTurn2);
    const anthBlocks1 = normalizeContentBlocks(anthWire1.messages[0].content);
    const anthMarkerIdx = anthBlocks1.findIndex((b) => 'cache_control' in b);
    expect(anthMarkerIdx).toBe(0);
    expect(anthBlocks1[1]).toEqual({
      type: 'text',
      text: 'Volatile hook context for turn 1',
    });
    const anthPrefix1 = anthBlocks1.slice(0, anthMarkerIdx + 1).map((b) => {
      const copy = { ...b };
      delete copy.cache_control;
      return copy;
    });
    expect(JSON.stringify(anthPrefix1)).toBe(
      JSON.stringify(normalizeContentBlocks(anthWire2.messages[0].content))
    );

    // 3. Bedrock
    const [brTurn1, brTurn2] = await runGraphTurns(
      Providers.BEDROCK,
      {
        model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
        promptCache: true,
      },
      'Stable system prompt'
    );
    expect(brTurn1.map((m) => m.getType())).toEqual(['system', 'human']);
    expect(isSyntheticMetaMessage(brTurn1[1])).toBe(false);
    const brWire1 = convertToConverseMessages(brTurn1, {
      model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
    });
    const brWire2 = convertToConverseMessages(brTurn2, {
      model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
    });
    const brContent1 = brWire1.converseMessages[0].content ?? [];
    const brCachePointIdx = brContent1.findIndex((b) => 'cachePoint' in b);
    expect(brCachePointIdx).toBe(1);
    expect(brContent1[2]).toEqual({
      text: 'Volatile hook context for turn 1',
    });
    const brContent2 = brWire2.converseMessages[0].content ?? [];
    expect(JSON.stringify(brContent1.slice(0, brCachePointIdx))).toBe(
      JSON.stringify(brContent2.slice(0, brCachePointIdx))
    );
    expect(JSON.stringify(brWire1.converseSystem)).toBe(
      JSON.stringify(brWire2.converseSystem)
    );
  });

  it('keeps single user message with separate blocks and unchanged stable prefix when prompt caching is on with dynamic instructions or summary', async () => {
    const history = (): BaseMessage[] => [
      new HumanMessage('Q1'),
      new AIMessage('A1'),
      new HumanMessage('Q2'),
    ];
    const nextHistory = (): BaseMessage[] => [
      new HumanMessage('Q1'),
      new AIMessage('A1'),
      new HumanMessage('Q2'),
      new AIMessage('A2'),
      new HumanMessage('Q3'),
    ];

    for (const cfg of [
      {
        label: 'OpenRouter Claude',
        provider: Providers.OPENROUTER,
        clientOptions: {
          model: 'anthropic/claude-sonnet-4-5',
          promptCache: true,
        },
      },
      {
        label: 'Custom Anthropic',
        provider: Providers.ANTHROPIC,
        clientOptions: {
          model: 'claude-sonnet-4-5',
          anthropicApiUrl: 'https://proxy.example.com/anthropic',
          promptCache: true,
        },
      },
    ]) {
      const ctx1 = AgentContext.fromConfig({
        agentId: `e-${cfg.label}-1`,
        provider: cfg.provider,
        clientOptions: cfg.clientOptions as t.ClientOptions,
        instructions: 'Stable instructions',
        additional_instructions: 'Current time: Monday',
      });
      ctx1.setSummary('Prior summary', 10);
      const out1 = await ctx1.systemRunnable!.invoke(history());
      expect(out1.map((m) => m.getType())).toEqual([
        'system',
        'human',
        'ai',
        'human',
      ]);
      expect(Array.isArray(out1[3].content)).toBe(true);
      const blocks = out1[3].content as Array<Record<string, unknown>>;
      expect(blocks).toHaveLength(3);
      expect(blocks[0]).toEqual({ type: 'text', text: 'Current time: Monday' });
      expect(String(blocks[1].text)).toContain('Prior summary');
      expect(blocks[2]).toMatchObject({
        type: 'text',
        text: 'Q2',
        cache_control: { type: 'ephemeral', ttl: '1h' },
      });

      const ctx2 = AgentContext.fromConfig({
        agentId: `e-${cfg.label}-2`,
        provider: cfg.provider,
        clientOptions: cfg.clientOptions as t.ClientOptions,
        instructions: 'Stable instructions',
        additional_instructions: 'Current time: Tuesday',
      });
      const out2a = await ctx2.systemRunnable!.invoke(history());
      const out2b = await ctx2.systemRunnable!.invoke(nextHistory());
      expect(out2a.map((m) => m.getType())).toEqual([
        'system',
        'human',
        'ai',
        'human',
      ]);
      expect(out2b.map((m) => m.getType())).toEqual([
        'system',
        'human',
        'ai',
        'human',
        'ai',
        'human',
      ]);
      // Stable prefix through A1* matches Turn 3 byte-for-byte.
      const a1 = out2a[2].content as Array<Record<string, unknown>>;
      expect(a1[0]).toHaveProperty('cache_control');
      expect(JSON.stringify(out2a.slice(0, 2))).toBe(
        JSON.stringify(out2b.slice(0, 2))
      );
      expect(out2a[2].text).toBe(out2b[2].text);
    }

    // OpenRouter openai/* user-anchored layout also emits alternating roles with marker on Q2.
    const orOpenAI1 = AgentContext.fromConfig({
      agentId: 'e-or-openai-1',
      provider: Providers.OPENROUTER,
      clientOptions: { model: 'openai/gpt-6-luna', promptCache: true },
      instructions: 'Stable instructions',
      additional_instructions: 'Current time: Monday',
    });
    const orOpenAIOut1 = await orOpenAI1.systemRunnable!.invoke(history());
    expect(orOpenAIOut1.map((m) => m.getType())).toEqual([
      'system',
      'human',
      'ai',
      'human',
    ]);
    const orOpenAIBlocks = orOpenAIOut1[3].content as Array<
      Record<string, unknown>
    >;
    expect(orOpenAIBlocks).toEqual([
      {
        type: 'text',
        text: 'Q2',
        cache_control: { type: 'ephemeral', ttl: '1h' },
      },
      { type: 'text', text: 'Current time: Monday' },
    ]);
  });

  it('still sanitizes orphan tool blocks on Anthropic-like Bedrock with a pruner, bound tools, and without prompt cache', async () => {
    const search = tool(async () => 'found', {
      name: 'search',
      description: 'search',
      schema: z.object({}),
    });
    const model = new CapturingChatModel();
    const tokenCounter: t.TokenCounter = (msg) =>
      Math.ceil(JSON.stringify(msg.content).length / 4);
    const graph = new StandardGraph({
      runId: 'bedrock-orphan-prune-nocache',
      agents: [
        {
          agentId: 'bedrock-pruner-nocache',
          provider: Providers.BEDROCK,
          clientOptions: {
            model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
            promptCache: false,
          },
          maxContextTokens: 200_000,
          tools: [search],
        },
      ],
      tokenCounter,
      indexTokenCountMap: { '0': 5, '1': 10, '2': 5 },
    });
    graph.overrideModel = model;

    await graph.createWorkflow().invoke(
      {
        messages: [
          new HumanMessage('First turn'),
          new AIMessage({
            content: [
              {
                type: 'tool_use',
                id: 'orphan_call_1',
                name: 'search',
                input: {},
              },
            ],
            tool_calls: [
              {
                id: 'orphan_call_1',
                name: 'search',
                args: {},
                type: 'tool_call',
              },
            ],
          }),
          new HumanMessage('Second turn after orphan'),
        ],
      },
      { configurable: { thread_id: 'bedrock-orphan-prune-nocache' } }
    );

    expect(model.invocations).toHaveLength(1);
    expect(model.invocations[0].map((m) => m.getType())).toEqual(['human']);
    expect(JSON.stringify(model.invocations[0])).not.toContain('orphan_call_1');
  });

  it('preserves cached prefix on cache-hit summarization requests for OpenRouter, custom Anthropic, and Bedrock', async () => {
    const servingHistory = [
      new HumanMessage('Question 1'),
      new AIMessage('Answer 1'),
      new HumanMessage('Question 2'),
    ];
    const summaryInstruction = new HumanMessage('Write a checkpoint.');

    // OpenRouter & custom Anthropic
    for (const cfg of [
      {
        provider: Providers.OPENROUTER,
        modelOptions: undefined,
      },
      {
        provider: Providers.ANTHROPIC,
        modelOptions: { apiUrl: 'https://proxy.example.com/anthropic' },
      },
    ]) {
      const servingCached = addTailCacheControl(servingHistory, '1h');
      const sentSummary = await invokeAs(
        cfg.provider,
        [...servingCached, summaryInstruction],
        cfg.modelOptions
      );
      expect(sentSummary.map((m) => m.getType())).toEqual([
        'human',
        'ai',
        'human',
      ]);
      expect(sentSummary[2].content).toEqual([
        {
          type: 'text',
          text: 'Question 2',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
        { type: 'text', text: 'Write a checkpoint.' },
      ]);
    }

    // Bedrock
    const bedrockCached = addBedrockTailCacheControl(servingHistory, '1h');
    const bedrockSummary = await invokeAs(Providers.BEDROCK, [
      ...bedrockCached,
      summaryInstruction,
    ]);
    expect(bedrockSummary.map((m) => m.getType())).toEqual([
      'human',
      'ai',
      'human',
    ]);
    const converseSummary = convertToConverseMessages(bedrockSummary, {
      model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
    });
    const converseServing = convertToConverseMessages(bedrockCached, {
      model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
    });
    const summaryLast = converseSummary.converseMessages[2].content ?? [];
    const cpIdx = summaryLast.findIndex((b) => 'cachePoint' in b);
    expect(cpIdx).toBe(1);
    expect(JSON.stringify(summaryLast.slice(0, cpIdx))).toBe(
      JSON.stringify(
        (converseServing.converseMessages[2].content ?? []).slice(0, 1)
      )
    );
  });

  it('honors ANTHROPIC_BASE_URL on a real CustomAnthropic while ignoring it for a host-built client', () => {
    process.env.ANTHROPIC_BASE_URL = 'http://127.0.0.1:4000';

    const directModel = new CustomAnthropic({
      model: 'claude-sonnet-4-5',
      apiKey: 'test-key',
    });
    expect(
      requiresStrictAlternation(Providers.ANTHROPIC, { model: directModel })
    ).toBe(true);

    const preparedDirect = prepareProviderRequest({
      model: directModel as unknown as t.ChatModel,
      messages: [new HumanMessage('Turn 1'), new HumanMessage('Turn 2')],
      provider: Providers.ANTHROPIC,
    });
    expect(preparedDirect.messages.map((m) => m.getType())).toEqual(['human']);
    expect(preparedDirect.messages[0].content).toEqual([
      { type: 'text', text: 'Turn 1' },
      { type: 'text', text: 'Turn 2' },
    ]);

    // Host-built client (e.g. Vertex AI via createClient) owns its transport and ignores ANTHROPIC_BASE_URL.
    const vertexModel = new CustomAnthropic({
      model: 'claude-sonnet-4-5',
      createClient: () => ({}) as never,
    });
    expect(
      requiresStrictAlternation(Providers.ANTHROPIC, { model: vertexModel })
    ).toBe(false);

    const preparedVertex = prepareProviderRequest({
      model: vertexModel as unknown as t.ChatModel,
      messages: [new HumanMessage('Turn 1'), new HumanMessage('Turn 2')],
      provider: Providers.ANTHROPIC,
    });
    expect(preparedVertex.messages.map((m) => m.getType())).toEqual([
      'human',
      'human',
    ]);

    delete process.env.ANTHROPIC_BASE_URL;
    expect(
      requiresStrictAlternation(Providers.ANTHROPIC, { model: directModel })
    ).toBe(false);
  });

  it('preserves Anthropic tool_use paired with a user message carrying a tool_result block', async () => {
    const search = tool(async () => 'found', {
      name: 'search',
      description: 'search',
      schema: z.object({}),
    });
    const model = new CapturingChatModel();
    const tokenCounter: t.TokenCounter = (msg) =>
      Math.ceil(JSON.stringify(msg.content).length / 4);
    const graph = new StandardGraph({
      runId: 'anthropic-human-tool-result',
      agents: [
        {
          agentId: 'anthropic-human-tool-result',
          provider: Providers.ANTHROPIC,
          clientOptions: {
            model: 'claude-sonnet-4-5',
            promptCache: false,
          },
          maxContextTokens: 200_000,
          tools: [search],
        },
      ],
      tokenCounter,
      indexTokenCountMap: { '0': 5, '1': 10, '2': 10 },
    });
    graph.overrideModel = model;

    await graph.createWorkflow().invoke(
      {
        messages: [
          new HumanMessage('Search the docs'),
          new AIMessage({
            content: [
              {
                type: 'tool_use',
                id: 't1',
                name: 'search',
                input: {},
              },
            ],
            tool_calls: [
              {
                id: 't1',
                name: 'search',
                args: {},
                type: 'tool_call',
              },
            ],
          }),
          new HumanMessage({
            content: [
              {
                type: 'tool_result',
                tool_use_id: 't1',
                content: 'Found 3 matches',
              },
            ],
          }),
        ],
      },
      { configurable: { thread_id: 'anthropic-human-tool-result' } }
    );

    expect(model.invocations).toHaveLength(1);
    expect(model.invocations[0].map((m) => m.getType())).toEqual([
      'human',
      'ai',
      'human',
    ]);
    expect((model.invocations[0][1] as AIMessage).tool_calls).toEqual([
      { id: 't1', name: 'search', args: {}, type: 'tool_call' },
    ]);
  });

  it('classifies Azure azureOpenAIEndpoint in client getEndpoint precedence order for joining only', () => {
    const gatewayModel = new AzureChatOpenAI({
      azureOpenAIApiKey: 'test',
      azureOpenAIApiDeploymentName: 'dep',
      azureOpenAIApiVersion: '2024-08-01-preview',
      azureOpenAIEndpoint: 'https://gateway.example.com',
    });
    expect(
      requiresStrictAlternation(Providers.AZURE, { model: gatewayModel })
    ).toBe(true);
    expect(
      requiresStrictAlternation(Providers.AZURE, {
        clientOptions: { azureOpenAIEndpoint: 'https://gateway.example.com' },
      })
    ).toBe(true);

    const firstPartyModel = new AzureChatOpenAI({
      azureOpenAIApiKey: 'test',
      azureOpenAIApiDeploymentName: 'dep',
      azureOpenAIApiVersion: '2024-08-01-preview',
      azureOpenAIEndpoint: 'https://my-org.openai.azure.com',
    });
    expect(
      requiresStrictAlternation(Providers.AZURE, { model: firstPartyModel })
    ).toBe(false);

    // Client precedence (getEndpoint): azureOpenAIBasePath > azureOpenAIEndpoint > baseURL.
    const basePathWinsFirstParty = new AzureChatOpenAI({
      azureOpenAIApiKey: 'test',
      azureOpenAIApiDeploymentName: 'dep',
      azureOpenAIApiVersion: '2024-08-01-preview',
      azureOpenAIBasePath:
        'https://my-org.openai.azure.com/openai/deployments',
      azureOpenAIEndpoint: 'https://gateway.example.com',
    });
    expect(
      requiresStrictAlternation(Providers.AZURE, {
        model: basePathWinsFirstParty,
      })
    ).toBe(false);

    const basePathWinsCustom = new AzureChatOpenAI({
      azureOpenAIApiKey: 'test',
      azureOpenAIApiDeploymentName: 'dep',
      azureOpenAIApiVersion: '2024-08-01-preview',
      azureOpenAIBasePath: 'https://gateway.example.com/openai/deployments',
      azureOpenAIEndpoint: 'https://my-org.openai.azure.com',
    });
    expect(
      requiresStrictAlternation(Providers.AZURE, { model: basePathWinsCustom })
    ).toBe(true);

    const endpointBeatsBaseURL = new AzureChatOpenAI({
      azureOpenAIApiKey: 'test',
      azureOpenAIApiDeploymentName: 'dep',
      azureOpenAIApiVersion: '2024-08-01-preview',
      azureOpenAIEndpoint: 'https://gateway.example.com',
      configuration: { baseURL: 'https://my-org.openai.azure.com/openai/v1' },
    } as unknown as ConstructorParameters<typeof AzureChatOpenAI>[0]);
    expect(
      requiresStrictAlternation(Providers.AZURE, {
        model: endpointBeatsBaseURL,
      })
    ).toBe(true);

    process.env.OPENAI_BASE_URL = 'http://127.0.0.1:18080/v1';
    const firstPartyEndpointWithOpenAIBaseEnv = new AzureChatOpenAI({
      azureOpenAIApiKey: 'test',
      azureOpenAIApiDeploymentName: 'dep',
      azureOpenAIApiVersion: '2024-08-01-preview',
      azureOpenAIEndpoint: 'https://my-org.openai.azure.com',
    });
    expect(
      requiresStrictAlternation(Providers.AZURE, {
        model: firstPartyEndpointWithOpenAIBaseEnv,
      })
    ).toBe(false);
    delete process.env.OPENAI_BASE_URL;

    process.env.AZURE_OPENAI_ENDPOINT = 'https://gateway.example.com';
    expect(requiresStrictAlternation(Providers.AZURE)).toBe(true);
    delete process.env.AZURE_OPENAI_ENDPOINT;

    // Sequential tool-call stamp helper remains unchanged from main.
    expect(
      isFirstPartyAzureEndpoint({
        baseURL: undefined,
        azureOpenAIBasePath: undefined,
      })
    ).toBe(true);
  });

  it('keeps prompt-cache breakpoint off omitted images and reprojected attachments in volatile meta turns', async () => {
    const model = new CapturingChatModel({
      apiUrl: 'https://proxy.example.com/anthropic',
    });
    const spy = jest.spyOn(init, 'initializeModel').mockReturnValueOnce(model);
    try {
      const graph = new StandardGraph({
        runId: 'vision-off-volatile-meta-cache',
        agents: [
          {
            agentId: 'default',
            provider: Providers.ANTHROPIC,
            clientOptions: {
              model: 'claude-sonnet-4-5',
              anthropicApiUrl: 'https://proxy.example.com/anthropic',
              promptCache: true,
            },
            instructions: 'Stable system prompt',
            vision: false,
          },
        ],
      });
      await graph.createWorkflow().invoke(
        {
          messages: [
            new HumanMessage({ id: 'u1', content: 'Real user question' }),
            new HumanMessage({
              content: [
                { type: 'text', text: 'Volatile meta note' },
                {
                  type: 'image_url',
                  image_url: { url: 'data:image/png;base64,AA==' },
                },
              ],
              additional_kwargs: { isMeta: true, source: 'hook' },
            }),
          ],
        },
        { configurable: { thread_id: 'vision-off-volatile-meta-cache' } }
      );
    } finally {
      spy.mockRestore();
    }

    expect(model.invocations).toHaveLength(1);
    const wire = _convertMessagesToAnthropicPayload(model.invocations[0]);
    expect(wire.messages).toHaveLength(1);
    const blocks = wire.messages[0].content;
    expect(Array.isArray(blocks)).toBe(true);
    if (!Array.isArray(blocks)) {
      throw new Error('Expected Anthropic content blocks array');
    }
    expect(blocks).toHaveLength(3);
    expect(blocks[0]).toMatchObject({
      type: 'text',
      text: 'Real user question',
      cache_control: { type: 'ephemeral', ttl: '1h' },
    });
    expect(blocks[1]).toEqual({ type: 'text', text: 'Volatile meta note' });
    expect(blocks[2]).toEqual({ type: 'text', text: OMITTED_IMAGE_TEXT });

    // Exercise toOmittedImageBlock directly between joining and cache marker placement
    // (as happens for post-join image references or vision-off fallback sends).
    const coalescedMetaImage = coalesceAdjacentUserTurns(
      [
        new HumanMessage({ id: 'u1', content: 'Real user question' }),
        new HumanMessage({
          content: [
            { type: 'text', text: 'Volatile meta note' },
            {
              type: 'image_url',
              image_url: { url: 'data:image/png;base64,AA==' },
            },
          ],
          additional_kwargs: { isMeta: true, source: 'hook' },
        }),
      ],
      { separateBlocks: true }
    );
    const preparedOmitted = prepareProviderRequest({
      model: model as unknown as t.ChatModel,
      provider: Providers.ANTHROPIC,
      messages: coalescedMetaImage,
      vision: false,
    });
    const omittedBlocks = preparedOmitted.messages[0].content as Array<
      Record<string, unknown>
    >;
    expect(omittedBlocks[2]).toEqual({ type: 'text', text: OMITTED_IMAGE_TEXT });
    expect(isVolatileCacheBlock(omittedBlocks[2])).toBe(true);
    const markedOmitted = addTailCacheControl(preparedOmitted.messages, '1h');
    const markedOmittedBlocks = markedOmitted[0].content as Array<
      Record<string, unknown>
    >;
    expect(markedOmittedBlocks[0]).toMatchObject({
      type: 'text',
      text: 'Real user question',
      cache_control: { type: 'ephemeral', ttl: '1h' },
    });
    expect(markedOmittedBlocks[1]).not.toHaveProperty('cache_control');
    expect(markedOmittedBlocks[2]).not.toHaveProperty('cache_control');

    // Also verify ID-reference resolution (both image omission and file resolution)
    // and Bedrock document reprojection preserve volatile tags.
    const resolvedPdf = {
      type: 'file',
      source_type: 'base64',
      mime_type: 'application/pdf',
      data: 'JVBERi0=',
      metadata: { name: 'meta.pdf' },
    };
    const volatileIdBlock = markVolatileCacheBlock({
      type: 'file',
      source_type: 'id',
      id: 'att-1',
      mime_type: 'application/pdf',
      metadata: { name: 'meta.pdf' },
    });
    const volatileImageRefBlock = markVolatileCacheBlock({
      type: 'file',
      source_type: 'id',
      id: 'img-1',
    });
    const volatileBedrockDoc = markVolatileCacheBlock({
      type: 'document',
      document: {
        name: 'meta-doc',
        format: 'pdf',
        source: { bytes: new Uint8Array([37, 80, 68, 70]) },
      },
    });
    const prepared = prepareProviderRequest({
      model: model as unknown as t.ChatModel,
      provider: Providers.ANTHROPIC,
      vision: false,
      messages: [
        new HumanMessage({
          content: [
            { type: 'text', text: 'Real user text' },
            volatileIdBlock,
            volatileImageRefBlock,
            volatileBedrockDoc,
          ],
        }),
      ],
      context: {
        resolveAttachment: (ref) =>
          ref.id === 'img-1'
            ? {
              type: 'image_url',
              image_url: { url: 'data:image/png;base64,AA==' },
            }
            : resolvedPdf,
      },
    });
    const preparedBlocks = prepared.messages[0].content as Array<
      Record<string, unknown>
    >;
    expect(preparedBlocks[1]).toEqual(resolvedPdf);
    expect(preparedBlocks[2]).toEqual({
      type: 'text',
      text: OMITTED_IMAGE_TEXT,
    });
    expect(isVolatileCacheBlock(preparedBlocks[1])).toBe(true);
    expect(isVolatileCacheBlock(preparedBlocks[2])).toBe(true);
    expect(isVolatileCacheBlock(preparedBlocks[3])).toBe(true);
    expect(isVolatileCacheBlock(resolvedPdf)).toBe(false);

    const marked = addTailCacheControl(prepared.messages, '1h');
    const markedBlocks = marked[0].content as Array<Record<string, unknown>>;
    expect(markedBlocks[0]).toHaveProperty('cache_control');
    expect(markedBlocks[1]).not.toHaveProperty('cache_control');
    expect(markedBlocks[2]).not.toHaveProperty('cache_control');
    expect(markedBlocks[3]).not.toHaveProperty('cache_control');
  });

  it('bridges tool pictures for Mistral, custom OpenAI, Azure AI Foundry, and OpenRouter while preserving tolerant providers', async () => {
    const imgA = 'data:image/png;base64,AAAA';
    const imgB = 'data:image/png;base64,BBBB';
    const drawTools: t.LCTool[] = ['draw_0', 'draw_1'].map((name) => ({
      name,
      description: 'Draw a picture',
      parameters: { type: 'object', properties: {} },
    }));
    const buildHistory = (
      urls: string[],
      opts?: { keep?: boolean; followUp?: string }
    ): BaseMessage[] => [
      new HumanMessage('Show the pictures'),
      new AIMessage({
        content: '',
        tool_calls: urls.map((_, i) => ({
          id: `call_${i}`,
          name: `draw_${i}`,
          args: {},
          type: 'tool_call' as const,
        })),
      }),
      ...urls.map(
        (url, i) =>
          new ToolMessage({
            id: `tool_${i}`,
            content: `Image ${i}`,
            name: `draw_${i}`,
            tool_call_id: `call_${i}`,
            artifact: {
              content: [{ type: 'image_url', image_url: { url } }],
              ...(opts?.keep === true ? { keep: {} } : {}),
            },
          })
      ),
      ...(opts?.followUp != null ? [new HumanMessage(opts.followUp)] : []),
    ];
    const runPictureGraph = async (
      provider: Providers,
      messages: BaseMessage[],
      clientOptions?: Record<string, unknown>,
      modelOptions?: ConstructorParameters<typeof CapturingChatModel>[0],
      extra?: {
        keepArtifacts?: t.KeepArtifactsConfig;
        vision?: boolean;
        subagentScope?: boolean;
      }
    ): Promise<BaseMessage[]> => {
      const model = new CapturingChatModel(modelOptions);
      const spy = jest.spyOn(init, 'initializeModel').mockReturnValueOnce(model);
      try {
        const graph = new StandardGraph({
          runId: `tool-pic-${provider}`,
          subagentScope: extra?.subagentScope,
          agents: [
            {
              agentId: 'default',
              provider,
              clientOptions: clientOptions as t.ClientOptions | undefined,
              keepArtifacts: extra?.keepArtifacts,
              vision: extra?.vision,
              toolDefinitions: drawTools,
            },
          ],
        });
        await graph.createWorkflow().invoke(
          { messages },
          { configurable: { thread_id: `tool-pic-${provider}` } }
        );
      } finally {
        spy.mockRestore();
      }
      return model.invocations[0];
    };

    const strictCases = [
      [Providers.MISTRAL, undefined, undefined],
      [Providers.MISTRALAI, undefined, undefined],
      [Providers.OPENAI, { configuration: { baseURL: 'https://api.scaleway.ai/v1' } }, { baseURL: 'https://api.scaleway.ai/v1' }],
      [Providers.AZURE, { azureOpenAIBasePath: 'https://foundry.services.ai.azure.com/models' }, { azureOpenAIBasePath: 'https://foundry.services.ai.azure.com/models' }],
      [Providers.OPENROUTER, { model: 'mistralai/mistral-large' }, undefined],
    ] as const;
    for (const [provider, clientOptions, modelOptions] of strictCases) {
      const sent = await runPictureGraph(provider, buildHistory([imgA, imgB]), clientOptions, modelOptions);
      expect(sent.map((m) => m.getType())).toEqual(['human', 'ai', 'tool', 'tool', 'ai', 'human']);
      expect(isSyntheticMetaMessage(sent[4])).toBe(true);
      expect(getProviderMessageProvenance(sent[4])?.parts).toEqual([{ attribution: 'synthetic' }]);
      if (provider === Providers.MISTRAL || provider === Providers.MISTRALAI) {
        const mistralWire = convertMessagesToMistralMessages(sent);
        expect(mistralWire.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'tool', 'assistant', 'user']);
        expect(mistralWire[1]).toMatchObject({ role: 'assistant', toolCalls: expect.any(Array) });
        expect(mistralWire[2]).toMatchObject({ role: 'tool', toolCallId: expect.any(String) });
        expect(mistralWire[4]).toEqual({ role: 'assistant', content: 'Tool result received.' });
        expect(mistralWire[5]).toEqual({
          role: 'user',
          content: [
            { type: 'text', text: 'Image 0' },
            { type: 'image_url', imageUrl: { url: imgA } },
            { type: 'text', text: 'Image 1' },
            { type: 'image_url', imageUrl: { url: imgB } },
          ],
        });
      } else {
        expect(_convertMessagesToOpenAIParams(sent).map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'tool', 'assistant', 'user']);
        expect(JSON.stringify(sent[5].content)).toContain(imgA);
        expect(JSON.stringify(sent[5].content)).toContain(imgB);
      }
    }

    const subagentSent = await runPictureGraph(Providers.MISTRAL, buildHistory([imgA]), undefined, undefined, { subagentScope: true });
    expect(subagentSent.map((m) => m.getType())).toEqual(['human', 'ai', 'tool', 'ai', 'human']);
    expect(JSON.stringify(subagentSent[4].content)).toContain(imgA);

    const visionOffSent = await runPictureGraph(Providers.MISTRAL, buildHistory([imgA]), undefined, undefined, { vision: false });
    expect(visionOffSent.map((m) => m.getType())).toEqual(['human', 'ai', 'tool', 'ai', 'human']);
    const visionOffMistralWire = convertMessagesToMistralMessages(visionOffSent);
    expect(visionOffMistralWire.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant', 'user']);
    expect(visionOffMistralWire[4]).toEqual({
      role: 'user',
      content: [
        { type: 'text', text: 'Image 0' },
        { type: 'text', text: OMITTED_IMAGE_TEXT },
      ],
    });

    const steerHistory: BaseMessage[] = [
      new HumanMessage('Inspect the file'),
      new AIMessage({
        content: '',
        tool_calls: [{ id: 'call_0', name: 'draw_0', args: {}, type: 'tool_call' }],
      }),
      new ToolMessage({ id: 'tool_0', content: 'Done', name: 'draw_0', tool_call_id: 'call_0' }),
      new HumanMessage({ content: 'Use metric units', additional_kwargs: { source: 'steer' } }),
    ];
    const mistralSteer = await runPictureGraph(Providers.MISTRAL, steerHistory);
    expect(mistralSteer.map((m) => m.getType())).toEqual(['human', 'ai', 'tool', 'ai', 'human']);
    expect(convertMessagesToMistralMessages(mistralSteer).map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'assistant', 'user']);
    expect(mistralSteer[4].content).toBe('Use metric units');

    const preservedCases = [
      [Providers.OPENAI, { configuration: { baseURL: 'https://api.openai.com/v1' } }, { baseURL: 'https://api.openai.com/v1' }, ['human', 'ai', 'tool', 'human']],
      [Providers.AZURE, { azureOpenAIBasePath: 'https://my-org.openai.azure.com/openai/deployments' }, { azureOpenAIBasePath: 'https://my-org.openai.azure.com/openai/deployments' }, ['human', 'ai', 'tool', 'human']],
      [Providers.GOOGLE, undefined, undefined, ['human', 'ai', 'tool', 'human']],
      [Providers.ANTHROPIC, undefined, undefined, ['human', 'ai', 'tool']],
      [Providers.ANTHROPIC, { anthropicApiUrl: 'https://proxy.example.com/anthropic' }, { apiUrl: 'https://proxy.example.com/anthropic' }, ['human', 'ai', 'tool']],
      [Providers.BEDROCK, { model: 'anthropic.claude-sonnet-4-5-20250929-v1:0' }, undefined, ['human', 'ai', 'tool']],
    ] as const;
    for (const [provider, clientOptions, modelOptions, expectedRoles] of preservedCases) {
      const sent = await runPictureGraph(provider, buildHistory([imgA]), clientOptions, modelOptions);
      expect(sent.map((m) => m.getType())).toEqual(expectedRoles);
      expect(JSON.stringify(sent.at(-1)?.content)).toContain(imgA);
    }

    const keptBeforeUser = await runPictureGraph(
      Providers.MISTRAL,
      buildHistory([imgA], { keep: true, followUp: 'Make it blue' }),
      undefined,
      undefined,
      { keepArtifacts: { images: 4, chars: 100_000, dropAtOnce: 1, previews: 4 } }
    );
    expect(keptBeforeUser.map((m) => m.getType())).toEqual(['human', 'ai', 'tool', 'ai', 'human']);
    expect(JSON.stringify(keptBeforeUser[4].content)).toContain(imgA);
    expect(JSON.stringify(keptBeforeUser[4].content)).toContain('Make it blue');
  });

  it('skips the tool-to-user bridge for DeepSeek, Moonshot, and reasoning-replay custom/OpenRouter endpoints', async () => {
    const reasoningToolHistory = (): BaseMessage[] => [
      new HumanMessage('Check the weather'),
      new AIMessage({
        content: '',
        tool_calls: [{ id: 'call_1', name: 'weather', args: {}, type: 'tool_call' }],
        additional_kwargs: { reasoning_content: 'Need to call weather.' },
      }),
      new ToolMessage({ content: 'Sunny', name: 'weather', tool_call_id: 'call_1' }),
      new HumanMessage('Also check tomorrow'),
    ];

    for (const provider of [Providers.DEEPSEEK, Providers.MOONSHOT]) {
      const sent = await invokeAs(provider, reasoningToolHistory());
      expect(sent.map((m) => m.getType())).toEqual(['human', 'ai', 'tool', 'human']);
      const wire = _convertMessagesToOpenAIParams(sent, 'deepseek-reasoner', {
        includeReasoningContent: true,
      });
      expect(wire.map((m) => m.role)).toEqual(['user', 'assistant', 'tool', 'user']);
      expect(wire[1]).toMatchObject({ reasoning_content: 'Need to call weather.' });
    }

    const customReasoningModel = new ChatOpenAI({
      model: 'deepseek-reasoner',
      apiKey: 'test-key',
      configuration: { baseURL: 'https://proxy.example.com/v1' },
      includeReasoningContent: true,
    });
    const preparedCustom = prepareProviderRequest({
      model: customReasoningModel as unknown as t.ChatModel,
      provider: Providers.OPENAI,
      messages: [
        ...reasoningToolHistory(),
        new HumanMessage('And wind speed'),
      ],
    });
    expect(preparedCustom.messages.map((m) => m.getType())).toEqual([
      'human',
      'ai',
      'tool',
      'human',
    ]);
    expect(preparedCustom.messages[3].content).toBe(
      'Also check tomorrow\n\nAnd wind speed'
    );

    const openRouterDeepSeek = new ChatOpenRouter({
      model: 'deepseek/deepseek-r1',
      apiKey: 'test-key',
      includeReasoningContent: true,
    } as ConstructorParameters<typeof ChatOpenRouter>[0]);
    const preparedORDeepSeek = prepareProviderRequest({
      model: openRouterDeepSeek as unknown as t.ChatModel,
      provider: Providers.OPENROUTER,
      messages: reasoningToolHistory(),
    });
    expect(preparedORDeepSeek.messages.map((m) => m.getType())).toEqual([
      'human',
      'ai',
      'tool',
      'human',
    ]);

    const openRouterMistral = new ChatOpenRouter({
      model: 'mistralai/mistral-large',
      apiKey: 'test-key',
    });
    const preparedORMistral = prepareProviderRequest({
      model: openRouterMistral as unknown as t.ChatModel,
      provider: Providers.OPENROUTER,
      messages: reasoningToolHistory(),
    });
    expect(preparedORMistral.messages.map((m) => m.getType())).toEqual([
      'human',
      'ai',
      'tool',
      'ai',
      'human',
    ]);

    const ctx = AgentContext.fromConfig({
      agentId: 'custom-deepseek',
      provider: Providers.OPENAI,
      clientOptions: {
        model: 'deepseek-reasoner',
        configuration: { baseURL: 'https://proxy.example.com/v1' },
        includeReasoningContent: true,
      } as t.ClientOptions,
      instructions: 'Be concise.',
    });
    const promptOut = await ctx.systemRunnable!.invoke(reasoningToolHistory());
    expect(promptOut.map((m) => m.getType())).toEqual([
      'system',
      'human',
      'ai',
      'tool',
      'human',
    ]);

    const capturedWire: Array<{ role: string; reasoning_content?: string }> =
      [];
    const graphWithCreateModel = new StandardGraph({
      runId: 'create-model-openrouter-reasoning',
      agents: [
        {
          agentId: 'default',
          provider: Providers.OPENROUTER,
          clientOptions: { model: 'deepseek/deepseek-r1' },
          instructions: 'Be concise.',
          toolDefinitions: [
            {
              name: 'weather',
              description: 'Check weather',
              parameters: { type: 'object', properties: {} },
            },
          ],
          createModel: () =>
            new ChatOpenRouter({
              model: 'deepseek/deepseek-r1',
              apiKey: 'test-key',
              includeReasoningContent: true,
              configuration: {
                fetch: async (_input: unknown, init?: RequestInit) => {
                  const body = JSON.parse(String(init?.body)) as {
                    messages: Array<{
                      role: string;
                      reasoning_content?: string;
                    }>;
                  };
                  capturedWire.push(...body.messages);
                  const chunk = {
                    id: 'or-1',
                    object: 'chat.completion.chunk',
                    created: 0,
                    model: 'deepseek/deepseek-r1',
                    choices: [
                      {
                        index: 0,
                        delta: { role: 'assistant', content: 'Sunny.' },
                        finish_reason: 'stop',
                      },
                    ],
                  };
                  return new Response(
                    `data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`,
                    { headers: { 'content-type': 'text/event-stream' } }
                  );
                },
              },
            } as ConstructorParameters<typeof ChatOpenRouter>[0]),
        },
      ],
    });
    await graphWithCreateModel.createWorkflow().invoke(
      {
        messages: [
          ...reasoningToolHistory(),
          new HumanMessage('And wind speed'),
        ],
      },
      { configurable: { thread_id: 'create-model-openrouter-reasoning' } }
    );
    expect(capturedWire.map((m) => m.role)).toEqual([
      'system',
      'user',
      'assistant',
      'tool',
      'user',
    ]);
    expect(capturedWire[2]).toMatchObject({
      reasoning_content: 'Need to call weather.',
    });
    expect(capturedWire[4]).toMatchObject({
      content: [
        { type: 'text', text: 'Also check tomorrow' },
        { type: 'text', text: 'And wind speed' },
      ],
    });
  });
});

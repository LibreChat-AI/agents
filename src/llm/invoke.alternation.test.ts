// src/llm/invoke.alternation.test.ts
/**
 * `attemptInvoke` is the single funnel for primary, fallback and
 * summarization model calls, and it keys the alternation pass on the provider
 * ACTUALLY serving the call. This is the seam that protects a fallback: an
 * OpenAI primary that failed after a boundary injected two human turns hands
 * the same array to a Bedrock fallback, which rejects consecutive user turns.
 */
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
import { formatAgentMessages } from '@/messages/format';
import { AgentContext } from '@/agents/AgentContext';
import { ContentTypes, Providers } from '@/common';
import { FakeChatModel } from '@/llm/fake';
import { attemptInvoke } from './invoke';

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
    expect(sent[2].content).toBe('hook context\n\nsteer');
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
    expect(model.invocations[0][2].content).toBe('hook context\n\nsteer');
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
      expect(sent[0].content).toBe('Turn 1 prompt\n\nTurn 2 after stop');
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
      'human',
    ]);
    expect(sentNamed[2]).toBeInstanceOf(ToolMessage);
    expect((sentNamed[2] as ToolMessage).tool_call_id).toBe('call_1');
  });
});

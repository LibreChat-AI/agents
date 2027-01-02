import {
  AIMessage,
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from '@langchain/core/messages';
import {
  ConverseCommand,
  BedrockRuntimeClient,
  ConverseStreamCommand,
} from '@aws-sdk/client-bedrock-runtime';
import type { ConverseCommandOutput } from '@aws-sdk/client-bedrock-runtime';
import {
  createCompletionTitleRunnable,
  createTitleRunnable,
} from '@/utils/title';
import { resolveServingModelId } from '@/llm/prepareProviderRequest';
import { CustomChatBedrockConverse } from './index';

const OPAQUE_PROFILE =
  'arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123';
const NAMED_OPENAI_PROFILE =
  'arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.openai.gpt-oss-120b-1:0';

const SIGNED_HISTORY = () => [
  new HumanMessage('Hello'),
  new AIMessage({
    content: [
      {
        type: 'reasoning_content',
        reasoningText: { text: 'Prior thought', signature: 'sig-prior' },
      },
      { type: 'text', text: 'Hello back' },
    ],
  }),
  new HumanMessage('Continue'),
];

const okResponse: ConverseCommandOutput = {
  $metadata: { requestId: 'req-1' },
  output: { message: { role: 'assistant', content: [{ text: 'OK' }] } },
  stopReason: 'end_turn',
  usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
  metrics: { latencyMs: 0 },
};

const streamOk = () => ({
  $metadata: {},
  stream: (async function* () {
    yield {
      contentBlockDelta: { contentBlockIndex: 0, delta: { text: 'StreamOK' } },
    };
  })(),
});

function deferred<T>(): {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (reason?: unknown) => void;
  } {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe('CustomChatBedrockConverse inference profile isolation', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('never mutates chat.model across overlapping invoke and stream calls, failures, or aborts', async () => {
    const client = new BedrockRuntimeClient({ region: 'us-east-1' });
    const first = deferred<ConverseCommandOutput>();
    const second = deferred<ConverseCommandOutput>();
    const third = deferred<ConverseCommandOutput>();
    const firstStarted = deferred<void>();
    const secondStarted = deferred<void>();
    const thirdStarted = deferred<void>();
    const abortError = new Error('aborted');
    const providerFailure = new Error('throttled');

    const send = jest
      .spyOn(client, 'send')
      .mockImplementationOnce(async (_cmd, opts) => {
        firstStarted.resolve();
        const signal = opts.abortSignal;
        if (
          signal != null &&
          'addEventListener' in signal &&
          typeof signal.addEventListener === 'function'
        ) {
          signal.addEventListener('abort', () => first.reject(abortError), {
            once: true,
          });
        }
        return first.promise;
      })
      .mockImplementationOnce(async () => {
        secondStarted.resolve();
        return second.promise;
      })
      .mockImplementationOnce(async () => {
        thirdStarted.resolve();
        return third.promise;
      })
      .mockImplementationOnce(async () => streamOk());

    const configuredModel = 'anthropic.claude-3-7-sonnet-20250219-v1:0';
    const chat = new CustomChatBedrockConverse({
      model: configuredModel,
      applicationInferenceProfile: OPAQUE_PROFILE,
      region: 'us-east-1',
      client,
      maxRetries: 0,
      _lc_stream_delay: 0,
    });
    const controller = new AbortController();

    try {
      const call1 = chat.invoke(SIGNED_HISTORY(), {
        signal: controller.signal,
      });
      await firstStarted.promise;
      expect(chat.model).toBe(configuredModel);
      expect(resolveServingModelId(chat)).toBe(configuredModel);

      const call2 = chat.invoke(SIGNED_HISTORY());
      await secondStarted.promise;
      expect(chat.model).toBe(configuredModel);

      const call3 = chat.invoke(SIGNED_HISTORY());
      await thirdStarted.promise;
      expect(chat.model).toBe(configuredModel);

      for await (const chunk of await chat.stream(SIGNED_HISTORY())) {
        expect(chunk.content).toBe('StreamOK');
      }
      expect(chat.model).toBe(configuredModel);

      controller.abort();
      await expect(call1).rejects.toBe(abortError);
      expect(chat.model).toBe(configuredModel);

      second.reject(providerFailure);
      await expect(call2).rejects.toBe(providerFailure);
      expect(chat.model).toBe(configuredModel);

      third.resolve(okResponse);
      expect((await call3).content).toBe('OK');
      expect(chat.model).toBe(configuredModel);

      expect(send).toHaveBeenCalledTimes(4);
      const [cmd1, cmd2, cmd3, cmd4] = send.mock.calls.map(([cmd]) => cmd);
      expect(cmd1).toBeInstanceOf(ConverseCommand);
      expect(cmd2).toBeInstanceOf(ConverseCommand);
      expect(cmd3).toBeInstanceOf(ConverseCommand);
      expect(cmd4).toBeInstanceOf(ConverseStreamCommand);
      for (const cmd of [cmd1, cmd2, cmd3, cmd4]) {
        expect(
          (cmd as ConverseCommand | ConverseStreamCommand).input.modelId
        ).toBe(OPAQUE_PROFILE);
      }
    } finally {
      first.resolve(okResponse);
      second.resolve(okResponse);
      third.resolve(okResponse);
      client.destroy();
    }
  });

  it('keeps concurrent history conversion on the configured model family when the profile names another family', async () => {
    const client = new BedrockRuntimeClient({ region: 'us-east-1' });
    const first = deferred<ConverseCommandOutput>();
    const firstStarted = deferred<void>();

    const send = jest
      .spyOn(client, 'send')
      .mockImplementationOnce(async () => {
        firstStarted.resolve();
        return first.promise;
      })
      .mockImplementationOnce(async () => streamOk());

    const configuredModel = 'anthropic.claude-3-7-sonnet-20250219-v1:0';
    const chat = new CustomChatBedrockConverse({
      model: configuredModel,
      applicationInferenceProfile: NAMED_OPENAI_PROFILE,
      region: 'us-east-1',
      client,
      maxRetries: 0,
      _lc_stream_delay: 0,
    });

    try {
      const invokeCall = chat.invoke(SIGNED_HISTORY());
      await firstStarted.promise;

      for await (const chunk of await chat.stream(SIGNED_HISTORY())) {
        expect(chunk.content).toBe('StreamOK');
      }

      first.resolve(okResponse);
      await invokeCall;

      const invokeCmd = send.mock.calls[0]?.[0] as ConverseCommand;
      const streamCmd = send.mock.calls[1]?.[0] as ConverseStreamCommand;
      expect(invokeCmd).toBeInstanceOf(ConverseCommand);
      expect(streamCmd).toBeInstanceOf(ConverseStreamCommand);
      for (const cmd of [invokeCmd, streamCmd]) {
        expect(cmd.input.modelId).toBe(NAMED_OPENAI_PROFILE);
        expect(cmd.input.messages?.[1]?.content).toContainEqual({
          reasoningContent: {
            reasoningText: { text: 'Prior thought', signature: 'sig-prior' },
          },
        });
      }
      expect(chat.model).toBe(configuredModel);
    } finally {
      first.resolve(okResponse);
      client.destroy();
    }
  });

  it('keeps shared model state intact across concurrent title, completion, and stream calls', async () => {
    const client = new BedrockRuntimeClient({ region: 'us-east-1' });
    const titleDeferred = deferred<ConverseCommandOutput>();
    const titleStarted = deferred<void>();

    const send = jest
      .spyOn(client, 'send')
      .mockImplementationOnce(async () => {
        titleStarted.resolve();
        return titleDeferred.promise;
      })
      .mockImplementationOnce(async () => ({
        $metadata: { requestId: 'req-completion-title' },
        output: {
          message: { role: 'assistant', content: [{ text: 'Short Title' }] },
        },
        stopReason: 'end_turn',
        usage: { inputTokens: 8, outputTokens: 2, totalTokens: 10 },
        metrics: { latencyMs: 0 },
      }))
      .mockImplementationOnce(async () => streamOk());

    const configuredModel = 'anthropic.claude-sonnet-4-5-20250929-v1:0';
    const sharedModel = new CustomChatBedrockConverse({
      model: configuredModel,
      applicationInferenceProfile: OPAQUE_PROFILE,
      region: 'us-east-1',
      client,
      maxRetries: 0,
      _lc_stream_delay: 0,
    });

    try {
      const structuredTitle = await createTitleRunnable(sharedModel as never);
      const completionTitle = await createCompletionTitleRunnable(
        sharedModel as never
      );

      const structuredCall = structuredTitle.invoke({
        convo: 'User: Hi\nAI: Hello',
        inputText: 'Hi',
        skipLanguage: true,
      });
      await titleStarted.promise;
      expect(resolveServingModelId(sharedModel)).toBe(configuredModel);

      const completionResult = await completionTitle.invoke({
        convo: 'User: Hi\nAI: Hello',
      });
      expect(completionResult).toEqual({ title: 'Short Title' });
      expect(resolveServingModelId(sharedModel)).toBe(configuredModel);

      for await (const chunk of await sharedModel.stream(SIGNED_HISTORY())) {
        expect(chunk.content).toBe('StreamOK');
      }

      titleDeferred.resolve({
        $metadata: { requestId: 'req-structured-title' },
        output: {
          message: {
            role: 'assistant',
            content: [
              {
                toolUse: {
                  toolUseId: 'tu-title',
                  name: 'extract',
                  input: { title: 'Greeting Chat' },
                },
              },
            ],
          },
        },
        stopReason: 'tool_use',
        usage: { inputTokens: 12, outputTokens: 4, totalTokens: 16 },
        metrics: { latencyMs: 0 },
      });

      expect(await structuredCall).toEqual({ title: 'Greeting Chat' });
      expect(sharedModel.model).toBe(configuredModel);
      expect(send).toHaveBeenCalledTimes(3);
      for (const [cmd] of send.mock.calls) {
        expect(
          (cmd as ConverseCommand | ConverseStreamCommand).input.modelId
        ).toBe(OPAQUE_PROFILE);
      }
    } finally {
      titleDeferred.resolve(okResponse);
      client.destroy();
    }
  });

  it.each(['invoke', 'stream'] as const)(
    'applies Nova cache rules using the configured model, not the opaque profile ARN (%s)',
    async (mode) => {
      const client = new BedrockRuntimeClient({ region: 'us-east-1' });
      const send = jest
        .spyOn(client, 'send')
        .mockImplementation(async () =>
          mode === 'invoke' ? okResponse : streamOk()
        );
      const chat = new CustomChatBedrockConverse({
        model: 'amazon.nova-pro-v1:0',
        applicationInferenceProfile: OPAQUE_PROFILE,
        region: 'us-east-1',
        client,
        maxRetries: 0,
        _lc_stream_delay: 0,
      });

      const messages = [
        new SystemMessage('Be brief.'),
        new HumanMessage('Look up weather.'),
        new AIMessage({
          content: '',
          tool_calls: [{ id: 't1', name: 'lookup', args: {} }],
        }),
        new ToolMessage({ tool_call_id: 't1', content: 'Sunny' }),
      ];
      const callOptions = {
        cache_control: { type: 'ephemeral' as const, ttl: '1h' as const },
        tools: [
          {
            toolSpec: {
              name: 'lookup',
              description: 'Lookup',
              inputSchema: { json: { type: 'object', properties: {} } },
            },
          },
        ],
      };

      try {
        if (mode === 'invoke') {
          await chat.invoke(messages, callOptions);
        } else {
          for await (const _chunk of await chat.stream(messages, callOptions)) {
            // drain
          }
        }

        const command = send.mock.calls[0]?.[0] as
          | ConverseCommand
          | ConverseStreamCommand;
        expect(command.input.modelId).toBe(OPAQUE_PROFILE);
        expect(command.input.system).toEqual([
          { text: 'Be brief.' },
          { cachePoint: { type: 'default' } },
        ]);
        expect(
          command.input.toolConfig?.tools?.some((t) => 'cachePoint' in t)
        ).toBe(false);
        const lastMsg =
          command.input.messages?.[command.input.messages.length - 1];
        expect(lastMsg?.content?.some((b) => 'cachePoint' in b)).toBe(false);
      } finally {
        client.destroy();
      }
    }
  );

  it('preserves signed reasoning, citations, raw cache usage, and v1 translation on non-streaming invoke', async () => {
    const client = new BedrockRuntimeClient({ region: 'us-east-1' });
    const structured: ConverseCommandOutput = {
      $metadata: { requestId: 'req-structured' },
      output: {
        message: {
          role: 'assistant',
          content: [
            {
              reasoningContent: {
                reasoningText: {
                  text: 'Step by step',
                  signature: 'sig-123',
                },
              },
            },
            {
              citationsContent: {
                content: [{ text: 'Cited fact.' }],
                citations: [
                  {
                    sourceContent: [{ text: 'Source text' }],
                    location: {
                      documentChar: { documentIndex: 0, start: 0, end: 11 },
                    },
                  },
                ],
              },
            },
            { text: 'Final answer' },
          ],
        },
      },
      stopReason: 'end_turn',
      usage: {
        inputTokens: 10,
        outputTokens: 5,
        totalTokens: 35,
        cacheReadInputTokens: 12,
        cacheWriteInputTokens: 8,
      },
      metrics: { latencyMs: 5 },
    };
    jest.spyOn(client, 'send').mockImplementation(async () => structured);

    const chat = new CustomChatBedrockConverse({
      model: 'anthropic.claude-3-7-sonnet-20250219-v1:0',
      applicationInferenceProfile: OPAQUE_PROFILE,
      region: 'us-east-1',
      client,
      maxRetries: 0,
    });
    const chatV1 = new CustomChatBedrockConverse({
      model: 'global.anthropic.claude-sonnet-4-6',
      applicationInferenceProfile: OPAQUE_PROFILE,
      outputVersion: 'v1',
      region: 'us-east-1',
      client,
      maxRetries: 0,
    });

    try {
      const result = await chat.invoke([new HumanMessage('Answer.')]);
      expect(result.response_metadata.model_provider).toBe('bedrock-converse');
      expect(result.usage_metadata).toEqual({
        input_tokens: 10,
        output_tokens: 5,
        total_tokens: 35,
        input_token_details: { cache_read: 12, cache_creation: 8 },
      });
      expect(result.contentBlocks).toEqual(
        expect.arrayContaining([
          {
            type: 'reasoning',
            reasoning: 'Step by step',
            signature: 'sig-123',
          },
          {
            type: 'text',
            text: 'Cited fact.',
            annotations: [
              {
                type: 'citation',
                citedText: 'Source text',
                source: '0',
                startIndex: 0,
                endIndex: 11,
              },
            ],
          },
          { type: 'text', text: 'Final answer' },
        ])
      );

      const v1Result = await chatV1.invoke([new HumanMessage('Answer.')]);
      expect(v1Result.response_metadata.output_version).toBe('v1');
      expect(v1Result.content).toEqual(
        expect.arrayContaining([
          {
            type: 'reasoning',
            reasoning: 'Step by step',
            signature: 'sig-123',
          },
          expect.objectContaining({
            type: 'text',
            text: 'Cited fact.',
          }),
        ])
      );
    } finally {
      client.destroy();
    }
  });

  it('retries signed reasoning rejection without mutating chat.model and normalizes non-Error throws', async () => {
    const client = new BedrockRuntimeClient({ region: 'us-east-1' });
    const rawRejection = {
      name: 'ValidationException',
      message: 'thinking signature is not valid',
    };
    const rawAwsFailure = {
      errors: [{ message: 'First error' }, 'Second error'],
    };
    const send = jest
      .spyOn(client, 'send')
      .mockImplementationOnce(async () => {
        throw rawRejection;
      })
      .mockImplementationOnce(async () => okResponse)
      .mockImplementationOnce(async () => {
        throw rawAwsFailure;
      });

    const configuredModel = 'anthropic.claude-haiku-4-5-20251001-v1:0';
    const chat = new CustomChatBedrockConverse({
      model: configuredModel,
      applicationInferenceProfile: OPAQUE_PROFILE,
      retryWithoutReasoningOnRejection: true,
      region: 'us-east-1',
      client,
      maxRetries: 0,
    });

    try {
      const result = await chat.invoke(SIGNED_HISTORY());
      expect(result.content).toBe('OK');
      expect(chat.model).toBe(configuredModel);
      expect(send).toHaveBeenCalledTimes(2);
      const [firstCmd, retryCmd] = send.mock.calls.map(
        ([cmd]) => cmd as ConverseCommand
      );
      expect(firstCmd.input.modelId).toBe(OPAQUE_PROFILE);
      expect(retryCmd.input.modelId).toBe(OPAQUE_PROFILE);
      expect(JSON.stringify(firstCmd.input.messages)).toContain('sig-prior');
      expect(JSON.stringify(retryCmd.input.messages)).not.toContain(
        'sig-prior'
      );

      await expect(
        chat.invoke([new HumanMessage('Fail.')])
      ).rejects.toMatchObject({
        message: 'First error; Second error',
        cause: rawAwsFailure,
      });
      expect(chat.model).toBe(configuredModel);
    } finally {
      client.destroy();
    }
  });

  it('omits malformed toolUse and unknown blocks so the next turn replays the saved text', async () => {
    const client = new BedrockRuntimeClient({ region: 'us-east-1' });
    const send = jest
      .spyOn(client, 'send')
      .mockImplementationOnce(async () => ({
        $metadata: { requestId: 'req-broken-tool' },
        output: {
          message: {
            role: 'assistant',
            content: [
              { text: 'Keep this answer.' },
              {
                toolUse: {
                  toolUseId: 'tu-empty-name',
                  name: '',
                  input: { query: 'x' },
                },
              },
              {
                toolUse: {
                  toolUseId: 'tu-bad-input',
                  name: 'lookup',
                  input: ['not-an-object'],
                },
              },
              { $unknown: ['futureBlock', { value: 1 }] },
            ],
          },
        },
        stopReason: 'end_turn',
        usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
        metrics: { latencyMs: 0 },
      }))
      .mockImplementationOnce(async () => okResponse);

    const chat = new CustomChatBedrockConverse({
      model: 'anthropic.claude-3-7-sonnet-20250219-v1:0',
      applicationInferenceProfile: OPAQUE_PROFILE,
      region: 'us-east-1',
      client,
      maxRetries: 0,
    });

    try {
      const firstTurn = await chat.invoke([new HumanMessage('First')]);
      expect(firstTurn.tool_calls).toEqual([]);
      expect(firstTurn.content).toEqual([
        { type: 'text', text: 'Keep this answer.' },
      ]);

      const secondTurn = await chat.invoke([
        new HumanMessage('First'),
        firstTurn,
        new HumanMessage('Next'),
      ]);
      expect(secondTurn.content).toBe('OK');

      const nextCmd = send.mock.calls[1]?.[0] as ConverseCommand;
      expect(nextCmd).toBeInstanceOf(ConverseCommand);
      expect(nextCmd.input.messages?.[1]).toEqual({
        role: 'assistant',
        content: [{ text: 'Keep this answer.' }],
      });
    } finally {
      client.destroy();
    }
  });
});

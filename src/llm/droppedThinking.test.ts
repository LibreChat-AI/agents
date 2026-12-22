import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { HumanMessage } from '@langchain/core/messages';
import { RunnableLambda } from '@langchain/core/runnables';
import { BasicTracerProvider } from '@opentelemetry/sdk-trace-base';
import { BaseCallbackHandler } from '@langchain/core/callbacks/base';
import {
  LangfuseOtelSpanAttributes,
  setLangfuseTracerProvider,
} from '@langfuse/tracing';
import type { ReadableSpan, SpanExporter } from '@opentelemetry/sdk-trace-base';
import type { RunnableConfig } from '@langchain/core/runnables';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { createLangfuseHandler, maskRedactedLabelGeneration } from '@/langfuse';
import { createLangfuseSpanProcessor } from '@/langfuseToolOutputTracing';
import { getLangfuseSpanProcessorParams } from '@/langfuseSpanRegistry';
import { attemptInvoke, tryFallbackProviders } from '@/llm/invoke';
import { withLangfuseRuntimeScope } from '@/langfuseRuntimeScope';
import { CustomAnthropic } from '@/llm/anthropic';
import { GraphEvents, Providers } from '@/common';
import { Run } from '@/run';

const MODEL = 'claude-opus-5-6';
const PATH = 'messages.1.content.0';

type Entry = { type: string; path: string; reason: string };
type Frame = { type: string } & Record<string, unknown>;

const dropped = (path = PATH, reason = 'prefix_binding_mismatch'): Entry => ({
  type: 'thinking_dropped',
  path,
  reason,
});

const usage = { input_tokens: 10, output_tokens: 0 };
const text = [
  {
    type: 'content_block_start',
    index: 0,
    content_block: { type: 'text', text: '' },
  },
  {
    type: 'content_block_delta',
    index: 0,
    delta: { type: 'text_delta', text: 'Hi' },
  },
  { type: 'content_block_stop', index: 0 },
];
const toolUse = [
  {
    type: 'content_block_start',
    index: 0,
    content_block: {
      type: 'tool_use',
      id: 'toolu_1',
      name: 'lookup',
      input: {},
    },
  },
  {
    type: 'content_block_delta',
    index: 0,
    delta: { type: 'input_json_delta', partial_json: '{"q":"a"}' },
  },
  { type: 'content_block_stop', index: 0 },
];

/** The events of one response. `undefined` leaves the field out. */
function events({
  start,
  end,
  iterations,
  content = text,
  stop = 'end_turn',
}: {
  start?: unknown;
  end?: unknown;
  iterations?: unknown;
  content?: Frame[];
  stop?: string;
} = {}): Frame[] {
  return [
    {
      type: 'message_start',
      message: {
        id: 'msg_1',
        type: 'message',
        role: 'assistant',
        model: MODEL,
        content: [],
        stop_reason: null,
        stop_sequence: null,
        usage,
        input_transformations: start,
      },
    },
    ...content,
    {
      type: 'message_delta',
      delta: { stop_reason: stop, stop_sequence: null },
      usage: { output_tokens: 5, iterations },
      input_transformations: end,
    },
    { type: 'message_stop' },
  ];
}

const sse = (frames: Frame[]): Response =>
  new Response(
    frames
      .map(
        (frame) => `event: ${frame.type}\ndata: ${JSON.stringify(frame)}\n\n`
      )
      .join(''),
    { headers: { 'content-type': 'text/event-stream' } }
  );

function client(
  responses: Response[],
  options: Record<string, unknown> = {}
): { model: t.ChatModel; bodies: string[]; options: Record<string, unknown> } {
  const bodies: string[] = [];
  const fields = {
    apiKey: 'test',
    model: MODEL,
    streaming: true,
    maxRetries: 0,
    _lc_stream_delay: 0,
    clientOptions: {
      maxRetries: 0,
      fetch: async (_url: unknown, init?: RequestInit): Promise<Response> => {
        bodies.push(String(init?.body));
        return responses[bodies.length - 1];
      },
    },
    ...options,
  };
  const model = new CustomAnthropic(fields as never) as unknown as t.ChatModel;
  return { model, bodies, options: fields };
}

/** Runs `action` under a parent run, which custom events need. */
async function record<T>(
  action: (config: RunnableConfig) => Promise<T>
): Promise<{ result?: T; error?: unknown; logs: t.AgentLogEvent[] }> {
  const logs: t.AgentLogEvent[] = [];
  const callback = BaseCallbackHandler.fromMethods({
    handleCustomEvent: (name, data): void => {
      if (name === GraphEvents.ON_AGENT_LOG) logs.push(data);
    },
  });
  callback.awaitHandlers = true;
  let result: T | undefined;
  let error: unknown;
  await RunnableLambda.from(async (_input: string, config) => {
    try {
      result = await action(config);
    } catch (caught) {
      error = caught;
    }
    await new Promise((resolve) => setImmediate(resolve));
  }).invoke('', {
    callbacks: [callback],
    configurable: { run_id: 'run-1' },
    metadata: { agentId: 'agent-1' },
  });
  return { result, error, logs };
}

const invoke = (
  responses: Response[],
  options?: Record<string, unknown>,
  params: Record<string, unknown> = {}
): ReturnType<typeof record<Partial<t.BaseGraphState>>> =>
  record((config) =>
    attemptInvoke(
      {
        model: client(responses, options).model,
        messages: [new HumanMessage('q')],
        provider: Providers.ANTHROPIC,
        onChunk: () => undefined,
        ...params,
      },
      config
    )
  );

const kwargs = (state?: Partial<t.BaseGraphState>): string =>
  JSON.stringify(state?.messages);

describe('dropped thinking log', () => {
  it('reports one log per call, with no content', async () => {
    const { result, logs } = await invoke([
      sse(
        events({
          start: [
            dropped(),
            dropped('messages.3.content.0'),
            dropped('messages.5.content.0', 'model_binding_mismatch'),
          ],
        })
      ),
    ]);

    expect(logs).toEqual([
      {
        level: 'warn',
        scope: 'thinking',
        message: 'Provider dropped thinking blocks from the request',
        data: {
          model: MODEL,
          dropped: 3,
          reasons: ['prefix_binding_mismatch', 'model_binding_mismatch'],
          firstPath: PATH,
        },
        runId: 'run-1',
        agentId: 'agent-1',
      },
    ]);
    expect(kwargs(result)).not.toMatch(/transformations|dropped_thinking/);
  });

  it.each([
    ['absent', undefined],
    ['empty', []],
    ['null', null],
    [
      'made of entries that dropped nothing or are unknown',
      [
        { ...dropped(), type: 'thinking_mismatch_allowed' },
        dropped(PATH, 'some_new_reason'),
        null,
        'text',
      ],
    ],
  ])('does nothing when the list is %s', async (_name, start) => {
    const { result, logs } = await invoke([sse(events({ start }))]);

    expect(logs).toEqual([]);
    expect(result?.messages).toHaveLength(1);
    expect(kwargs(result)).not.toMatch(/transformations|dropped_thinking/);
  });

  it('leaves an odd path out of the log', async () => {
    const { logs } = await invoke([
      sse(events({ start: [dropped('my secret prompt')] })),
    ]);

    expect(logs[0].data).toMatchObject({ dropped: 1, firstPath: undefined });
  });

  it.each([true, false])(
    'uses the last list after a mid-stream fallback (streamUsage: %s)',
    async (streamUsage) => {
      const { result, logs } = await invoke(
        [
          sse(
            events({
              start: [dropped()],
              end: [
                dropped(),
                dropped('messages.3.content.0', 'model_binding_mismatch'),
              ],
              iterations: [
                { type: 'message', model: MODEL },
                { type: 'fallback_message', model: 'claude-opus-4-8' },
              ],
            })
          ),
        ],
        { streamUsage }
      );

      expect(logs).toHaveLength(1);
      expect(logs[0].data).toMatchObject({
        model: 'claude-opus-4-8',
        dropped: 2,
      });
      expect(kwargs(result)).not.toMatch(/transformations|dropped_thinking/);
    }
  );

  it('reports nothing when the last list is empty', async () => {
    const { logs } = await invoke([
      sse(events({ start: [dropped()], end: [] })),
    ]);

    expect(logs).toEqual([]);
  });

  it('reports a response that was not streamed', async () => {
    const body = {
      id: 'msg_1',
      type: 'message',
      role: 'assistant',
      model: MODEL,
      content: [{ type: 'text', text: 'Hi' }],
      stop_reason: 'end_turn',
      usage,
      input_transformations: [dropped()],
    };
    const { model } = client([Response.json(body)], { streaming: false });
    const { result, logs } = await record((config) =>
      attemptInvoke(
        {
          model: { invoke: model.invoke.bind(model) } as unknown as t.ChatModel,
          messages: [new HumanMessage('q')],
          provider: Providers.ANTHROPIC,
        },
        config
      )
    );

    expect(logs).toHaveLength(1);
    expect(logs[0].data).toMatchObject({ model: MODEL, dropped: 1 });
    expect(result?.messages?.[0].content).toBe('Hi');
    expect(kwargs(result)).not.toMatch(/transformations|dropped_thinking/);
  });

  it('reports each attempt when a fallback runs', async () => {
    const broken = [
      ...events({ start: [dropped()] }).slice(0, 3),
      {
        type: 'error',
        error: { type: 'overloaded_error', message: 'Overloaded' },
      },
    ];
    const second = client([
      sse(events({ start: [dropped(), dropped('messages.3.content.0')] })),
    ]);
    const { result, error, logs } = await record(async (config) => {
      const messages = [new HumanMessage('q')];
      try {
        return await attemptInvoke(
          {
            model: client([sse(broken)]).model,
            messages,
            provider: Providers.ANTHROPIC,
            onChunk: () => undefined,
          },
          config
        );
      } catch (primaryError) {
        return tryFallbackProviders({
          fallbacks: [
            {
              provider: Providers.ANTHROPIC,
              clientOptions: second.options as t.ClientOptions,
            },
          ],
          messages,
          config,
          primaryError,
          onChunk: () => undefined,
        });
      }
    });

    expect(error).toBeUndefined();
    expect(logs.map((log) => log.data?.dropped)).toEqual([1, 2]);
    expect(result?.messages?.[0].content).toEqual([
      expect.objectContaining({ text: 'Hi' }),
    ]);
  });

  it.each([
    ['an empty list', { start: [] }, 0],
    ['dropped blocks', { start: [dropped()] }, 1],
    ['a fallback', { start: [dropped()], end: [dropped()] }, 1],
  ])(
    'works with provider text protection for %s',
    async (_name, lists, count) => {
      const { result, error, logs } = await invoke(
        [sse(events(lists))],
        undefined,
        {
          providerTextProtection: {
            version: 1,
            timeoutMs: 10_000,
            maxAttemptBytes: 64 * 1024,
            maxBufferedBytes: 256 * 1024,
            classify: () => 'prose',
            inspect: ({ content }: { content: string }) => ({
              version: 1,
              ok: true,
              value: { content, replacements: 0, categories: [] },
            }),
          },
        }
      );

      expect(error).toBeUndefined();
      expect(result?.messages).toHaveLength(1);
      expect(logs).toHaveLength(count);
    }
  );
});

it('sends nothing about it back and keeps it out of the run messages', async () => {
  const { model, bodies } = client([
    sse(events({ start: [dropped()], content: toolUse, stop: 'tool_use' })),
    sse(events({ start: [] })),
  ]);
  const logs: t.AgentLogEvent[] = [];
  const lookup = tool(async () => 'found', {
    name: 'lookup',
    description: 'Looks up a value.',
    schema: z.object({ q: z.string() }),
  });
  const run = await Run.create<t.IState>({
    runId: 'dropped-thinking-run',
    graphConfig: {
      type: 'standard',
      llmConfig: { provider: Providers.ANTHROPIC, streaming: true },
      instructions: 'Help.',
      tools: [lookup],
    },
    returnContent: true,
    skipCleanup: true,
    customHandlers: {
      [GraphEvents.ON_AGENT_LOG]: {
        handle: (_event, data): void => {
          logs.push(data as t.AgentLogEvent);
        },
      },
    },
  });
  run.Graph!.overrideModel = (model as CustomAnthropic).bindTools([
    lookup,
  ]) as unknown as t.ChatModel;
  await run.processStream(
    { messages: [new HumanMessage('q')] },
    { version: 'v2', configurable: { thread_id: 'dropped-thinking' } }
  );

  expect(logs.filter((log) => log.scope === 'thinking')).toHaveLength(1);
  expect(bodies).toHaveLength(2);
  expect(bodies[1]).toContain('toolu_1');
  expect(bodies[1]).not.toMatch(
    /transformations|dropped_thinking|thinking_dropped/
  );
  const messages = run.Graph!.getRunMessages() as BaseMessage[];
  expect(messages.length).toBeGreaterThan(1);
  expect(JSON.stringify(messages)).not.toMatch(
    /transformations|dropped_thinking|thinking_dropped/
  );
});

describe('dropped thinking in Langfuse', () => {
  const metadata = `${LangfuseOtelSpanAttributes.OBSERVATION_METADATA}.`;

  async function trace(
    start: unknown,
    privacy?: t.LangfusePrivacyConfig,
    label = false,
    callerMetadata?: Record<string, unknown>
  ): Promise<ReadableSpan> {
    const spans: ReadableSpan[] = [];
    const exporter: SpanExporter = {
      export: (batch, done): void => {
        spans.push(...batch);
        done({ code: 0 });
      },
      shutdown: async () => undefined,
    };
    const langfuse: t.LangfuseConfig = {
      enabled: true,
      publicKey: 'pk',
      secretKey: 'sk',
      baseUrl: 'https://langfuse.test',
      privacy,
    };
    const processor = createLangfuseSpanProcessor(
      {
        ...getLangfuseSpanProcessorParams(langfuse),
        exporter,
        shouldExportSpan: () => true,
      },
      langfuse
    );
    setLangfuseTracerProvider(
      new BasicTracerProvider({ spanProcessors: [processor] })
    );
    try {
      const handler = createLangfuseHandler({ langfuse })!;
      if (label) {
        maskRedactedLabelGeneration(handler, {
          modelPrompt: 'q',
          tracedPrompt: 'hidden',
          redaction: {
            enabled: true,
            redactedToolNames: new Set(),
            redactedToolNameMatchMode: 'exact',
            redactionText: '[hidden]',
          },
        });
      }
      await withLangfuseRuntimeScope({ langfuse }, () =>
        attemptInvoke(
          {
            model: client([sse(events({ start }))]).model,
            messages: [new HumanMessage('q')],
            provider: Providers.ANTHROPIC,
            onChunk: () => undefined,
          },
          { callbacks: [handler], metadata: callerMetadata }
        )
      );
      await processor.forceFlush();
    } finally {
      setLangfuseTracerProvider(null);
    }
    const generation = spans.find(
      (span) =>
        span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_TYPE] ===
        'generation'
    );
    if (generation == null) throw new Error('expected a generation');
    return generation;
  }

  const list = [
    dropped(),
    dropped('messages.3.content.0', 'model_binding_mismatch'),
  ];

  it.each([
    ['full content', undefined, false, 'Hi'],
    ['a masked label', undefined, true, '[hidden]'],
    ['metrics only', { mode: 'metricsOnly' }, false, undefined],
    [
      'masked text',
      { mode: 'masked', mask: () => (): string => '[x]' },
      false,
      undefined,
    ],
    ['masked text without a mask', { mode: 'masked' }, false, undefined],
  ] as const)(
    'keeps the count and reasons with %s',
    async (_name, privacy, label, output) => {
      const { attributes } = await trace(
        list,
        privacy as t.LangfusePrivacyConfig | undefined,
        label
      );

      expect(attributes[`${metadata}droppedThinkingBlocks`]).toBe('2');
      expect(String(attributes[`${metadata}droppedThinkingReasons`])).toContain(
        'model_binding_mismatch,prefix_binding_mismatch'
      );
      const traced = String(
        attributes[LangfuseOtelSpanAttributes.OBSERVATION_OUTPUT]
      );
      if (output == null) {
        expect(traced).not.toContain('Hi');
      } else {
        expect(traced).toContain(output);
      }
    }
  );

  it('adds nothing when no block was dropped', async () => {
    const { attributes } = await trace([]);

    expect(Object.keys(attributes).join()).not.toContain('droppedThinking');
  });

  const caller = {
    droppedThinkingBlocks: 4815162342,
    droppedThinkingReasons: 'prefix_binding_mismatch',
  };

  it('exports what a caller files under the same names when nothing is masked', async () => {
    const { attributes } = await trace([], undefined, false, caller);

    expect(JSON.stringify(attributes)).toContain('4815162342');
  });

  it.each([
    ['metrics only', { mode: 'metricsOnly' }],
    ['masked text', { mode: 'masked', mask: () => (): string => '[x]' }],
    ['masked text without a mask', { mode: 'masked' }],
  ] as const)(
    'masks what a caller files under the same names with %s',
    async (_name, privacy) => {
      for (const start of [[], list]) {
        const { attributes } = await trace(
          start,
          privacy as t.LangfusePrivacyConfig,
          false,
          caller
        );
        const exported = JSON.stringify(attributes);

        expect(exported).not.toContain('4815162342');
        expect(exported.includes('prefix_binding_mismatch')).toBe(
          start.length > 0
        );
      }
    }
  );
});

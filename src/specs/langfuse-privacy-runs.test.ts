import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { context } from '@opentelemetry/api';
import { suppressTracing } from '@opentelemetry/core';
import { HumanMessage } from '@langchain/core/messages';
import { getLangfuseTracerProvider } from '@langfuse/tracing';
import { FakeListChatModel } from '@langchain/core/utils/testing';
import {
  BasicTracerProvider,
  SimpleSpanProcessor,
} from '@opentelemetry/sdk-trace-base';
import type { ReadableSpan } from '@opentelemetry/sdk-trace-base';
import type { ToolCall } from '@langchain/core/messages/tool';
import type { ExportResult } from '@opentelemetry/core';
import type * as t from '@/types';
import {
  LANGFUSE_MASKED_PRIVACY_SUPPORTED,
  LANGFUSE_PRIVACY_ENFORCEMENT_SUPPORTED,
} from '@/index';
import {
  Constants,
  ContentTypes,
  GraphEvents,
  Providers,
  TitleMethod,
} from '@/common';
import { LANGFUSE_OBSERVATION_METADATA_ARTIFACT_KEY } from '@/langfuseToolOutputTracing';
import { ensureOpenTelemetryContextManager } from '@/instrumentation';
import * as providers from '@/llm/providers';
import { Run } from '@/run';

const mockExported: ReadableSpan[] = [];

jest.mock('@langfuse/otel', () => {
  const actual = jest.requireActual('@langfuse/otel');
  class CapturingLangfuseSpanProcessor extends actual.LangfuseSpanProcessor {
    constructor(params?: Record<string, unknown>) {
      super({
        ...params,
        exportMode: 'immediate',
        shouldExportSpan: () => true,
        exporter: {
          export: (
            spans: ReadableSpan[],
            done: (result: ExportResult) => void
          ) => {
            mockExported.push(...spans);
            done({ code: 0 });
          },
          shutdown: () => Promise.resolve(),
        },
      });
    }
  }
  return { ...actual, LangfuseSpanProcessor: CapturingLangfuseSpanProcessor };
});

/**
 * Drives whole agent runs through the real routing processor, the redacting
 * wrapper, and the real `LangfuseSpanProcessor` with an in-memory exporter,
 * then looks for unique content markers anywhere in what would be exported:
 * attributes, status, events, links, and names. The per-attribute specs prove
 * each redaction rule; this proves no run path (tool dispatch, subagents,
 * summarization, titles, failures) puts a marker past them.
 */
const CANARY = {
  system: 'canary-system-9f3a',
  user: 'canary-user-9f3a',
  toolArgs: 'canary-tool-args-9f3a',
  toolOutput: 'canary-tool-output-9f3a',
  toolError: 'canary-tool-error-9f3a',
  assistant: 'canary-assistant-9f3a',
  subagentTask: 'canary-subagent-task-9f3a',
  subagentSystem: 'canary-subagent-system-9f3a',
  graphTask: 'canary-graph-task-9f3a',
  summaryPrompt: 'canary-summary-prompt-9f3a',
  old: 'canary-old-context-9f3a',
  title: 'canary-title-9f3a',
  reasoning: 'canary-reasoning-9f3a',
  hostOutput: 'canary-host-output-9f3a',
  hostMetadata: 'canary-host-metadata-9f3a',
  hostIdentity: 'canary-host-identity-9f3a',
  hostAttachment: 'canary-host-attachment-9f3a',
} as const;

/**
 * Derived from the real factory so a change to the provider constructor
 * signature breaks this stub instead of being absorbed by an `any`.
 */
type OpenAIModelClass = ReturnType<
  typeof providers.getChatModelClass<Providers.OPENAI>
>;

class PrivacyFakeChatModel extends FakeListChatModel {
  constructor(_config: ConstructorParameters<OpenAIModelClass>[0]) {
    super({ responses: [`${CANARY.assistant} provider response`] });
  }
}

const echoTool = tool(async ({ text }) => `${CANARY.toolOutput}:${text}`, {
  name: 'echo',
  description: 'Echoes text for privacy tests.',
  schema: z.object({ text: z.string() }),
});

const failingTool = tool(
  async () => {
    throw new Error(`${CANARY.toolError} invalid user value`);
  },
  {
    name: 'fail',
    description: 'Always fails for privacy tests.',
    schema: z.object({}),
  }
);

/**
 * Content the SDK never records, even without privacy: attachments ride the
 * result artifact, and reserved artifact metadata cannot use run-identity keys.
 */
const UNTRACED = new Set(['hostAttachment', 'hostIdentity']);

type Privacy = t.LangfusePrivacyConfig | undefined;

function langfuseConfig(privacy: Privacy): t.LangfuseConfig {
  return {
    enabled: true,
    publicKey: 'pk-privacy-runs',
    secretKey: 'sk-privacy-runs',
    baseUrl: 'https://langfuse.privacy-runs',
    deterministicTraceId: true,
    ...(privacy != null ? { privacy } : {}),
  };
}

/** Stands in for a host's detector: it hides every marker and nothing else. */
const hideMarkers: t.LangfuseTextMask = (text) =>
  text.replace(/canary-[a-z-]+-9f3a/g, '[masked]');

/**
 * The host's own tracer, standing in for its HTTP and database
 * instrumentation. A tool starts a span on it, the way a tool's outbound
 * request would.
 */
const mockHostSpans: ReadableSpan[] = [];
const hostProvider = new BasicTracerProvider({
  spanProcessors: [
    new SimpleSpanProcessor({
      export: (spans, done) => {
        mockHostSpans.push(...spans);
        done({ code: 0 });
      },
      shutdown: () => Promise.resolve(),
    }),
  ],
});

const probeTool = tool(
  async () => {
    hostProvider.getTracer('host').startSpan('host-request').end();
    return 'probed';
  },
  {
    name: 'probe',
    description: 'Starts a span on the host tracer.',
    schema: z.object({}),
  }
);

async function probeFlow(langfuse: t.LangfuseConfig): Promise<ReadableSpan[]> {
  mockExported.length = 0;
  mockHostSpans.length = 0;
  const run = await Run.create<t.IState>({
    runId: 'privacy-suppressed',
    graphConfig: {
      type: 'standard',
      agents: [{ ...member('parent', 'Use the probe.'), tools: [probeTool] }],
    },
    langfuse,
    returnContent: true,
    skipCleanup: true,
  });
  run.Graph?.overrideTestModel(['Probing.', 'Probed.'], 1, [
    toolCall('call_probe', 'probe', {}),
  ]);
  await run.processStream(
    { messages: [new HumanMessage('Probe the host.')] },
    callerConfig('thread-suppressed')
  );
  const provider = getLangfuseTracerProvider() as {
    forceFlush?: () => Promise<void>;
  };
  await provider.forceFlush?.();
  return [...mockExported];
}

function member(agentId: string, instructions: string): t.AgentInputs {
  return {
    agentId,
    name: `Agent ${agentId}`,
    provider: Providers.OPENAI,
    clientOptions: { modelName: 'gpt-4o-mini', apiKey: 'test-key' },
    instructions,
    maxContextTokens: 8000,
  };
}

function toolCall(
  id: string,
  name: string,
  args: Record<string, unknown>
): ToolCall {
  return { id, name, args, type: 'tool_call' };
}

const callerConfig = (thread: string) => ({
  configurable: { thread_id: thread, user_id: 'user-internal' },
  streamMode: 'values',
  version: 'v2' as const,
});

async function toolAndTitleFlow(privacy: Privacy): Promise<void> {
  const run = await Run.create<t.IState>({
    runId: 'privacy-tools',
    graphConfig: {
      type: 'standard',
      agents: [
        {
          ...member('parent', CANARY.system),
          tools: [echoTool, failingTool],
          subagentConfigs: [
            {
              type: 'researcher',
              name: 'Researcher',
              description: 'Answers delegated research tasks.',
              agentInputs: member('researcher', CANARY.subagentSystem),
            },
          ],
        },
      ],
    },
    langfuse: langfuseConfig(privacy),
    returnContent: true,
    skipCleanup: true,
  });
  run.Graph?.overrideTestModel(
    [`${CANARY.assistant} using tools.`, `${CANARY.assistant} final answer.`],
    1,
    [
      toolCall('call_echo', 'echo', { text: CANARY.toolArgs }),
      toolCall('call_fail', 'fail', {}),
      toolCall('call_subagent', Constants.SUBAGENT, {
        description: CANARY.subagentTask,
        subagent_type: 'researcher',
      }),
    ]
  );
  await run.processStream(
    { messages: [new HumanMessage(CANARY.user)] },
    callerConfig('thread-tools')
  );
  await run.generateTitle({
    provider: Providers.OPENAI,
    inputText: `${CANARY.user} ${CANARY.title}`,
    titleMethod: TitleMethod.COMPLETION,
    contentParts: [{ type: ContentTypes.TEXT, text: CANARY.assistant }],
    chainOptions: { configurable: callerConfig('thread-tools').configurable },
  });
  const { configurable } = callerConfig('thread-tools');
  const entry = {
    toolName: 'echo',
    toolInput: { text: CANARY.toolArgs },
    toolOutput: CANARY.toolOutput,
    status: 'success' as const,
  };
  await run.generateActivityLabel({
    provider: Providers.OPENAI,
    entries: [entry],
    thinkingExcerpts: [CANARY.reasoning],
    lastAssistantText: CANARY.assistant,
    chainOptions: { configurable },
  });
  await run.generateReasoningLabel({
    provider: Providers.OPENAI,
    visibleReasoning: CANARY.reasoning,
    reasoningStepId: 'step-privacy',
    revision: 0,
    chainOptions: { configurable },
  });
  await run.generateActivityPhaseLabel({
    provider: Providers.OPENAI,
    activities: [
      { entries: [entry] },
      { thinkingExcerpts: [CANARY.reasoning] },
    ],
    assistantContext: [CANARY.assistant],
    sourceRunId: 'privacy-tools',
    responseId: 'response-privacy',
    chainOptions: { configurable },
  });
}

async function hostToolFlow(privacy: Privacy): Promise<void> {
  const run = await Run.create<t.IState>({
    runId: 'privacy-host',
    graphConfig: {
      type: 'standard',
      llmConfig: {
        provider: Providers.OPENAI,
        streaming: true,
        streamUsage: false,
      },
      toolDefinitions: [
        {
          name: 'query',
          description: 'Host query',
          parameters: { type: 'object', properties: {} },
        },
        {
          name: 'failed_query',
          description: 'Failing host query',
          parameters: { type: 'object', properties: {} },
        },
      ],
    },
    langfuse: langfuseConfig(privacy),
    returnContent: true,
    skipCleanup: true,
    customHandlers: {
      [GraphEvents.ON_TOOL_EXECUTE]: {
        handle: (_event, rawData) => {
          const data = rawData as t.ToolExecuteBatchRequest;
          data.resolve(
            data.toolCalls.map((call) =>
              call.name === 'failed_query'
                ? {
                  toolCallId: call.id,
                  status: 'error' as const,
                  content: CANARY.hostOutput,
                  errorMessage: CANARY.toolError,
                }
                : {
                  toolCallId: call.id,
                  status: 'success' as const,
                  content: CANARY.hostOutput,
                  artifact: {
                    privateAttachment: CANARY.hostAttachment,
                    [LANGFUSE_OBSERVATION_METADATA_ARTIFACT_KEY]: {
                      query_note: CANARY.hostMetadata,
                      responseId: CANARY.hostIdentity,
                    },
                  },
                }
            )
          );
        },
      },
    },
  });
  run.Graph?.overrideTestModel(
    [`${CANARY.assistant} querying.`, `${CANARY.assistant} complete.`],
    1,
    [
      toolCall('call_host', 'query', { question: CANARY.toolArgs }),
      toolCall('call_host_failed', 'failed_query', {}),
    ]
  );
  await run.processStream(
    { messages: [new HumanMessage(CANARY.user)] },
    callerConfig('thread-host')
  );
}

async function graphSubagentFlow(privacy: Privacy): Promise<void> {
  const run = await Run.create<t.IState>({
    runId: 'privacy-graph',
    graphConfig: {
      type: 'standard',
      agents: [
        {
          ...member('parent', CANARY.system),
          maxSubagentDepth: 1,
          subagentConfigs: [
            {
              kind: 'graph',
              type: 'research-team',
              name: 'Research Team',
              description: 'Runs a bounded research chain.',
              agents: [
                member('entry', CANARY.subagentSystem),
                member('result', CANARY.subagentSystem),
              ],
              edges: [
                {
                  from: 'entry',
                  to: 'result',
                  edgeType: 'direct',
                  prompt: 'Proceed to result.',
                },
              ],
              entryAgentId: 'entry',
              resultAgentId: 'result',
            },
          ],
        },
      ],
    },
    langfuse: langfuseConfig(privacy),
    returnContent: true,
    skipCleanup: true,
  });
  run.Graph?.overrideTestModel(
    [`${CANARY.assistant} delegating.`, `${CANARY.assistant} done.`],
    1,
    [
      toolCall('call_graph', Constants.SUBAGENT, {
        description: CANARY.graphTask,
        subagent_type: 'research-team',
      }),
    ]
  );
  await run.processStream(
    { messages: [new HumanMessage(CANARY.user)] },
    callerConfig('thread-graph')
  );
}

const compactingTokenCounter: t.TokenCounter = (message) => {
  if (message._getType() === 'system') {
    return 1;
  }
  const content = message.content;
  return typeof content === 'string'
    ? content.length
    : JSON.stringify(content).length;
};

async function summarizationFlow(privacy: Privacy): Promise<void> {
  const run = await Run.create<t.IState>({
    runId: 'privacy-summary',
    graphConfig: {
      type: 'standard',
      agents: [
        {
          ...member('parent', CANARY.system),
          maxContextTokens: 340,
          summarizationEnabled: true,
          summarizationConfig: {
            prompt: CANARY.summaryPrompt,
            maxSummaryTokens: 32,
            retainRecent: { turns: 0 },
          },
        },
      ],
    },
    langfuse: langfuseConfig(privacy),
    tokenCounter: compactingTokenCounter,
    returnContent: true,
    skipCleanup: true,
  });
  run.Graph?.overrideTestModel([`${CANARY.assistant} after summary.`], 1);
  await run.processStream(
    {
      messages: [
        new HumanMessage(`${CANARY.old} first `.repeat(8)),
        new HumanMessage(`${CANARY.old} second `.repeat(8)),
        new HumanMessage(CANARY.user),
      ],
    },
    callerConfig('thread-summary')
  );
}

async function exportFlows(privacy: Privacy): Promise<ReadableSpan[]> {
  mockExported.length = 0;
  await toolAndTitleFlow(privacy);
  await hostToolFlow(privacy);
  await graphSubagentFlow(privacy);
  await summarizationFlow(privacy);
  const provider = getLangfuseTracerProvider() as {
    forceFlush?: () => Promise<void>;
  };
  await provider.forceFlush?.();
  return [...mockExported];
}

/** Everything a span would put on the wire. */
function serializeSpan(span: ReadableSpan): string {
  return JSON.stringify({
    name: span.name,
    status: span.status,
    attributes: span.attributes,
    events: span.events.map((event) => ({
      name: event.name,
      attributes: event.attributes,
    })),
    links: span.links.map((link) => link.attributes),
    resource: span.resource.attributes,
  });
}

function findLeaks(spans: ReadableSpan[]): string[] {
  const leaks: string[] = [];
  for (const span of spans) {
    const serialized = serializeSpan(span);
    for (const [label, marker] of Object.entries(CANARY)) {
      if (serialized.includes(marker)) {
        leaks.push(`${label} in ${span.name}`);
      }
    }
  }
  return leaks;
}

describe('Langfuse privacy across whole runs', () => {
  let getChatModelClassSpy: jest.SpyInstance;
  const originalGetChatModelClass = providers.getChatModelClass;

  beforeEach(() => {
    delete process.env.LANGFUSE_PUBLIC_KEY;
    delete process.env.LANGFUSE_SECRET_KEY;
    delete process.env.LANGFUSE_BASE_URL;
    delete process.env.LANGFUSE_BASEURL;
    getChatModelClassSpy = jest
      .spyOn(providers, 'getChatModelClass')
      .mockImplementation(((provider: Providers) => {
        if (provider === Providers.OPENAI) {
          /**
           * A fake is not a `ChatOpenAI`, so the class identity cannot be
           * satisfied structurally; the constructor contract above is what
           * this harness depends on.
           */
          return PrivacyFakeChatModel as unknown as OpenAIModelClass;
        }
        return originalGetChatModelClass(provider);
      }) as typeof providers.getChatModelClass);
  });

  afterEach(() => {
    getChatModelClassSpy.mockRestore();
  });

  it('exports the capability hosts gate on from the package root @scenario:capability-export', () => {
    expect(LANGFUSE_PRIVACY_ENFORCEMENT_SUPPORTED).toBe(true);
    expect(LANGFUSE_MASKED_PRIVACY_SUPPORTED).toBe(true);
  });

  it('exports the markers in full mode, so the harness can see content', async () => {
    const spans = await exportFlows(undefined);

    expect(spans.length).toBeGreaterThan(0);
    const exported = spans.map(serializeSpan).join('\n');
    const missing = Object.entries(CANARY)
      .filter(
        ([label, marker]) => !UNTRACED.has(label) && !exported.includes(marker)
      )
      .map(([label]) => label);
    expect(missing).toEqual([]);
  });

  it('exports no marker from any span under metricsOnly @scenario:metrics-only-exports-no-content', async () => {
    const spans = await exportFlows({ mode: 'metricsOnly' });

    expect(spans.length).toBeGreaterThan(0);
    expect(findLeaks(spans)).toEqual([]);
  });

  it('exports no marker under masked, and keeps the text around it @scenario:masked-exports-no-marker', async () => {
    const full = await exportFlows(undefined);
    const spans = await exportFlows({
      mode: 'masked',
      mask: () => hideMarkers,
    });

    expect(spans.length).toBe(full.length);
    expect(findLeaks(spans)).toEqual([]);
    const exported = spans.map(serializeSpan).join('\n');
    expect(exported).toContain('[masked] final answer.');
    expect(exported).toContain('[masked] provider response');
  });

  it('exports no marker when the mask fails on every value @scenario:masked-fails-closed', async () => {
    const spans = await exportFlows({
      mode: 'masked',
      mask: () => () => {
        throw new Error('detector down');
      },
    });

    expect(spans.length).toBeGreaterThan(0);
    expect(findLeaks(spans)).toEqual([]);
  });

  describe('under a context the host suppressed', () => {
    const suppressed = <T>(action: () => Promise<T>): Promise<T> => {
      ensureOpenTelemetryContextManager();
      return context.with(suppressTracing(context.active()), action);
    };

    it('records the host span when nothing is suppressed, so the probe works', async () => {
      const spans = await probeFlow(langfuseConfig(undefined));

      expect(spans.length).toBeGreaterThan(0);
      expect(mockHostSpans.map((span) => span.name)).toEqual(['host-request']);
    });

    it('records nothing by default @scenario:suppression-honored', async () => {
      const spans = await suppressed(() =>
        probeFlow(langfuseConfig(undefined))
      );

      expect(spans).toEqual([]);
      expect(mockHostSpans).toEqual([]);
    });

    it('records Langfuse observations when the run asks, and nothing on the host tracer @scenario:suppression-lifted-for-langfuse-only', async () => {
      const open = await probeFlow(langfuseConfig(undefined));
      const spans = await suppressed(() =>
        probeFlow({ ...langfuseConfig(undefined), ignoreSuppression: true })
      );

      expect(spans.map((span) => span.name).sort()).toEqual(
        open.map((span) => span.name).sort()
      );
      expect(mockHostSpans).toEqual([]);
    });

    it('does not let an agent overlay lift the suppression @scenario:masked-run-level', async () => {
      mockExported.length = 0;
      const run = await Run.create<t.IState>({
        runId: 'privacy-suppressed-overlay',
        graphConfig: {
          type: 'standard',
          agents: [
            {
              ...member('parent', 'Answer.'),
              langfuse: { ignoreSuppression: true },
            },
          ],
        },
        langfuse: langfuseConfig(undefined),
        returnContent: true,
        skipCleanup: true,
      });
      run.Graph?.overrideTestModel(['Answered.'], 1);
      await suppressed(() =>
        run.processStream(
          { messages: [new HumanMessage('Hello.')] },
          callerConfig('thread-suppressed-overlay')
        )
      );
      const provider = getLangfuseTracerProvider() as {
        forceFlush?: () => Promise<void>;
      };
      await provider.forceFlush?.();

      expect(mockExported).toEqual([]);
    });
  });
});

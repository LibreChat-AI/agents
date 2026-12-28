import { HumanMessage } from '@langchain/core/messages';
import { getLangfuseTracerProvider } from '@langfuse/tracing';
import { FakeListChatModel } from '@langchain/core/utils/testing';
import type { ReadableSpan } from '@opentelemetry/sdk-trace-base';
import type { ExportResult } from '@opentelemetry/core';
import type * as t from '@/types';
import { LANGFUSE_AGENT_NODE_METADATA_KEY, Providers } from '@/common';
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

type OpenAIModelClass = ReturnType<
  typeof providers.getChatModelClass<Providers.OPENAI>
>;

class NamingFakeChatModel extends FakeListChatModel {
  constructor(_config: ConstructorParameters<OpenAIModelClass>[0]) {
    super({ responses: ['done'] });
  }
}

function member(agentId: string, name?: string): t.AgentInputs {
  return {
    agentId,
    ...(name != null ? { name } : {}),
    provider: Providers.OPENAI,
    clientOptions: { modelName: 'gpt-4o-mini', apiKey: 'test-key' },
    instructions: 'Answer briefly.',
    maxContextTokens: 8000,
  };
}

async function exportNames(
  runId: string,
  graphConfig: t.RunConfig['graphConfig']
): Promise<string[]> {
  mockExported.length = 0;
  const run = await Run.create<t.IState>({
    runId,
    graphConfig,
    langfuse: {
      enabled: true,
      publicKey: 'pk-node-names',
      secretKey: 'sk-node-names',
      baseUrl: 'https://langfuse.node-names',
    },
    returnContent: true,
    skipCleanup: true,
  });
  run.Graph?.overrideTestModel(['First.', 'Second.'], 1);
  const callerConfig = {
    version: 'v2' as const,
    streamMode: 'values',
    configurable: { thread_id: runId, user_id: 'user' },
  };
  await run.processStream(
    { messages: [new HumanMessage('Hello')] },
    callerConfig
  );
  const provider = getLangfuseTracerProvider() as {
    forceFlush?: () => Promise<void>;
  };
  await provider.forceFlush?.();
  expect(
    mockExported.flatMap((span) =>
      Object.keys(span.attributes).filter((key) =>
        key.includes(LANGFUSE_AGENT_NODE_METADATA_KEY)
      )
    )
  ).toEqual([]);
  return mockExported.map((span) => span.name);
}

describe('Langfuse agent node names', () => {
  let getChatModelClassSpy: jest.SpyInstance;

  beforeEach(() => {
    getChatModelClassSpy = jest
      .spyOn(providers, 'getChatModelClass')
      .mockReturnValue(NamingFakeChatModel as never);
  });

  afterEach(() => {
    getChatModelClassSpy.mockRestore();
  });

  it('names the agent node of a single-agent run after the agent', async () => {
    const names = await exportNames('single', {
      type: 'standard',
      agents: [member('agent_abc123', 'Analyst')],
    });

    expect(names).toContain('Analyst');
    expect(names).not.toContain('agent_abc123');
  });

  it('keeps the id of an agent without a name', async () => {
    const names = await exportNames('unnamed', {
      type: 'standard',
      agents: [member('agent_abc123')],
    });

    expect(names).toContain('agent_abc123');
  });

  it('names every agent node of a multi-agent run', async () => {
    const names = await exportNames('multi', {
      type: 'multi-agent',
      agents: [member('agent_abc123', 'Analyst'), member('agent_def456')],
      edges: [{ from: 'agent_abc123', to: 'agent_def456', edgeType: 'direct' }],
    });

    expect(names).toContain('Analyst');
    expect(names).not.toContain('agent_abc123');
    expect(names).toContain('agent_def456');
  });
});

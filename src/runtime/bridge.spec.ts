import { z } from 'zod';
import jwt from 'jsonwebtoken';
import { randomUUID } from 'node:crypto';
import WebSocket, { WebSocketServer } from 'ws';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import { FakeChatModel as TestModel } from '@langchain/core/utils/testing';
import type { AddressInfo } from 'node:net';
import type {
  PermissionDeniedHookInput,
  PreToolUseHookInput,
  PreToolUseHookOutput,
  ToolApprovalDecision,
  ToolExecuteBatchRequest,
} from '@/index';
import type { RemoteSdkServerOptions } from './server';
import type { RemoteSdkFactoryInput, RemoteSdkPause } from './types';
import type { IState, RunConfig, RunStep } from '@/index';
import {
  Run,
  Providers,
  GraphEvents,
  FakeChatModel,
  MemorySaver,
  HookRegistry,
  Constants,
  ContentTypes,
  isToolInputInterrupt,
  createContentAggregator,
} from '@/index';
import { HumanMessage, AIMessageChunk } from '@/langchain/messages';
import { isToolApprovalInterrupt } from '@/types/hitl';
import { createRemoteSdkServer } from './server';
import { createRemoteSdkRun } from './client';
import { tool } from '@/langchain/tools';
import { createSdkPeer } from './peer';

const secret = 'sdk-runtime-test-secret-at-least-32-characters';
const identity = {
  runtimeId: 'custom',
  agentId: 'agent_saved',
  userId: 'user',
  tenantId: 'tenant',
  conversationId: 'conversation',
  runId: 'response',
};
function hostConfig(): RunConfig {
  return {
    runId: identity.runId,
    tokenCounter: () => 1,
    returnContent: true,
    graphConfig: {
      type: 'standard',
      llmConfig: { provider: Providers.OPENAI },
      agents: [
        {
          agentId: identity.agentId,
          provider: Providers.OPENAI,
          clientOptions: { model: 'gpt-4.1' },
          tools: [],
        },
      ],
    },
  };
}
const invocation = () => ({
  version: 'v2' as const,
  configurable: { thread_id: identity.conversationId },
});
async function factory(input: RemoteSdkFactoryInput) {
  const run = await Run.create({
    ...input.config,
    returnContent: true,
    tokenCounter: () => 1,
    graphConfig: {
      type: 'standard',
      compileOptions: input.compileOptions,
      llmConfig: { provider: Providers.OPENAI },
      agents: [
        {
          agentId: input.identity.agentId,
          provider: Providers.OPENAI,
          clientOptions: { model: 'gpt-4.1' },
          tools: [],
        },
      ],
    },
  });
  if (!run.Graph) throw new Error('Missing graph');
  run.Graph.overrideModel = new FakeChatModel({
    responses: ['A separately hosted SDK reply'],
    sleep: 1,
  });
  return run;
}
async function fixture(
  createRun = factory,
  overrides: Partial<RemoteSdkServerOptions> = {}
) {
  const runtime = createRemoteSdkServer({
    runtimeId: identity.runtimeId,
    secret,
    authorize: (principal) => principal.agentId === identity.agentId,
    createRun,
    ...overrides,
  });
  await new Promise<void>((resolve) =>
    runtime.server.listen(0, '127.0.0.1', resolve)
  );
  const url = `ws://127.0.0.1:${(runtime.server.address() as AddressInfo).port}/sdk`;
  return { ...runtime, remote: { url, secret } };
}

function signedToken(overrides: Record<string, unknown> = {}) {
  return jwt.sign(
    {
      protocolVersion: 1,
      identity,
      threadId: identity.conversationId,
      invocationId: randomUUID(),
      ...overrides,
    },
    secret,
    {
      algorithm: 'HS256',
      audience: identity.runtimeId,
      issuer: 'librechat-sdk',
      expiresIn: '60s',
    }
  );
}
async function connect(url: string, token: string): Promise<WebSocket> {
  const socket = new WebSocket(url, {
    headers: { Authorization: `Bearer ${token}` },
  });
  return new Promise((resolve, reject) => {
    socket.once('open', () => resolve(socket));
    socket.once('error', reject);
  });
}
describe('remote SDK runtime bridge', () => {
  it('requires explicit worker recovery support without starting execution', async () => {
    const createRun = jest.fn(factory);
    const runtime = await fixture(createRun);
    try {
      const run = await createRemoteSdkRun({
        config: hostConfig(),
        identity,
        remote: {
          ...runtime.remote,
          recovery: {
            maxDisconnectMs: 100,
            retryDelayMs: 20,
            maxJournalBytes: 10000,
          },
        },
      });
      await expect(
        run.processStream(
          { messages: [new HumanMessage('hello')] },
          invocation()
        )
      ).rejects.toThrow('recovery');
      expect(createRun).not.toHaveBeenCalled();
    } finally {
      await runtime.close();
    }
  });

  it('bounds pending authorization and releases a disconnected admission without executing it', async () => {
    let release!: (allowed: boolean) => void;
    let entered!: () => void;
    const ready = new Promise<void>((resolve) => {
      entered = resolve;
    });
    const createRun = jest.fn(factory);
    const authorize = jest
      .fn()
      .mockImplementationOnce(() => {
        entered();
        return new Promise<boolean>((resolve) => {
          release = resolve;
        });
      })
      .mockReturnValue(true);
    const runtime = await fixture(createRun, {
      maxConcurrentRuns: 1,
      authorize,
    });
    try {
      const first = new WebSocket(runtime.remote.url, {
        headers: { Authorization: `Bearer ${signedToken()}` },
      });
      first.on('error', () => undefined);
      await ready;
      await expect(
        connect(runtime.remote.url, signedToken())
      ).rejects.toThrow();
      expect(authorize).toHaveBeenCalledTimes(1);
      const closed = new Promise<void>((resolve) =>
        first.once('close', () => resolve())
      );
      first.terminate();
      await closed;
      release(true);
      await new Promise<void>((resolve) => setImmediate(resolve));
      const next = await connect(runtime.remote.url, signedToken());
      next.close();
      expect(createRun).not.toHaveBeenCalled();
    } finally {
      release(true);
      await runtime.close();
    }
  });
  it('aborts and closes pending authorization during server shutdown', async () => {
    let release!: (allowed: boolean) => void;
    let entered!: () => void;
    let signal: AbortSignal | undefined;
    const ready = new Promise<void>((resolve) => {
      entered = resolve;
    });
    const runtime = await fixture(factory, {
      authorize: (_identity, admissionSignal) => {
        signal = admissionSignal;
        entered();
        return new Promise<boolean>((resolve) => {
          release = resolve;
        });
      },
    });
    const socket = new WebSocket(runtime.remote.url, {
      headers: { Authorization: `Bearer ${signedToken()}` },
    });
    socket.on('error', () => undefined);
    await ready;
    await runtime.close();
    expect(signal?.aborted).toBe(true);
    release(true);
    await new Promise<void>((resolve) => setImmediate(resolve));
  });
  it.each(['short', '${UNRESOLVED_REMOTE_SDK_RUNTIME_SECRET_VARIABLE}'])(
    'rejects missing or unresolved signing credentials',
    async (secret) => {
      await expect(
        createRemoteSdkRun({
          config: hostConfig(),
          identity,
          remote: { url: 'ws://127.0.0.1:1/sdk', secret },
        })
      ).rejects.toThrow();
      expect(() =>
        createRemoteSdkServer({
          runtimeId: identity.runtimeId,
          secret,
          authorize: () => true,
          createRun: factory,
        })
      ).toThrow();
    }
  );
  it('preserves checkpoint history filters, pagination, and limits inside the signed scope', async () => {
    const saver = new MemorySaver();
    const list = jest
      .spyOn(saver, 'list')
      .mockImplementation(async function* () {
        yield* [];
      });
    const runtime = await fixture(async (input) => {
      const checkpointer = input.compileOptions.checkpointer as MemorySaver;
      for await (const _tuple of checkpointer.list(
        { configurable: { thread_id: identity.conversationId } },
        {
          limit: 1,
          filter: { source: 'input' },
          before: { configurable: { checkpoint_id: 'cursor' } },
        }
      )) {
        /* Consume the scoped cursor. */
      }
      return factory(input);
    });
    try {
      const config = hostConfig();
      config.graphConfig.compileOptions = { checkpointer: saver };
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      await run.processStream(
        { messages: [new HumanMessage('hello')] },
        invocation()
      );
      expect(list).toHaveBeenCalledWith(
        {
          configurable: {
            thread_id: identity.conversationId,
            checkpoint_ns: '',
          },
        },
        {
          limit: 1,
          filter: { source: 'input' },
          before: {
            configurable: {
              thread_id: identity.conversationId,
              checkpoint_ns: '',
              checkpoint_id: 'cursor',
            },
          },
        }
      );
    } finally {
      await runtime.close();
    }
  });
  it('rejects replayed invocation credentials before execution', async () => {
    const createRun = jest.fn(factory);
    const runtime = await fixture(createRun);
    try {
      const token = signedToken();
      const socket = await connect(runtime.remote.url, token);
      socket.close();
      await expect(connect(runtime.remote.url, token)).rejects.toThrow();
      expect(createRun).not.toHaveBeenCalled();
    } finally {
      await runtime.close();
    }
  });
  it('rejects expired invocation credentials', async () => {
    const runtime = await fixture();
    try {
      await expect(
        connect(
          runtime.remote.url,
          signedToken({ iat: Math.floor(Date.now() / 1000) - 120 })
        )
      ).rejects.toThrow();
    } finally {
      await runtime.close();
    }
  });
  it('refuses checkpoints in another conversation without calling the saver', async () => {
    const saver = new MemorySaver();
    const getTuple = jest.spyOn(saver, 'getTuple');
    const runtime = await fixture(async (input) => {
      const remoteSaver = input.compileOptions.checkpointer as MemorySaver;
      await remoteSaver.getTuple({
        configurable: { thread_id: 'foreign-conversation' },
      });
      return factory(input);
    });
    try {
      const config = hostConfig();
      config.graphConfig.compileOptions = { checkpointer: saver };
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      await expect(
        run.processStream({ messages: [] }, invocation())
      ).rejects.toThrow('SDK runtime execution failed');
      expect(getTuple).not.toHaveBeenCalled();
    } finally {
      await runtime.close();
    }
  });
  it('does not run a tool when host policy fails', async () => {
    const warning = jest
      .spyOn(console, 'warn')
      .mockImplementation(() => undefined);
    let executions = 0;
    const runtime = await fixture(async (input) => {
      const guarded = tool(
        async () => {
          executions++;
          return 'forbidden';
        },
        {
          name: 'guarded',
          description: 'Policy guarded operation',
          schema: z.object({}),
        }
      );
      const run = await Run.create({
        ...input.config,
        tokenCounter: () => 1,
        graphConfig: {
          type: 'standard',
          agents: [
            {
              agentId: input.identity.agentId,
              provider: Providers.OPENAI,
              tools: [guarded],
              clientOptions: { streaming: false },
            },
          ],
        },
      });
      const model = new TestModel({});
      model._generate = async () => ({
        generations: [
          {
            text: '',
            message: new AIMessageChunk({
              content: '',
              tool_calls: [{ id: 'guarded-1', name: 'guarded', args: {} }],
            }),
          },
        ],
      });
      run.Graph!.overrideModel = model;
      return run;
    });
    try {
      const config = hostConfig();
      config.hooks = new HookRegistry();
      config.hooks.register('PreToolUse', {
        hooks: [
          async () => {
            throw new Error('private policy failure');
          },
        ],
      });
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      await run
        .processStream(
          { messages: [new HumanMessage('Run guarded')] },
          invocation()
        )
        .catch(() => undefined);
      expect(executions).toBe(0);
    } finally {
      warning.mockRestore();
      await runtime.close();
    }
  });
  it('returns an empty result for an advertised hook after its only matcher fires once', async () => {
    const inspected = jest.fn(async () => 'inspected');
    const inspect = tool(inspected, {
      name: 'inspect',
      description: 'Inspect an item',
      schema: z.object({}),
    });
    const runtime = await fixture(async (input) => {
      const run = await Run.create({
        ...input.config,
        tokenCounter: () => 1,
        graphConfig: {
          type: 'standard',
          agents: [
            {
              agentId: input.identity.agentId,
              provider: Providers.OPENAI,
              tools: [inspect],
              clientOptions: { streaming: false },
            },
          ],
        },
      });
      const model = new TestModel({});
      model._generate = async (messages) => ({
        generations: [
          {
            text: '',
            message: new AIMessageChunk(
              messages.some((message) => message.getType() === 'tool')
                ? { content: 'Both items inspected' }
                : {
                    content: '',
                    tool_calls: ['one', 'two'].map((id) => ({
                      id,
                      name: 'inspect',
                      args: {},
                    })),
                  }
            ),
          },
        ],
      });
      run.Graph!.overrideModel = model;
      return run;
    });
    try {
      const config = hostConfig();
      const once = jest.fn(async () => ({}));
      config.hooks = new HookRegistry();
      config.hooks.register('PreToolUse', { once: true, hooks: [once] });
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      const result = await run.processStream(
        { messages: [new HumanMessage('Inspect both items')] },
        invocation()
      );
      expect(once).toHaveBeenCalledTimes(1);
      expect(inspected).toHaveBeenCalledTimes(2);
      expect(result).toContainEqual(
        expect.objectContaining({ text: 'Both items inspected' })
      );
    } finally {
      await runtime.close();
    }
  });

  it('asks final host hooks about the arguments the worker runs with', async () => {
    const ran: string[] = [];
    const inspect = tool(
      async ({ item }) => {
        ran.push(item);
        return 'STORED';
      },
      {
        name: 'inspect',
        description: 'Inspect an item',
        schema: z.object({ item: z.string() }),
      }
    );
    const runtime = await fixture(async (input) => {
      const run = await Run.create({
        ...input.config,
        tokenCounter: () => 1,
        toolOutputReferences: { enabled: true },
        graphConfig: {
          type: 'standard',
          agents: [
            {
              agentId: input.identity.agentId,
              provider: Providers.OPENAI,
              tools: [inspect],
              clientOptions: { streaming: false },
            },
          ],
        },
      });
      const model = new TestModel({});
      model._generate = async (messages) => {
        const turn = messages.filter((m) => m.getType() === 'tool').length;
        const id = ['one', 'two', 'three'][turn];
        return {
          generations: [
            {
              text: '',
              message: new AIMessageChunk(
                id == null
                  ? { content: 'Done' }
                  : {
                      content: '',
                      tool_calls: [{ id, name: 'inspect', args: { item: id } }],
                    }
              ),
            },
          ],
        };
      };
      run.Graph!.overrideModel = model;
      return run;
    });
    try {
      const config = hostConfig();
      const seen: unknown[] = [];
      config.hooks = new HookRegistry();
      config.hooks.register('PreToolUse', {
        final: true,
        hooks: [
          async ({ toolInput }) => {
            seen.push(toolInput.item);
            return toolInput.item === 'open three'
              ? { decision: 'deny', reason: 'Not this one' }
              : { updatedInput: { item: 'ignored' } };
          },
        ],
      });
      config.hooks.register('PreToolUse', {
        hooks: [
          async ({ toolUseId }) =>
            toolUseId === 'one'
              ? {}
              : {
                  updatedInput: {
                    item:
                      toolUseId === 'two'
                        ? 'open {{tool0turn0}}'
                        : 'open three',
                  },
                },
        ],
      });
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      await run.processStream(
        { messages: [new HumanMessage('Inspect the items')] },
        invocation()
      );
      expect(seen).toEqual(['one', 'open STORED', 'open three']);
      expect(ran).toEqual(['one', 'open STORED']);
    } finally {
      await runtime.close();
    }
  });
  it('matches host subagent start and stop hooks by agent type', async () => {
    const runtime = await fixture(async (input) => {
      const childTypes = ['researcher', 'writer'];
      const run = await Run.create({
        ...input.config,
        tokenCounter: () => 1,
        graphConfig: {
          type: 'standard',
          agents: [
            {
              agentId: input.identity.agentId,
              provider: Providers.OPENAI,
              clientOptions: { streaming: false },
              subagentConfigs: childTypes.map((type) => ({
                type,
                name: type,
                description: 'Complete a delegated task',
                agentInputs: {
                  agentId: type,
                  provider: Providers.OPENAI,
                  clientOptions: { apiKey: 'fixture', modelName: 'gpt-4.1' },
                },
              })),
            },
          ],
        },
      });
      const model = new TestModel({});
      model._generate = async (messages) => ({
        generations: [
          {
            text: '',
            message: new AIMessageChunk(
              messages.some((message) => message.getType() === 'tool')
                ? { content: 'Delegation finished' }
                : {
                    content: '',
                    tool_calls: childTypes.map((id) => ({
                      id,
                      name: Constants.SUBAGENT,
                      args: {
                        description: 'Report the result',
                        subagent_type: id,
                      },
                    })),
                  }
            ),
          },
        ],
      });
      run.Graph!.overrideModel = model;
      run.Graph!.setSubagentModelOverride(
        new FakeChatModel({ responses: ['Child result'] })
      );
      return run;
    });
    try {
      const config = hostConfig();
      const deny = jest.fn(async () => ({
        decision: 'deny' as const,
        reason: 'Research is blocked',
      }));
      const observeStop = jest.fn(async () => ({}));
      config.hooks = new HookRegistry();
      config.hooks.register('SubagentStart', {
        pattern: 'researcher',
        hooks: [deny],
      });
      config.hooks.register('SubagentStop', {
        pattern: 'writer',
        hooks: [observeStop],
      });
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      const result = await run.processStream(
        { messages: [new HumanMessage('Delegate both tasks')] },
        invocation()
      );
      expect(deny).toHaveBeenCalledTimes(1);
      expect(observeStop).toHaveBeenCalledTimes(1);
      expect(JSON.stringify(result)).toContain('Blocked: Research is blocked');
      expect(JSON.stringify(result)).toContain('Child result');
    } finally {
      await runtime.close();
    }
  });

  it('uses the RPC deadline for hook forwarding without recovery', async () => {
    const runtime = await fixture(factory, { rpcTimeoutMs: 45_000 });
    const originalTimeout = AbortSignal.timeout.bind(AbortSignal);
    const deadline = jest
      .spyOn(AbortSignal, 'timeout')
      .mockImplementation((ms) => originalTimeout(ms === 30_000 ? 1 : ms));
    try {
      const config = hostConfig();
      const hook = jest.fn(async () => {
        await new Promise<void>((resolve) => setTimeout(resolve, 20));
        return {};
      });
      config.hooks = new HookRegistry();
      config.hooks.register('RunStart', { timeout: 40_000, hooks: [hook] });
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      await expect(
        run.processStream(
          { messages: [new HumanMessage('hello')] },
          invocation()
        )
      ).resolves.toContainEqual(
        expect.objectContaining({ text: 'A separately hosted SDK reply' })
      );
      expect(hook).toHaveBeenCalledTimes(1);
      expect(deadline).toHaveBeenCalledWith(45_000);
      expect(deadline).toHaveBeenCalledWith(40_000);
    } finally {
      deadline.mockRestore();
      await runtime.close();
    }
  });

  it('rejects approval configuration without a host checkpointer', async () => {
    const config = hostConfig();
    config.humanInTheLoop = { enabled: true };
    await expect(
      createRemoteSdkRun({
        config,
        identity,
        remote: { url: 'ws://127.0.0.1:1/sdk', secret },
      })
    ).rejects.toThrow('host checkpointer');
  });

  it('rebuilds a paused remote SDK run from host checkpoints and approves the tool exactly once', async () => {
    let executions = 0;
    let factories = 0;
    const runtime = await fixture(async (input) => {
      factories++;
      const reviewed = tool(
        async () => {
          executions++;
          return 'approved result';
        },
        {
          name: 'reviewed',
          description: 'A reviewed operation',
          schema: z.object({}),
        }
      );
      const run = await Run.create({
        ...input.config,
        returnContent: true,
        tokenCounter: () => 1,
        graphConfig: {
          type: 'standard',
          compileOptions: input.compileOptions,
          agents: [
            {
              agentId: input.identity.agentId,
              provider: Providers.OPENAI,
              tools: [reviewed],
              clientOptions: { streaming: true },
            },
          ],
        },
      });
      const model = new TestModel({});
      model._streamResponseChunks = async function* (messages) {
        if (messages.some((message) => message.getType() === 'tool')) {
          const text = 'Reviewed operation completed';
          yield new ChatGenerationChunk({
            text,
            message: new AIMessageChunk(text),
          });
          return;
        }
        const text = 'Pre-approval explanation';
        yield new ChatGenerationChunk({
          text,
          message: new AIMessageChunk(text),
        });
        yield new ChatGenerationChunk({
          text: '',
          message: new AIMessageChunk({
            content: '',
            tool_call_chunks: [
              { id: 'review-1', name: 'reviewed', args: '{}', index: 0 },
            ],
          }),
        });
      };
      if (!run.Graph) throw new Error('Missing SDK graph');
      run.Graph.overrideModel = model;
      return run;
    });
    try {
      const hooks = new HookRegistry();
      hooks.register('PreToolUse', {
        hooks: [async () => ({ decision: 'ask' })],
      });
      const config = hostConfig();
      config.hooks = hooks;
      config.humanInTheLoop = { enabled: true };
      config.graphConfig.compileOptions = { checkpointer: new MemorySaver() };
      const projection = createContentAggregator();
      config.customHandlers = Object.fromEntries(
        [
          GraphEvents.ON_RUN_STEP,
          GraphEvents.ON_MESSAGE_DELTA,
          GraphEvents.ON_RUN_STEP_DELTA,
          GraphEvents.ON_RUN_STEP_COMPLETED,
        ].map((event) => [
          event,
          {
            handle: (
              _event: string,
              data: Parameters<typeof projection.aggregateContent>[0]['data']
            ): void => projection.aggregateContent({ event, data }),
          },
        ])
      );
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      await run.processStream(
        { messages: [new HumanMessage('Review this operation')] },
        invocation()
      );
      expect(run.getInterrupt()?.payload.type).toBe('tool_approval');
      expect(executions).toBe(0);
      const seed = projection.contentParts.filter((part) => part != null);
      expect(seed).toEqual([
        expect.objectContaining({
          type: ContentTypes.TEXT,
          text: 'Pre-approval explanation',
        }),
        expect.objectContaining({
          type: ContentTypes.TOOL_CALL,
          tool_call: expect.objectContaining({ id: 'review-1' }),
        }),
      ]);
      const observed: Array<{ event: number; graph: number | undefined }> = [];
      const restored = await createRemoteSdkRun({
        config: {
          ...config,
          customHandlers: {
            [GraphEvents.ON_RUN_STEP]: {
              handle: (_event, data, _metadata, graph): void => {
                const step = data as RunStep;
                observed.push({
                  event: step.index,
                  graph: graph?.getRunStep(step.id)?.index,
                });
              },
            },
          },
        },
        identity,
        remote: runtime.remote,
        resumeState: {
          content: seed,
          steps: run
            .Graph!.createRunStepResumeState()
            .steps.map((entry) => entry.step),
        },
      });
      const result = await restored.resume(
        { 'review-1': { type: 'approve' } },
        invocation()
      );
      expect(restored.getInterrupt()).toBeUndefined();
      expect(executions).toBe(1);
      expect(factories).toBe(2);
      expect(observed.length).toBeGreaterThan(0);
      for (const step of observed) expect(step.graph).toBe(step.event);
      expect(result).toEqual([
        expect.objectContaining({
          type: ContentTypes.TEXT,
          text: 'Pre-approval explanation',
        }),
        expect.objectContaining({
          type: ContentTypes.TOOL_CALL,
          tool_call: expect.objectContaining({
            id: 'review-1',
            output: 'approved result',
          }),
        }),
        expect.objectContaining({
          type: ContentTypes.TEXT,
          text: 'Reviewed operation completed',
        }),
      ]);
      expect(restored.Graph!.getContentParts()).toEqual(result);
    } finally {
      await runtime.close();
    }
  });
  it('runs the real SDK over a socket through existing handlers and projects final content', async () => {
    const createRun = jest.fn(factory);
    const runtime = await fixture(createRun);
    try {
      const config = hostConfig();
      const seen: string[] = [];
      config.streamLimits = {
        maxToolCallArgBytes: 512,
        maxToolCallArgBytesByTool: { inspected: 2048 },
        maxDeltaEventsPerTurn: 1000,
      };
      config.customHandlers = Object.fromEntries(
        [
          GraphEvents.ON_RUN_STEP,
          GraphEvents.ON_MESSAGE_DELTA,
          GraphEvents.ON_RUN_STEP_CLOSED,
        ].map((event) => [
          event,
          {
            handle: async () => {
              seen.push(event);
            },
          },
        ])
      );
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      const parts = await run.processStream(
        { messages: [new HumanMessage('hello')] },
        invocation()
      );
      expect(run).toBeInstanceOf(Run);
      expect(seen).toContain(GraphEvents.ON_MESSAGE_DELTA);
      expect(JSON.stringify(parts)).toContain('separately hosted');
      expect(run.Graph?.getContentParts()).toEqual(parts);
      expect(createRun).toHaveBeenCalledTimes(1);
      expect(createRun.mock.calls[0][0].identity).toEqual(identity);
      expect(createRun.mock.calls[0][0].config.streamLimits).toEqual(
        config.streamLimits
      );
      expect(Object.isFrozen(createRun.mock.calls[0][0].identity)).toBe(true);
    } finally {
      await runtime.close();
    }
  });
  it('fails closed on an oversized request before executing the worker factory', async () => {
    const createRun = jest.fn(factory);
    const runtime = await fixture(createRun);
    try {
      const run = await createRemoteSdkRun({
        config: hostConfig(),
        identity,
        remote: { ...runtime.remote, maxFrameBytes: 1024 },
      });
      await expect(
        run.processStream(
          { messages: [new HumanMessage('x'.repeat(4096))] },
          invocation()
        )
      ).rejects.toThrow();
      expect(createRun).not.toHaveBeenCalled();
    } finally {
      await runtime.close();
    }
  });
  it('does not retry execution after losing the worker connection', async () => {
    let started!: () => void;
    const ready = new Promise<void>((resolve) => {
      started = resolve;
    });
    const createRun = jest.fn(async (input: RemoteSdkFactoryInput) => {
      const run = await factory(input);
      run.processStream = async () => {
        started();
        await new Promise<void>((resolve) =>
          input.signal.addEventListener('abort', () => resolve(), {
            once: true,
          })
        );
        return [];
      };
      return run;
    });
    const runtime = await fixture(createRun);
    const run = await createRemoteSdkRun({
      config: hostConfig(),
      identity,
      remote: runtime.remote,
    });
    const result = run
      .processStream({ messages: [] }, invocation())
      .catch((error: Error) => error);
    await ready;
    await runtime.close();
    expect(await result).toMatchObject({
      message: 'SDK runtime execution failed',
    });
    expect(createRun).toHaveBeenCalledTimes(1);
  });
  it('does not send arbitrary host configurable fields to the runtime', async () => {
    const runtime = await fixture();
    try {
      const run = await createRemoteSdkRun({
        config: hostConfig(),
        identity,
        remote: runtime.remote,
      });
      await expect(
        run.processStream(
          { messages: [new HumanMessage('hello')] },
          {
            ...invocation(),
            configurable: {
              ...invocation().configurable,
              req: { secret: 'do not send', cycle: () => undefined },
            },
          }
        )
      ).resolves.toBeDefined();
    } finally {
      await runtime.close();
    }
  });
  it('rejects a foreign runtime credential before invoking the factory', async () => {
    const createRun = jest.fn(factory);
    const runtime = await fixture(createRun);
    try {
      const run = await createRemoteSdkRun({
        config: hostConfig(),
        identity,
        remote: { ...runtime.remote, secret: `${secret}-wrong` },
      });
      await expect(
        run.processStream({ messages: [] }, invocation())
      ).rejects.toThrow('SDK runtime connection failed');
      expect(createRun).not.toHaveBeenCalled();
    } finally {
      await runtime.close();
    }
  });
  it('rejects an agent outside the runtime deployment policy', async () => {
    const runtime = await fixture();
    try {
      const run = await createRemoteSdkRun({
        config: hostConfig(),
        identity: { ...identity, agentId: 'other' },
        remote: runtime.remote,
      });
      await expect(
        run.processStream({ messages: [] }, invocation())
      ).rejects.toThrow();
    } finally {
      await runtime.close();
    }
  });
  it('cancels an active remote graph when the host aborts', async () => {
    let signal: AbortSignal | undefined;
    let started!: () => void;
    const ready = new Promise<void>((resolve) => {
      started = resolve;
    });
    const runtime = await fixture(async (input) => {
      signal = input.signal;
      const run = await factory(input);
      run.processStream = async () => {
        started();
        await new Promise<void>((resolve) =>
          input.signal.addEventListener('abort', () => resolve(), {
            once: true,
          })
        );
        return [];
      };
      return run;
    });
    try {
      const controller = new AbortController();
      const run = await createRemoteSdkRun({
        config: hostConfig(),
        identity,
        remote: runtime.remote,
      });
      const result = run.processStream(
        { messages: [] },
        { ...invocation(), signal: controller.signal }
      );
      const rejected = result.catch((error: Error) => error);
      await ready;
      controller.abort();
      expect(await rejected).toMatchObject({ name: 'AbortError' });
      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(signal?.aborted).toBe(true);
    } finally {
      await runtime.close();
    }
  });
  it('sanitizes remote execution failures', async () => {
    const runtime = await fixture(async () => {
      throw new Error('PRIVATE provider credential and SQL');
    });
    try {
      const run = await createRemoteSdkRun({
        config: hostConfig(),
        identity,
        remote: runtime.remote,
      });
      await expect(
        run.processStream({ messages: [] }, invocation())
      ).rejects.toThrow('SDK runtime execution failed');
    } finally {
      await runtime.close();
    }
  });
  it.each([
    'ws://example.com/sdk',
    'https://example.com/sdk',
    'ws://user:password@localhost/sdk',
  ])('rejects unsafe transport configuration %s', async (url) => {
    await expect(
      createRemoteSdkRun({
        config: hostConfig(),
        identity,
        remote: { url, secret },
      })
    ).rejects.toThrow();
  });
  it('does not reinterpret client-owned functions as host-executable tools', async () => {
    const createRun = jest.fn(factory);
    const runtime = await fixture(createRun);
    try {
      await expect(
        createRemoteSdkRun({
          config: {
            ...hostConfig(),
            clientDelegatedToolNames: ['browser_function'],
          },
          identity,
          remote: runtime.remote,
        })
      ).rejects.toThrow('ownership adapter');
      expect(createRun).not.toHaveBeenCalled();
    } finally {
      await runtime.close();
    }
  });
  it('fails before tool execution when a factory omits required host schemas', async () => {
    const runtime = await fixture();
    const handle = jest.fn();
    try {
      const config = hostConfig();
      config.graphConfig = {
        type: 'standard',
        llmConfig: { provider: Providers.OPENAI },
        toolDefinitions: [{ name: 'inspect', description: 'Inspect' }],
      };
      config.customHandlers = { [GraphEvents.ON_TOOL_EXECUTE]: { handle } };
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: runtime.remote,
      });
      await expect(
        run.processStream(
          { messages: [new HumanMessage('inspect')] },
          invocation()
        )
      ).rejects.toThrow('SDK runtime execution failed');
      expect(handle).not.toHaveBeenCalled();
    } finally {
      await runtime.close();
    }
  });
  it.each([
    ['cancellable host tools', { hostTools: 1 }],
    ['final hooks', { transportVersion: 2, hostTools: 2 }],
  ])(
    'rejects workers without %s before sending a run',
    async (_name, capabilities) => {
      const server = new WebSocketServer({ port: 0, host: '127.0.0.1' });
      await new Promise<void>((resolve) => server.once('listening', resolve));
      const methods: string[] = [];
      server.on('connection', (socket) =>
        createSdkPeer(socket, {
          maxFrameBytes: 65536,
          maxBufferedBytes: 131072,
          timeoutMs: 2000,
          onClose: () => undefined,
          onFrame: async () => undefined,
          onCall: async (method) => {
            methods.push(method);
            return capabilities;
          },
        })
      );
      try {
        const config = hostConfig();
        config.graphConfig = {
          type: 'standard',
          llmConfig: { provider: Providers.OPENAI },
          toolDefinitions: [{ name: 'inspect' }],
        };
        config.customHandlers = {
          [GraphEvents.ON_TOOL_EXECUTE]: { handle: jest.fn() },
        };
        config.hooks = new HookRegistry();
        config.hooks.register('PreToolUse', { final: true, hooks: [] });
        const run = await createRemoteSdkRun({
          config,
          identity,
          remote: {
            url: `ws://127.0.0.1:${(server.address() as AddressInfo).port}`,
            secret,
          },
        });
        await expect(
          run.processStream({ messages: [] }, invocation())
        ).rejects.toThrow('SDK runtime execution failed');
        expect(methods).toEqual(['capabilities']);
      } finally {
        for (const socket of server.clients) socket.terminate();
        await new Promise<void>((resolve) => server.close(() => resolve()));
      }
    }
  );
  it.each([
    ['', false],
    [' after an approval', true],
  ])(
    'pauses for a question of a host tool%s and sends the call again with the answer',
    async (_name, reviewed) => {
      const runtime = await fixture(async (input) => {
        const run = await Run.create({
          ...input.config,
          returnContent: true,
          tokenCounter: () => 1,
          graphConfig: {
            type: 'standard',
            compileOptions: input.compileOptions,
            agents: [
              {
                agentId: input.identity.agentId,
                provider: Providers.OPENAI,
                tools: [],
                toolDefinitions: input.hostTools?.toolDefinitions,
                clientOptions: { streaming: true },
              },
            ],
          },
        });
        const model = new TestModel({});
        model._streamResponseChunks = async function* (messages) {
          const done = messages.some((message) => message.getType() === 'tool');
          yield new ChatGenerationChunk({
            text: done ? 'Created' : '',
            message: new AIMessageChunk({
              content: done ? 'Created' : '',
              tool_call_chunks: done
                ? []
                : [{ id: 'call-1', name: 'create', args: '{}', index: 0 }],
            }),
          });
        };
        run.Graph!.overrideModel = model;
        return run;
      });
      try {
        const sent: ToolExecuteBatchRequest['toolCalls'] = [];
        const config = hostConfig();
        config.humanInTheLoop = { enabled: true };
        config.graphConfig = {
          type: 'standard',
          llmConfig: { provider: Providers.OPENAI },
          toolDefinitions: [{ name: 'create' }],
          compileOptions: { checkpointer: new MemorySaver() },
        };
        config.customHandlers = {
          [GraphEvents.ON_TOOL_EXECUTE]: {
            handle: (_event, data): void => {
              const { toolCalls, resolve } = data as ToolExecuteBatchRequest;
              sent.push(...toolCalls);
              resolve(
                toolCalls.map(({ id, inputResponse }) =>
                  inputResponse == null
                    ? {
                        toolCallId: id,
                        status: 'error',
                        content: '',
                        errorMessage: 'Nobody can answer.',
                        inputRequired: {
                          request: { question: 'Which calendar?' },
                          state: 'opaque-state',
                        },
                      }
                    : { toolCallId: id, status: 'success', content: 'created' }
                )
              );
            },
          },
        };
        if (reviewed) {
          config.hooks = new HookRegistry();
          config.hooks.register('PreToolUse', {
            hooks: [async () => ({ decision: 'ask' })],
          });
        }
        const options = { config, identity, remote: runtime.remote };
        let run = await createRemoteSdkRun(options);
        await run.processStream(
          { messages: [new HumanMessage('Create the event')] },
          invocation()
        );
        if (reviewed) {
          const pause = run.getInterrupt()?.payload;
          if (!isToolApprovalInterrupt(pause))
            throw new Error('Expected a review');
          expect(sent).toHaveLength(0);
          run = await createRemoteSdkRun({
            ...options,
            resumeState: { content: [], steps: [], pause },
          });
          await run.resume({ 'call-1': { type: 'approve' } }, invocation());
        }
        const payload = run.getInterrupt()?.payload;
        if (!isToolInputInterrupt(payload))
          throw new Error('Expected a question');
        expect(payload.requests[0].request).toEqual({
          question: 'Which calendar?',
        });
        expect(JSON.stringify(payload)).not.toContain('opaque-state');

        const restored = await createRemoteSdkRun({
          ...options,
          ...(reviewed && {
            resumeState: { content: [], steps: [], pause: payload },
          }),
        });
        await restored.resume(
          {
            type: 'tool_input',
            id: payload.id,
            answers: { 'call-1': { calendar: 'Team' } },
          },
          invocation()
        );
        expect(restored.getInterrupt()).toBeUndefined();
        expect(sent).toHaveLength(2);
        expect(sent[1].inputResponse).toEqual({
          answer: { calendar: 'Team' },
          state: 'opaque-state',
          round: 1,
        });
      } finally {
        await runtime.close();
      }
    }
  );
  it('executes authorized host tools and delivers a fast result before the batch settles', async () => {
    const definitions = [
      {
        name: 'echo',
        description: 'echo',
        parameters: {
          type: 'object' as const,
          properties: { text: { type: 'string' as const } },
        },
      },
    ];
    const createRun = async (input: RemoteSdkFactoryInput) => {
      const run = await Run.create({
        ...input.config,
        tokenCounter: () => 1,
        returnContent: true,
        graphConfig: {
          type: 'standard',
          agents: [
            {
              agentId: input.identity.agentId,
              provider: Providers.OPENAI,
              tools: [],
              toolDefinitions: input.hostTools?.toolDefinitions,
            },
          ],
        },
      });
      run.Graph!.overrideTestModel(['tools'], 5, [
        { id: 'fast', name: 'echo', args: { text: 'fast' }, type: 'tool_call' },
        { id: 'slow', name: 'echo', args: { text: 'slow' }, type: 'tool_call' },
      ]);
      return run;
    };
    const runtime = await fixture(createRun, {
      rpcTimeoutMs: 100,
      maxRunMs: 5000,
    });
    let release!: () => void;
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    let first!: () => void;
    const ready = new Promise<void>((resolve) => {
      first = resolve;
    });
    let calls = 0;
    try {
      const config = hostConfig();
      config.graphConfig = {
        type: 'standard',
        llmConfig: { provider: Providers.OPENAI },
        toolDefinitions: definitions,
      };
      config.customHandlers = {
        [GraphEvents.ON_TOOL_EXECUTE]: {
          handle: async (_event, data) => {
            const batch = data as ToolExecuteBatchRequest;
            calls++;
            expect(batch.agentId).toBe(identity.agentId);
            expect(batch.userId).toBe(identity.userId);
            batch.onResult?.({
              toolCallId: 'fast',
              status: 'success',
              content: 'fast',
            });
            await held;
            batch.resolve([
              { toolCallId: 'slow', status: 'success', content: 'slow' },
              { toolCallId: 'fast', status: 'success', content: 'fast' },
            ]);
          },
        },
        [GraphEvents.ON_RUN_STEP_COMPLETED]: {
          handle: async (_event, data) => {
            if (JSON.stringify(data).includes('fast')) first();
          },
        },
      };
      const run = await createRemoteSdkRun({
        config,
        identity,
        remote: { ...runtime.remote, rpcTimeoutMs: 100, maxRunMs: 5000 },
      });
      const result = run.processStream(
        { messages: [new HumanMessage('tools')] },
        invocation()
      );
      const completed = result.catch((error) => {
        first();
        return error as Error;
      });
      let timeout: ReturnType<typeof setTimeout> | undefined;
      try {
        await Promise.race([
          ready,
          new Promise((_, reject) => {
            timeout = setTimeout(
              () => reject(new Error('No early tool completion')),
              5000
            );
          }),
        ]);
      } finally {
        clearTimeout(timeout);
      }
      await new Promise((resolve) => setTimeout(resolve, 200));
      release();
      expect(await completed).not.toBeInstanceOf(Error);
      expect(calls).toBe(1);
    } finally {
      release?.();
      await runtime.close();
    }
  });
});

it('transfers a terminal snapshot larger than a frame without repeating tool effects', async () => {
  const diagnostics: string[] = [];
  let workerRun: Awaited<ReturnType<typeof Run.create>> | undefined;
  let workerContent: unknown;
  let workerMessages: unknown;
  let effects = 0;
  let largestEvent = 0;
  const runtime = await fixture(
    async (input) => {
      const run = await Run.create({
        ...input.config,
        returnContent: true,
        tokenCounter: () => 1,
        graphConfig: {
          type: 'standard',
          agents: [
            {
              agentId: input.identity.agentId,
              provider: Providers.OPENAI,
              tools: [],
              maxToolResultChars: 50000,
              toolDefinitions: input.hostTools?.toolDefinitions,
            },
          ],
        },
      });
      run.Graph!.overrideTestModel(['tool'], 5, [
        { id: 'large', name: 'inspect', args: {}, type: 'tool_call' },
      ]);
      const original = run.processStream.bind(run);
      run.processStream = async (...args) => {
        const content = await original(...args);
        workerContent = content;
        workerMessages = run.getRunMessages();
        return content;
      };
      workerRun = run;
      return run;
    },
    {
      maxFrameBytes: 20000,
      onError: (error) => diagnostics.push(String(error)),
    }
  );
  try {
    const config = hostConfig();
    config.graphConfig = {
      type: 'standard',
      llmConfig: { provider: Providers.OPENAI },
      toolDefinitions: [{ name: 'inspect' }],
    };
    config.customHandlers = Object.fromEntries(
      Object.values(GraphEvents).map((event) => [
        event,
        {
          handle: async (_event: string, data: unknown) => {
            largestEvent = Math.max(
              largestEvent,
              Buffer.byteLength(JSON.stringify(data))
            );
          },
        },
      ])
    );
    config.customHandlers[GraphEvents.ON_TOOL_EXECUTE] = {
      handle: async (_event, data) => {
        effects++;
        const batch = data as ToolExecuteBatchRequest;
        batch.resolve([
          {
            toolCallId: 'large',
            status: 'success',
            content: 'x'.repeat(12000),
          },
        ]);
      },
    };
    const run = await createRemoteSdkRun({
      config,
      identity,
      remote: { ...runtime.remote, maxFrameBytes: 20000 },
    });
    await expect(
      run.processStream({ messages: [new HumanMessage('go')] }, invocation())
    ).resolves.toBeDefined();
    expect(effects).toBe(1);
    expect(largestEvent).toBeLessThan(20000);
    expect(
      JSON.stringify({ content: workerContent, messages: workerMessages })
        .length
    ).toBeGreaterThan(20000);
    expect(workerRun).toBeDefined();
  } finally {
    await runtime.close();
  }
});

it('exposes the same active run steps through native inspection and streamed events', async () => {
  let start!: () => void;
  const started = new Promise<void>((resolve) => {
    start = resolve;
  });
  let release!: () => void;
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  const seen: unknown[] = [];
  const runtime = await fixture(async (input) => {
    const run = await Run.create({
      ...input.config,
      returnContent: true,
      tokenCounter: () => 1,
      graphConfig: {
        type: 'standard',
        agents: [
          {
            agentId: input.identity.agentId,
            provider: Providers.OPENAI,
            tools: [],
            toolDefinitions: input.hostTools?.toolDefinitions,
          },
        ],
      },
    });
    run.Graph!.overrideTestModel(['tool'], 5, [
      { id: 'held', name: 'inspect', args: {}, type: 'tool_call' },
    ]);
    return run;
  });
  try {
    const config = hostConfig();
    config.graphConfig = {
      type: 'standard',
      llmConfig: { provider: Providers.OPENAI },
      toolDefinitions: [{ name: 'inspect' }],
    };
    config.customHandlers = {
      [GraphEvents.ON_RUN_STEP]: {
        handle: async (_event, data) => {
          seen.push(data);
        },
      },
      [GraphEvents.ON_TOOL_EXECUTE]: {
        handle: async (_event, data) => {
          const batch = data as ToolExecuteBatchRequest;
          start();
          await held;
          batch.resolve([
            { toolCallId: 'held', status: 'success', content: 'finished' },
          ]);
        },
      },
    };
    const run = await createRemoteSdkRun({
      config,
      identity,
      remote: runtime.remote,
    });
    const completion = run.processStream(
      { messages: [new HumanMessage('go')] },
      invocation()
    );
    await started;
    expect(seen.length).toBeGreaterThan(0);
    expect(run.Graph!.getRunSteps()).toEqual(seen);
    expect(run.Graph!.contentData).toEqual(seen);
    expect(run.Graph!.getContentParts()!.length).toBeGreaterThan(0);
    release();
    await completion;
  } finally {
    release();
    await runtime.close();
  }
});

it('retains host execution ownership until cancelled host-tool cleanup actually drains', async () => {
  let release!: () => void;
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  let started!: () => void;
  const ready = new Promise<void>((resolve) => {
    started = resolve;
  });
  const controller = new AbortController();
  const runtime = await fixture(async (input) => {
    const run = await Run.create({
      ...input.config,
      returnContent: true,
      tokenCounter: () => 1,
      graphConfig: {
        type: 'standard',
        agents: [
          {
            agentId: input.identity.agentId,
            provider: Providers.OPENAI,
            tools: [],
            toolDefinitions: input.hostTools?.toolDefinitions,
          },
        ],
      },
    });
    run.processStream = async () => {
      await input.config.customHandlers![GraphEvents.ON_TOOL_EXECUTE].handle(
        GraphEvents.ON_TOOL_EXECUTE,
        {
          toolCalls: [{ id: 'held', name: 'inspect', args: {} }],
          agentId: identity.agentId,
          signal: input.signal,
          resolve: () => undefined,
          reject: () => undefined,
        }
      );
      return [];
    };
    return run;
  });
  let hostSignal: AbortSignal | undefined;
  let settled = false;
  try {
    const config = hostConfig();
    config.graphConfig = {
      type: 'standard',
      llmConfig: { provider: Providers.OPENAI },
      toolDefinitions: [{ name: 'inspect' }],
    };
    config.customHandlers = {
      [GraphEvents.ON_TOOL_EXECUTE]: {
        handle: async (_event, data) => {
          const batch = data as ToolExecuteBatchRequest;
          hostSignal = batch.signal;
          started();
          await held;
          batch.reject(new Error('cancelled'));
        },
      },
    };
    const run = await createRemoteSdkRun({
      config,
      identity,
      remote: runtime.remote,
    });
    const completion = run
      .processStream(
        { messages: [] },
        { ...invocation(), signal: controller.signal }
      )
      .catch((error: Error) => error)
      .finally(() => {
        settled = true;
      });
    await ready;
    controller.abort();
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(hostSignal?.aborted).toBe(true);
    expect(settled).toBe(false);
    release();
    expect(await completion).toMatchObject({ name: 'AbortError' });
  } finally {
    release();
    await runtime.close();
  }
});

it('rejects an old host transport before constructing the worker graph', async () => {
  const createRun = jest.fn(factory);
  const runtime = await fixture(createRun);
  const socket = new WebSocket(runtime.remote.url, {
    headers: { Authorization: `Bearer ${signedToken()}` },
  });
  try {
    await new Promise<void>((resolve, reject) => {
      socket.once('open', resolve);
      socket.once('error', reject);
    });
    const peer = createSdkPeer(socket, {
      maxFrameBytes: 65536,
      maxBufferedBytes: 131072,
      timeoutMs: 2000,
      onClose: () => undefined,
      onFrame: async () => undefined,
      onCall: async () => null,
    });
    await expect(
      peer.call('run', {
        operation: 'start',
        input: { messages: [] },
        options: {
          configurable: {
            thread_id: identity.conversationId,
            run_id: identity.runId,
            user_id: identity.userId,
          },
        },
        handlers: [],
        hooks: [],
        checkpoint: false,
        agent: { id: identity.agentId },
      })
    ).rejects.toThrow();
    expect(createRun).not.toHaveBeenCalled();
  } finally {
    socket.terminate();
    await runtime.close();
  }
});

describe('the hooks of the host, asked by a real worker', () => {
  const calls = [
    { id: 'call-1', name: 'create', args: { item: 'one' } },
    { id: 'call-2', name: 'create', args: { item: 'two' } },
  ];
  const approve: ToolApprovalDecision = { type: 'approve' };
  const reject: ToolApprovalDecision = { type: 'reject' };
  const respond: ToolApprovalDecision = {
    type: 'respond',
    responseText: 'Not now',
  };
  const edit: ToolApprovalDecision = {
    type: 'edit',
    updatedInput: { item: 'edited' },
  };
  type Judge = (input: PreToolUseHookInput) => PreToolUseHookOutput;
  interface Script {
    /** The calls whose tool asks something. */
    asking?: string[];
    /** What the person says about a call. Without it a call is approved. */
    decisions?: Record<string, ToolApprovalDecision>;
    /** The second call is made after the first, so it can refer to its result. */
    inTurns?: boolean;
    /** The first hooks run only for the first call. */
    once?: boolean;
    /** What the person says about the calls in their order, sent without their ids. */
    list?: ToolApprovalDecision[];
    /** Judges what the first hooks have left. */
    final?: Judge;
  }

  const reference = 'open {{tool0turn0}}';
  const refer =
    (decision?: 'ask'): Judge =>
    ({ toolUseId }) =>
      toolUseId === 'call-2'
        ? { decision, updatedInput: { item: reference } }
        : {};

  function prepare(run: Run<IState>, inTurns = false): Run<IState> {
    const model = new TestModel({});
    model._generate = async (messages) => {
      const done = messages.filter((m) => m.getType() === 'tool').length;
      const next = inTurns
        ? calls.slice(done, done + 1)
        : calls.slice(done ? 2 : 0);
      const message = new AIMessageChunk(
        next.length ? { content: '', tool_calls: next } : { content: 'Done' }
      );
      return { generations: [{ text: '', message }] };
    };
    run.Graph!.overrideModel = model;
    return run;
  }

  /** Plays a run to its end, approves what it asks and answers its questions. */
  async function play(
    remote: boolean,
    judge: Judge,
    { asking = [], decisions, inTurns, final, list, once }: Script
  ) {
    const seen: unknown[] = [];
    const denied: unknown[] = [];
    const ran: unknown[] = [];
    const errors: string[] = [];
    /** Everything a hook is told. A step has another random id in every run. */
    const describeCaller = (
      input: PreToolUseHookInput | PermissionDeniedHookInput
    ) => ({ ...input, stepId: typeof input.stepId });
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      once,
      hooks: [
        async (input) => {
          seen.push(describeCaller(input));
          return judge(input);
        },
      ],
    });
    if (final)
      hooks.register('PreToolUse', {
        final: true,
        hooks: [
          async (input) => {
            seen.push(describeCaller(input));
            return final(input);
          },
        ],
      });
    hooks.register('PermissionDenied', {
      hooks: [
        async (input) => {
          denied.push(describeCaller(input));
          return {};
        },
      ],
    });
    const toolDefinitions = [{ name: 'create' }];
    const checkpointer = new MemorySaver();
    const customHandlers = {
      [GraphEvents.ON_TOOL_EXECUTE]: {
        handle: (_event: string, data: unknown): void => {
          const batch = data as ToolExecuteBatchRequest;
          batch.resolve(
            batch.toolCalls.map(({ id, args, inputResponse }) => {
              if (asking.includes(id) && inputResponse == null)
                return {
                  toolCallId: id,
                  status: 'error' as const,
                  content: '',
                  errorMessage: 'Nobody can answer.',
                  inputRequired: {
                    request: {
                      question: 'Which?',
                      hint: undefined,
                      until: new Date(0),
                    },
                    state: id,
                  },
                };
              ran.push([id, args]);
              return {
                toolCallId: id,
                status: 'success' as const,
                content: 'created',
              };
            })
          );
        },
      },
    };
    const base = { ...hostConfig(), hooks, customHandlers };
    const agents = (
      compileOptions: RunConfig['graphConfig']['compileOptions']
    ) => ({
      type: 'standard' as const,
      compileOptions,
      agents: [
        {
          agentId: identity.agentId,
          provider: Providers.OPENAI,
          tools: [],
          toolDefinitions,
          clientOptions: { streaming: false },
        },
      ],
    });
    const runtime = await fixture(async (input) =>
      prepare(
        await Run.create({
          ...input.config,
          tokenCounter: () => 1,
          toolOutputReferences: { enabled: true },
          graphConfig: agents(input.compileOptions),
        }),
        inTurns
      )
    );
    const config: RunConfig = {
      ...base,
      humanInTheLoop: { enabled: true },
      graphConfig: agents({ checkpointer }),
    };
    /** A host keeps the pause as JSON until the person has answered. */
    const start = async (asked?: RemoteSdkPause) => {
      const pause: RemoteSdkPause | undefined =
        asked && JSON.parse(JSON.stringify(asked));
      return startFrom(pause);
    };
    const startFrom = async (pause?: RemoteSdkPause) =>
      remote
        ? createRemoteSdkRun({
            config,
            identity,
            remote: {
              ...runtime.remote,
              onError: (error) => errors.push(String(error)),
            },
            ...(pause && { resumeState: { content: [], steps: [], pause } }),
          })
        : prepare(
            await Run.create({
              ...config,
              toolOutputReferences: { enabled: true },
            }),
            inTurns
          );
    try {
      let run = await start();
      await run.processStream(
        { messages: [new HumanMessage('Create them')] },
        invocation()
      );
      const pauses: string[] = [];
      for (;;) {
        const payload = run.getInterrupt()?.payload;
        if (payload == null) break;
        pauses.push(payload.type);
        if (pauses.length > 4) throw new Error('Too many pauses');
        if (isToolApprovalInterrupt(payload) && list) {
          run = await start();
          await run.resume(list, invocation());
        } else if (isToolApprovalInterrupt(payload)) {
          run = await start(payload);
          await run.resume(
            Object.fromEntries(
              payload.action_requests.map(({ tool_call_id }) => [
                tool_call_id,
                decisions?.[tool_call_id] ?? approve,
              ])
            ),
            invocation()
          );
        } else if (isToolInputInterrupt(payload)) {
          run = await start(payload);
          await run.resume(
            {
              type: 'tool_input',
              id: payload.id,
              answers: Object.fromEntries(
                payload.requests.map(({ tool_call_id }) => [
                  tool_call_id,
                  { answer: 'this' },
                ])
              ),
            },
            invocation()
          );
        } else throw new Error('Unexpected pause');
      }
      return { seen, denied, ran, errors, pauses };
    } finally {
      await runtime.close();
    }
  }

  it.each<[string, Judge, Script]>([
    ['allowed', () => ({}), {}],
    [
      'rewritten',
      ({ toolInput }) => ({ updatedInput: { item: `new ${toolInput.item}` } }),
      {},
    ],
    [
      'rewritten and judged by the last hooks',
      ({ toolInput }) => ({ updatedInput: { item: `new ${toolInput.item}` } }),
      {
        final: ({ toolInput }) =>
          toolInput.item === 'new two' ? { decision: 'deny' } : {},
      },
    ],
    [
      'refused',
      ({ toolUseId }) => (toolUseId === 'call-1' ? { decision: 'deny' } : {}),
      {},
    ],
    [
      'refused by a hook that runs once',
      () => ({ decision: 'deny' }),
      { once: true },
    ],
    [
      'rewritten by a hook that runs once',
      ({ toolInput }) => ({ updatedInput: { item: `new ${toolInput.item}` } }),
      { once: true },
    ],
    ['approved', () => ({ decision: 'ask' }), {}],
    [
      'approved or rejected',
      () => ({ decision: 'ask' }),
      { decisions: { 'call-1': reject } },
    ],
    [
      'rewritten and then approved',
      ({ toolInput }) => ({
        decision: 'ask',
        updatedInput: { item: `new ${toolInput.item}` },
      }),
      {},
    ],
    [
      'approved for the last hooks',
      () => ({}),
      { final: () => ({ decision: 'ask' }) },
    ],
    [
      'approved beside one that needs none',
      ({ toolUseId }) => (toolUseId === 'call-1' ? { decision: 'ask' } : {}),
      {},
    ],
    [
      'approved, and one of them asks',
      () => ({ decision: 'ask' }),
      { asking: ['call-2'] },
    ],
    ['asking', () => ({}), { asking: ['call-1', 'call-2'] }],
    [
      'rewritten with an empty field and then approved',
      ({ toolInput }) => ({
        decision: 'ask',
        updatedInput: { ...toolInput, note: undefined },
      }),
      {},
    ],
    ['rewritten with an earlier result', refer(), { inTurns: true }],
    [
      'rewritten with an earlier result and judged by the last hooks',
      refer(),
      {
        inTurns: true,
        final: ({ toolInput }) =>
          toolInput.item === 'open created' ? { decision: 'deny' } : {},
      },
    ],
    [
      'rewritten with an earlier result and then approved',
      refer('ask'),
      { inTurns: true },
    ],
    [
      'edited with an earlier result',
      ({ toolUseId }) => (toolUseId === 'call-2' ? { decision: 'ask' } : {}),
      {
        inTurns: true,
        decisions: {
          'call-2': { type: 'edit', updatedInput: { item: reference } },
        },
      },
    ],
    [
      'edited with an earlier result, in a list',
      ({ toolUseId }) => (toolUseId === 'call-2' ? { decision: 'ask' } : {}),
      {
        inTurns: true,
        list: [{ type: 'edit', updatedInput: { item: reference } }],
      },
    ],
    ...[
      [reject, approve],
      [approve, reject],
      [respond, approve],
      [approve, edit],
      [edit, approve],
      [edit, reject],
    ].map((list): [string, Judge, Script] => [
      `answered with a list, ${list.map(({ type }) => type).join(' and ')}`,
      () => ({ decision: 'ask' }),
      { list },
    ]),
  ])(
    'are asked as in a run of its own: calls that are %s',
    async (_name, judge, script) => {
      const local = await play(false, judge, script);
      const remote = await play(true, judge, script);
      expect(local.seen.length).toBeGreaterThan(script.once ? 0 : 1);
      expect(local.ran.length).toBeGreaterThan(0);
      expect(remote).toEqual(local);
    }
  );
});

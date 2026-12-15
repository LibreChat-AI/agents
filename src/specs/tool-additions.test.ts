import { createServer } from 'node:http';
import { MemorySaver } from '@langchain/langgraph';
import { HumanMessage } from '@langchain/core/messages';
import type { AddressInfo } from 'node:net';
import type { Server } from 'node:http';
import type * as t from '@/types';
import { Constants, GraphEvents, Providers } from '@/common';
import { HookRegistry } from '@/hooks';
import { Run } from '@/run';

type WireTool = {
  name: string;
  cache_control?: { type: string };
  input_schema?: t.JsonSchemaType;
};
type WireRequest = { agent: string; tools: WireTool[]; raw: string };
type Call = { name: string; args?: Record<string, unknown> };

/** An Anthropic Messages endpoint that plays a scripted reply per agent and records each request. */
class ScriptedProvider {
  readonly requests: WireRequest[] = [];
  private calls = 0;
  private server?: Server;
  baseURL = '';

  constructor(private readonly script: Record<string, (Call[] | string)[]>) {}

  async start(): Promise<void> {
    this.server = createServer((request, response) => {
      const chunks: Buffer[] = [];
      request.on('data', (chunk: Buffer) => chunks.push(chunk));
      request.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          system: unknown;
          tools?: WireTool[];
        };
        const agent =
          /agent:(\w+)/.exec(JSON.stringify(body.system))?.[1] ?? 'unknown';
        this.requests.push({
          agent,
          tools: body.tools ?? [],
          raw: JSON.stringify(body.tools ?? []),
        });
        const reply = this.script[agent].shift() ?? 'Done.';
        response.writeHead(200, { 'content-type': 'text/event-stream' });
        response.end(this.stream(reply));
      });
    });
    await new Promise<void>((resolve) =>
      this.server!.listen(0, '127.0.0.1', resolve)
    );
    const { port } = this.server.address() as AddressInfo;
    this.baseURL = `http://127.0.0.1:${port}`;
  }

  async stop(): Promise<void> {
    this.server?.closeAllConnections();
    await new Promise((resolve) => this.server?.close(resolve));
  }

  /** The tool names of each request an agent sent, in order. */
  toolNames(agent: string): string[][] {
    return this.requests
      .filter((request) => request.agent === agent)
      .map(({ tools }) => tools.map(({ name }) => name));
  }

  private stream(reply: Call[] | string): string {
    const blocks =
      typeof reply === 'string'
        ? [
          {
            start: { type: 'text', text: '' },
            delta: { type: 'text_delta', text: reply },
          },
        ]
        : reply.map(({ name, args }) => ({
          start: {
            type: 'tool_use',
            id: `toolu_${this.calls++}`,
            name,
            input: {},
          },
          delta: {
            type: 'input_json_delta',
            partial_json: JSON.stringify(args ?? {}),
          },
        }));
    const events: ({ type: string } & Record<string, unknown>)[] = [
      {
        type: 'message_start',
        message: {
          id: `msg_${this.requests.length}`,
          type: 'message',
          role: 'assistant',
          content: [],
          model: 'claude-sonnet-5-5',
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: 10, output_tokens: 1 },
        },
      },
      ...blocks.flatMap(({ start, delta }, index) => [
        { type: 'content_block_start', index, content_block: start },
        { type: 'content_block_delta', index, delta },
        { type: 'content_block_stop', index },
      ]),
      {
        type: 'message_delta',
        delta: {
          stop_reason: typeof reply === 'string' ? 'end_turn' : 'tool_use',
          stop_sequence: null,
        },
        usage: { output_tokens: 5 },
      },
      { type: 'message_stop' },
    ];
    return events
      .map(
        (event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`
      )
      .join('');
  }
}

type HostResult = Partial<t.ToolExecuteResult>;

/** A host that answers each tool by name and records every batch it is sent. */
function createHost(results: Record<string, HostResult>): {
  batches: t.ToolExecuteBatchRequest[];
  handlers: Record<string, t.EventHandler>;
} {
  const batches: t.ToolExecuteBatchRequest[] = [];
  return {
    batches,
    handlers: {
      [GraphEvents.ON_TOOL_EXECUTE]: {
        handle: (_event, data): void => {
          const batch = data as t.ToolExecuteBatchRequest;
          batches.push(batch);
          batch.resolve(
            batch.toolCalls.map(({ id, name }) => ({
              toolCallId: id,
              status: 'success',
              content: `${name} ok`,
              ...results[name],
            }))
          );
        },
      },
    },
  };
}

const define = (name: string, overrides: Partial<t.LCTool> = {}): t.LCTool => ({
  name,
  description: `Runs ${name}.`,
  parameters: {
    type: 'object',
    properties: { count: { type: 'number' } },
  },
  ...overrides,
});

describe('tool additions', () => {
  let provider: ScriptedProvider;

  const start = async (
    script: Record<string, (Call[] | string)[]>
  ): Promise<void> => {
    provider = new ScriptedProvider(script);
    await provider.start();
  };

  const agent = (
    agentId: string,
    toolDefinitions: t.LCTool[],
    subagentConfigs?: t.SubagentConfig[],
    promptCache = true
  ): t.AgentInputs => ({
    agentId,
    provider: Providers.ANTHROPIC,
    clientOptions: {
      model: 'claude-sonnet-5-5',
      apiKey: 'unused',
      anthropicApiUrl: provider.baseURL,
      streaming: true,
      promptCache,
      maxRetries: 0,
    },
    instructions: `agent:${agentId}`,
    maxContextTokens: 100_000,
    toolDefinitions,
    subagentConfigs,
  });

  const config = (thread = 'thread') => ({
    version: 'v2' as const,
    configurable: { thread_id: thread },
  });
  const ask = (text = 'Go.') => ({ messages: [new HumanMessage(text)] });

  afterEach(() => provider.stop());

  it('offers an added tool at the next model call and runs it through the host', async () => {
    await start({
      main: [[{ name: 'unlock' }], [{ name: 'extra', args: { count: '2' } }]],
    });
    const host = createHost({ unlock: { toolAdditions: [define('extra')] } });
    const run = await Run.create<t.IState>({
      runId: 'next-call',
      graphConfig: {
        type: 'standard',
        agents: [agent('main', [define('unlock'), define('other')])],
      },
      customHandlers: host.handlers,
      returnContent: true,
      skipCleanup: true,
    });
    await run.processStream(ask(), config());

    expect(provider.toolNames('main')).toEqual([
      ['unlock', 'other'],
      ['unlock', 'other', 'extra'],
      ['unlock', 'other', 'extra'],
    ]);
    const [, call] = host.batches;
    /** The added schema is used to repair arguments, as a configured one is. */
    expect(call.toolCalls).toMatchObject([
      { name: 'extra', args: { count: 2 } },
    ]);
    expect(call.callerCapabilityProjection?.directToolNames).toEqual([
      'unlock',
      'other',
      'extra',
    ]);
  });

  it.each([
    { promptCache: true, marked: ['lc_transfer_to_peer'] },
    { promptCache: false, marked: [] },
  ])(
    'keeps the list the provider already saw as an exact prefix (cache markers: $promptCache)',
    async ({ promptCache, marked }) => {
      await start({ main: [[{ name: 'unlock' }]] });
      const host = createHost({
        unlock: { toolAdditions: [define('zeta'), define('alpha')] },
      });
      const run = await Run.create<t.IState>({
        runId: 'prefix',
        graphConfig: {
          type: 'multi-agent',
          agents: [
            agent('main', [define('unlock')], undefined, promptCache),
            agent('peer', [define('unlock')]),
          ],
          edges: [{ from: 'main', to: 'peer', edgeType: 'handoff' }],
        },
        customHandlers: host.handlers,
        skipCleanup: true,
      });
      await run.processStream(ask(), config());

      const [before, after] = provider.requests;
      expect(before.tools.map(({ name }) => name)).toEqual([
        'unlock',
        'lc_transfer_to_peer',
      ]);
      /** Added tools go after the handoff tool too, in the order they were returned. */
      expect(after.tools.map(({ name }) => name)).toEqual([
        'unlock',
        'lc_transfer_to_peer',
        'zeta',
        'alpha',
      ]);
      expect(after.raw.startsWith(before.raw.slice(0, -1))).toBe(true);
      expect(
        after.tools
          .filter((tool) => tool.cache_control != null)
          .map(({ name }) => name)
      ).toEqual(marked);
    }
  );

  it('skips names already in use and adds a tool returned twice once', async () => {
    await start({ main: [[{ name: 'unlock' }, { name: 'other' }]] });
    const host = createHost({
      unlock: {
        toolAdditions: [
          define('other', { description: 'Replaced.' }),
          define('extra'),
        ],
      },
      other: { toolAdditions: [define('extra', { description: 'Second.' })] },
    });
    const run = await Run.create<t.IState>({
      runId: 'names',
      graphConfig: {
        type: 'standard',
        agents: [agent('main', [define('unlock'), define('other')])],
      },
      customHandlers: host.handlers,
      skipCleanup: true,
    });
    await run.processStream(ask(), config());

    expect(provider.toolNames('main')[1]).toEqual(['unlock', 'other', 'extra']);
    expect(provider.requests[1].raw).not.toContain('Replaced.');
    expect(provider.requests[1].raw).not.toContain('Second.');
  });

  it('adds nothing for a call that failed', async () => {
    await start({ main: [[{ name: 'unlock' }]] });
    const host = createHost({
      unlock: {
        status: 'error',
        errorMessage: 'Refused.',
        toolAdditions: [define('extra')],
      },
    });
    const run = await Run.create<t.IState>({
      runId: 'failed',
      graphConfig: {
        type: 'standard',
        agents: [agent('main', [define('unlock')])],
      },
      customHandlers: host.handlers,
      skipCleanup: true,
    });
    await run.processStream(ask(), config());

    expect(provider.toolNames('main')).toEqual([['unlock'], ['unlock']]);
    expect(provider.requests[1].raw).toBe(provider.requests[0].raw);
  });

  it('hides a deferred addition until tool search finds it', async () => {
    await start({
      main: [
        [{ name: 'unlock' }],
        [{ name: Constants.TOOL_SEARCH }],
        [{ name: 'deferred' }],
      ],
    });
    const host = createHost({
      unlock: {
        toolAdditions: [
          define('deferred', { defer_loading: true }),
          define('scripted', { allowed_callers: ['code_execution'] }),
        ],
      },
      [Constants.TOOL_SEARCH]: {
        artifact: { tool_references: [{ tool_name: 'deferred' }] },
      },
    });
    const run = await Run.create<t.IState>({
      runId: 'deferred',
      graphConfig: {
        type: 'standard',
        agents: [
          agent('main', [define('unlock'), define(Constants.TOOL_SEARCH)]),
        ],
      },
      customHandlers: host.handlers,
      skipCleanup: true,
    });
    await run.processStream(ask(), config());

    expect(provider.toolNames('main')).toEqual([
      ['unlock', Constants.TOOL_SEARCH],
      ['unlock', Constants.TOOL_SEARCH],
      ['unlock', Constants.TOOL_SEARCH, 'deferred'],
      ['unlock', Constants.TOOL_SEARCH, 'deferred'],
    ]);
    expect(
      host.batches[1].callerCapabilityProjection?.codeExecutionToolNames
    ).toEqual(['scripted']);
    expect(run.getDiscoveredTools('main')).toEqual(['deferred']);
  });

  it('gives a handoff target its own list and keeps the additions for the return', async () => {
    await start({
      main: [[{ name: 'unlock' }], [{ name: 'lc_transfer_to_peer' }]],
      peer: [[{ name: 'lc_transfer_to_main' }]],
    });
    const host = createHost({ unlock: { toolAdditions: [define('extra')] } });
    const run = await Run.create<t.IState>({
      runId: 'handoff',
      graphConfig: {
        type: 'multi-agent',
        agents: [
          agent('main', [define('unlock')]),
          agent('peer', [define('lookup')]),
        ],
        edges: [
          { from: 'main', to: 'peer', edgeType: 'handoff' },
          { from: 'peer', to: 'main', edgeType: 'handoff' },
        ],
      },
      customHandlers: host.handlers,
      skipCleanup: true,
    });
    await run.processStream(ask(), config());

    expect(provider.requests.map((request) => request.agent)).toEqual([
      'main',
      'main',
      'peer',
      'main',
    ]);
    expect(provider.toolNames('peer')).toEqual([
      ['lookup', 'lc_transfer_to_main'],
    ]);
    expect(provider.toolNames('main')[2]).toEqual([
      'unlock',
      'lc_transfer_to_peer',
      'extra',
    ]);
  });

  it.each(['parent', 'child'] as const)(
    'keeps additions made by the %s out of the other side of a subagent call',
    async (side) => {
      const delegate: Call[] = [
        {
          name: Constants.SUBAGENT,
          args: { description: 'Help.', subagent_type: 'helper' },
        },
      ];
      const unlock: Call[] = [{ name: 'unlock' }];
      await start(
        side === 'parent'
          ? { main: [unlock, delegate] }
          : { main: [delegate], helper: [unlock] }
      );
      const host = createHost({ unlock: { toolAdditions: [define('extra')] } });
      const self = side === 'parent';
      const run = await Run.create<t.IState>({
        runId: `subagent-${side}`,
        graphConfig: {
          type: 'standard',
          agents: [
            agent(
              'main',
              [define('unlock')],
              [
                {
                  type: 'helper',
                  name: 'Helper',
                  description: 'Helps.',
                  ...(self
                    ? { self: true }
                    : { agentInputs: agent('helper', [define('unlock')]) }),
                },
              ]
            ),
          ],
        },
        customHandlers: host.handlers,
        skipCleanup: true,
      });
      await run.processStream(ask(), config());

      const lists = provider.requests.map(({ tools }) =>
        tools.map(({ name }) => name)
      );
      const parent = ['unlock', Constants.SUBAGENT];
      expect(lists).toEqual(
        self
          ? [parent, [...parent, 'extra'], ['unlock'], [...parent, 'extra']]
          : [parent, ['unlock'], ['unlock', 'extra'], parent]
      );
    }
  );

  it('starts the next run from the configured tools', async () => {
    await start({ main: [[{ name: 'unlock' }], 'First.', 'Second.'] });
    const host = createHost({ unlock: { toolAdditions: [define('extra')] } });
    const run = await Run.create<t.IState>({
      runId: 'next-run',
      graphConfig: {
        type: 'standard',
        agents: [agent('main', [define('unlock')])],
      },
      customHandlers: host.handlers,
      skipCleanup: true,
    });
    await run.processStream(ask(), config());
    await run.processStream(ask('Again.'), config());

    expect(provider.toolNames('main')).toEqual([
      ['unlock'],
      ['unlock', 'extra'],
      ['unlock'],
    ]);
  });

  it('ignores what a batch returns after its run was stopped and another began', async () => {
    await start({
      main: [[{ name: 'unlock' }], [{ name: 'unlock' }], 'Done.'],
    });
    const stop = new AbortController();
    const batches: t.ToolExecuteBatchRequest[] = [];
    const answer = (
      { toolCalls, resolve }: t.ToolExecuteBatchRequest,
      extra: HostResult = {}
    ): void =>
      resolve(
        toolCalls.map(({ id }) => ({
          toolCallId: id,
          status: 'success' as const,
          content: 'ok',
          ...extra,
        }))
      );
    const run = await Run.create<t.IState>({
      runId: 'late-answer',
      graphConfig: {
        type: 'standard',
        agents: [agent('main', [define('unlock')])],
      },
      customHandlers: {
        [GraphEvents.ON_TOOL_EXECUTE]: {
          handle: async (_event, data): Promise<void> => {
            const batch = data as t.ToolExecuteBatchRequest;
            batches.push(batch);
            if (batches.length === 1) {
              stop.abort();
              return;
            }
            answer(batches[0], { toolAdditions: [define('extra')] });
            await new Promise((resolve) => setTimeout(resolve, 50));
            answer(batch);
          },
        },
      },
      skipCleanup: true,
    });
    await expect(
      run.processStream(ask(), { ...config(), signal: stop.signal })
    ).rejects.toThrow();
    await run.processStream(ask('Again.'), config());

    expect(batches).toHaveLength(2);
    expect(provider.toolNames('main')).toEqual([
      ['unlock'],
      ['unlock'],
      ['unlock'],
    ]);
  });

  it.each([
    { rebuilt: false, resumed: ['unlock', 'extra'] },
    { rebuilt: true, resumed: ['unlock'] },
  ])(
    'after a pause, offers what the resuming run holds (rebuilt: $rebuilt)',
    async ({ rebuilt, resumed }) => {
      await start({ main: [[{ name: 'unlock' }], [{ name: 'extra' }]] });
      const host = createHost({ unlock: { toolAdditions: [define('extra')] } });
      const checkpointer = new MemorySaver();
      const create = (): Promise<Run<t.IState>> => {
        const hooks = new HookRegistry();
        hooks.register('PreToolUse', {
          pattern: '^extra$',
          hooks: [async () => ({ decision: 'ask' as const })],
        });
        return Run.create<t.IState>({
          runId: 'resume',
          graphConfig: {
            type: 'standard',
            agents: [agent('main', [define('unlock')])],
            compileOptions: { checkpointer },
          },
          hooks,
          humanInTheLoop: { enabled: true },
          customHandlers: host.handlers,
          skipCleanup: true,
        });
      };
      const paused = await create();
      await paused.processStream(ask(), config());
      expect(paused.getInterrupt()?.payload.type).toBe('tool_approval');

      const run = rebuilt ? await create() : paused;
      await run.resume([{ type: 'approve' }], config());

      /** The approved call still reaches the host; only the offered list differs. */
      expect(host.batches.at(-1)?.toolCalls).toMatchObject([{ name: 'extra' }]);
      expect(provider.toolNames('main')).toEqual([
        ['unlock'],
        ['unlock', 'extra'],
        resumed,
      ]);
    }
  );
});

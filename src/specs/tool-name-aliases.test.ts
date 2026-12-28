import {
  AIMessage,
  AIMessageChunk,
  HumanMessage,
} from '@langchain/core/messages';
import type { PreToolUseHookOutput } from '@/hooks';
import type * as t from '@/types';
import { createToolPolicyHook, HookRegistry } from '@/hooks';
import { Constants, GraphEvents, Providers } from '@/common';
import { initializeModel } from '@/llm/init';
import { Run } from '@/run';

const NAME = 'my_tool_mcp_srv';
const ALIAS = 'my_tool';
const OTHER = 'my_tool_mcp_other';
const SEARCH = 'search_mcp_srv';

type Delta = Record<string, unknown>;
type Endpoint = { bodies: string[]; options: t.OpenAIClientOptions };

/** One streamed fragment of a tool call. */
function part(
  index: number,
  id: string | undefined,
  name: string | undefined,
  args: string
): Delta {
  return {
    tool_calls: [
      { index, id, type: 'function', function: { name, arguments: args } },
    ],
  };
}

function callOf(name: string, args: Delta = {}, index = 0): Delta[] {
  return [
    part(index, `call_${name}_${index}`, name, ''),
    part(index, undefined, undefined, JSON.stringify(args)),
  ];
}

/** Answers each request with the next turn, then with text. */
function createEndpoint(...turns: Delta[][]): Endpoint {
  const bodies: string[] = [];
  const fetch = async (
    _url: unknown,
    init?: RequestInit
  ): Promise<Response> => {
    bodies.push(init?.body as string);
    const deltas = turns[bodies.length - 1] ?? [{ content: 'Done.' }];
    const frames = deltas.map((delta) => ({
      id: `chatcmpl_${bodies.length}`,
      object: 'chat.completion.chunk',
      model: 'gpt-5-mini',
      choices: [
        {
          index: 0,
          delta: { role: 'assistant', ...delta },
          finish_reason: null,
        },
      ],
    }));
    return new Response(
      frames.map((frame) => `data: ${JSON.stringify(frame)}\n\n`).join(''),
      { headers: { 'content-type': 'text/event-stream' } }
    );
  };
  return {
    bodies,
    options: {
      apiKey: 'offline',
      model: 'gpt-5-mini',
      maxRetries: 0,
      _lc_stream_delay: 0,
      configuration: { baseURL: 'https://custom.example/v1', fetch },
    },
  };
}

function define(name: string, fields: Partial<t.LCTool> = {}): t.LCTool {
  return {
    name,
    description: 'Does something',
    parameters: { type: 'object', properties: {} },
    ...fields,
  };
}

type Observed = {
  executed: string[];
  steps: string[];
  messages: string;
};

async function runAgents(
  agents: t.AgentInputs[],
  config: { hooks?: HookRegistry; edges?: t.GraphEdge[] } = {}
): Promise<Observed> {
  const executed: string[] = [];
  const steps: string[] = [];
  const run = await Run.create<t.IState>({
    runId: 'tool-name-aliases',
    graphConfig:
      config.edges == null
        ? { type: 'standard', agents }
        : { type: 'multi-agent', agents, edges: config.edges },
    returnContent: true,
    hooks: config.hooks,
    customHandlers: {
      [GraphEvents.ON_RUN_STEP]: {
        handle: (_event, data): void => {
          const { stepDetails } = data as t.RunStep;
          if (stepDetails.type !== 'tool_calls') return;
          for (const call of stepDetails.tool_calls ?? []) {
            if ('name' in call) steps.push(String(call.name));
          }
        },
      },
      [GraphEvents.ON_TOOL_EXECUTE]: {
        handle: (_event, data): void => {
          const batch = data as t.ToolExecuteBatchRequest;
          executed.push(...batch.toolCalls.map(({ name }) => name));
          batch.resolve(
            batch.toolCalls.map(({ id }) => ({
              toolCallId: id!,
              status: 'success' as const,
              content: 'ok',
            }))
          );
        },
      },
    },
  });
  await run.processStream(
    { messages: [new HumanMessage('Go.')] },
    { version: 'v2', configurable: { thread_id: 'tool-name-aliases' } }
  );
  return { executed, steps, messages: JSON.stringify(run.getRunMessages()) };
}

function createAgent(
  { options }: Endpoint,
  fields: Partial<t.AgentInputs> = {}
): t.AgentInputs {
  return {
    agentId: 'agent',
    provider: Providers.OPENAI,
    clientOptions: options,
    toolDefinitions: [NAME, SEARCH].map((name) => define(name)),
    toolNameAliases: [
      { alias: ALIAS, name: NAME },
      { alias: 'search', name: SEARCH },
    ],
    ...fields,
  } as t.AgentInputs;
}

describe('toolNameAliases', () => {
  it('blocks a denied tool that the model calls by its short name', async () => {
    const endpoint = createEndpoint([
      ...callOf(ALIAS),
      ...callOf('search', {}, 1),
    ]);
    const checked: string[] = [];
    const policy = createToolPolicyHook({ mode: 'bypass', deny: [NAME] });
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      hooks: [
        async (input, signal): Promise<PreToolUseHookOutput> => {
          checked.push(input.toolName);
          return policy(input, signal);
        },
      ],
    });

    const { executed } = await runAgents([createAgent(endpoint)], { hooks });

    expect(checked.sort()).toEqual([NAME, SEARCH]);
    expect(executed).toEqual([SEARCH]);
    expect(endpoint.bodies[1]).toContain('Blocked');
  });

  it('runs every short name of a response at the first try', async () => {
    const endpoint = createEndpoint([
      ...callOf(ALIAS),
      ...callOf('search', {}, 1),
      ...callOf(SEARCH, {}, 2),
    ]);

    const observed = await runAgents([createAgent(endpoint)]);

    expect(observed.executed).toEqual([NAME, SEARCH, SEARCH]);
    expect([...new Set(observed.steps)]).toEqual([NAME, SEARCH]);
    expect(endpoint.bodies).toHaveLength(2);
    for (const seen of [observed.messages, endpoint.bodies[1]]) {
      expect(seen).toContain(`"${NAME}"`);
      expect(seen).not.toContain(`"${ALIAS}"`);
      expect(seen).not.toContain('"search"');
    }
  });

  it.each<{ title: string; agent: Partial<t.AgentInputs> }>([
    {
      title: 'two servers have a tool with that short name',
      agent: {
        toolDefinitions: [define(NAME), define(OTHER)],
        toolNameAliases: [
          { alias: ALIAS, name: NAME },
          { alias: ALIAS, name: OTHER },
        ],
      },
    },
    {
      title: 'the host lists only one of the two servers that have it',
      agent: { toolDefinitions: [define(NAME), define(OTHER)] },
    },
    {
      title: 'a real tool has that name',
      agent: { toolDefinitions: [define(NAME), define(ALIAS)] },
    },
    {
      title: 'a deferred tool that is not bound yet has that name',
      agent: {
        toolDefinitions: [define(NAME), define(ALIAS, { defer_loading: true })],
      },
    },
    {
      title: 'the agent does not have the tool',
      agent: { toolDefinitions: [define(SEARCH)] },
    },
    {
      title: 'no aliases are set',
      agent: { toolNameAliases: undefined },
    },
  ])('keeps the short name when $title', async ({ agent }) => {
    const endpoint = createEndpoint(callOf(ALIAS));

    const { executed, steps } = await runAgents([createAgent(endpoint, agent)]);

    expect(executed).toEqual([ALIAS]);
    expect(steps).toEqual([ALIAS]);
  });

  it('applies to a fallback model', async () => {
    const endpoint = createEndpoint(callOf(ALIAS));
    const failing = {
      ...endpoint.options,
      configuration: {
        fetch: async (): Promise<Response> =>
          new Response('{}', { status: 400 }),
      },
      fallbacks: [
        { provider: Providers.OPENAI, clientOptions: endpoint.options },
      ],
    } as t.OpenAIClientOptions;

    const { executed } = await runAgents([
      createAgent(endpoint, { clientOptions: failing }),
    ]);

    expect(executed).toEqual([NAME]);
  });

  it('gives a self-spawned subagent the aliases of its parent', async () => {
    const endpoint = createEndpoint(
      callOf(Constants.SUBAGENT, {
        description: 'Use the tool.',
        subagent_type: 'self',
      }),
      callOf(ALIAS)
    );

    const { executed } = await runAgents([
      createAgent(endpoint, {
        maxContextTokens: 8000,
        subagentConfigs: [
          { self: true, type: 'self', name: 'Self', description: 'A copy.' },
        ],
      }),
    ]);

    expect(executed).toEqual([NAME]);
  });

  it('reads the aliases of the agent that a handoff reaches', async () => {
    const first = createEndpoint(callOf(`${Constants.LC_TRANSFER_TO_}second`));
    const second = createEndpoint(callOf(ALIAS));

    const { executed } = await runAgents(
      [
        createAgent(first, { agentId: 'first' }),
        createAgent(second, {
          agentId: 'second',
          toolDefinitions: [define(OTHER)],
          toolNameAliases: [{ alias: ALIAS, name: OTHER }],
        }),
      ],
      { edges: [{ from: 'first', to: 'second', edgeType: 'handoff' }] }
    );

    expect(executed).toEqual([OTHER]);
  });

  it('restores the name in a response that is not streamed', async () => {
    const { options } = createEndpoint();
    const reply = {
      id: 'chatcmpl_1',
      object: 'chat.completion',
      model: 'gpt-5-mini',
      choices: [
        {
          index: 0,
          finish_reason: 'tool_calls',
          message: {
            role: 'assistant',
            content: null,
            tool_calls: [ALIAS, SEARCH].map((name) => ({
              id: `call_${name}`,
              type: 'function',
              function: { name, arguments: '{}' },
            })),
          },
        },
      ],
    };
    const model = initializeModel({
      provider: Providers.OPENAI,
      clientOptions: {
        ...options,
        streaming: false,
        configuration: {
          fetch: async (): Promise<Response> => Response.json(reply),
        },
      },
      tools: [NAME, SEARCH].map((name) => ({
        type: 'function',
        function: { name, parameters: { type: 'object', properties: {} } },
      })),
      toolNameAliases: new Map([[ALIAS, NAME]]),
    });

    const message = (await model.invoke('hi')) as AIMessage;

    expect(message.tool_calls?.map(({ name }) => name)).toEqual([NAME, SEARCH]);
    expect(JSON.stringify(message)).not.toContain(`"${ALIAS}"`);
  });

  it.each<{ title: string; deltas: Delta[]; names: string[] }>([
    {
      title: 'joins a short name split over chunks',
      deltas: [
        part(0, 'call_1', 'my_', ''),
        part(0, undefined, 'tool', ''),
        part(0, undefined, undefined, '{}'),
      ],
      names: [NAME],
    },
    {
      title: 'joins a full name split where the short name ends',
      deltas: [
        part(0, 'call_1', ALIAS, ''),
        part(0, undefined, '_mcp_srv', ''),
        part(0, undefined, undefined, '{}'),
      ],
      names: [NAME],
    },
    {
      title: 'reads a short name repeated with its arguments once',
      deltas: [part(0, 'call_1', ALIAS, ''), part(0, 'call_1', ALIAS, '{}')],
      names: [NAME],
    },
    {
      title: 'reads a short name repeated on every later chunk once',
      deltas: [
        part(0, 'call_1', ALIAS, ''),
        part(0, 'call_1', ALIAS, '{'),
        part(0, 'call_1', ALIAS, '}'),
      ],
      names: [NAME],
    },
    {
      title: 'joins a short name split into two equal parts',
      deltas: [part(0, 'call_1', 'go', ''), part(0, undefined, 'go', '{}')],
      names: [SEARCH],
    },
    {
      title: 'keeps calls apart that share an index',
      deltas: [part(0, 'call_1', ALIAS, ''), part(0, 'call_2', SEARCH, '{}')],
      names: [NAME, SEARCH],
    },
    {
      title: 'releases a short name that never gets arguments',
      deltas: [part(0, 'call_1', ALIAS, '')],
      names: [NAME],
    },
  ])('$title', async ({ deltas, names }) => {
    const model = initializeModel({
      provider: Providers.OPENAI,
      clientOptions: createEndpoint(deltas).options,
      tools: [NAME, SEARCH].map((name) => ({
        type: 'function',
        function: { name, parameters: { type: 'object', properties: {} } },
      })),
      toolNameAliases: new Map([
        [ALIAS, NAME],
        ['go', NAME],
        ['gogo', SEARCH],
      ]),
    });

    let message = new AIMessageChunk('');
    for await (const chunk of await model.stream('hi')) {
      message = message.concat(chunk as AIMessageChunk);
    }

    expect(message.tool_calls?.map(({ name }) => name)).toEqual(names);
  });
});

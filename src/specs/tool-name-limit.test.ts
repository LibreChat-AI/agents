import { createServer } from 'node:http';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import { FakeListChatModel } from '@langchain/core/utils/testing';
import {
  AIMessage,
  AIMessageChunk,
  HumanMessage,
  ToolMessage,
} from '@langchain/core/messages';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import type { BedrockRuntimeClient } from '@aws-sdk/client-bedrock-runtime';
import type { BaseMessage } from '@langchain/core/messages';
import type { IncomingMessage, Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import type * as t from '@/types';
import { GraphEvents, Providers } from '@/common';
import { mapToolNames } from '@/llm/toolNames';
import { initializeModel } from '@/llm/init';
import { Run } from '@/run';

const LONG =
  'find_addresses_and_places_near_location_mcp_arcgis-location-services-production';
const SIBLING = `${LONG}-eu`;
const SHORT = 'search_mcp_docs';
const ALIAS = 'find_addresses';
const LIMIT = 64;
const ACCEPTED = /^[a-zA-Z0-9_-]{1,64}$/;

type Reply = { call: string } | { text: string };
type Frame = Record<string, unknown>;
type Wire = {
  provider: Providers;
  options: (baseURL: string) => t.ClientOptions;
  /** Tool names in the request, in order. */
  names: (body: string) => string[];
  frames: (reply: Reply) => Frame[];
};

function namesUnder(key: string): (body: string) => string[] {
  return (body) => {
    const { [key]: tools } = JSON.parse(body) as Record<string, unknown>;
    const names: string[] = [];
    JSON.stringify(tools ?? [], (property, value: unknown) => {
      if (property === 'parameters' || property === 'input_schema') return;
      if (property === 'name') names.push(value as string);
      return value;
    });
    return names;
  };
}

const openAIOptions = (baseURL: string): t.OpenAIClientOptions => ({
  apiKey: 'offline',
  model: 'gpt-5-mini',
  maxRetries: 0,
  _lc_stream_delay: 0,
  configuration: { baseURL },
});

const anthropicMessage = {
  id: 'msg_1',
  type: 'message',
  role: 'assistant',
  model: 'claude-sonnet-5-5',
  content: [],
  stop_reason: null,
  stop_sequence: null,
  usage: { input_tokens: 5, output_tokens: 1 },
};

const wires: Record<string, Wire> = {
  'OpenAI Chat Completions': {
    provider: Providers.OPENAI,
    options: openAIOptions,
    names: namesUnder('tools'),
    frames: (reply) => {
      const chunk = (delta: Frame, finish_reason: string | null): Frame => ({
        id: 'chatcmpl_1',
        object: 'chat.completion.chunk',
        created: 1,
        model: 'gpt-5-mini',
        choices: [{ index: 0, delta, finish_reason }],
      });
      if ('text' in reply)
        return [chunk({ role: 'assistant', content: reply.text }, 'stop')];
      const call = (fields: Frame, fn: Frame): Frame =>
        chunk(
          {
            role: 'assistant',
            tool_calls: [{ index: 0, ...fields, function: fn }],
          },
          null
        );
      return [
        call(
          { id: 'call_new', type: 'function' },
          { name: reply.call, arguments: '' }
        ),
        call({}, { arguments: '{"query":"x"}' }),
        chunk({}, 'tool_calls'),
      ];
    },
  },
  'OpenAI Responses': {
    provider: Providers.OPENAI,
    options: (baseURL) => ({
      ...openAIOptions(baseURL),
      useResponsesApi: true,
    }),
    names: namesUnder('tools'),
    frames: (reply) => {
      const item =
        'text' in reply
          ? {
            id: 'msg_1',
            type: 'message',
            role: 'assistant',
            status: 'completed',
            content: [
              { type: 'output_text', text: reply.text, annotations: [] },
            ],
          }
          : {
            id: 'fc_1',
            type: 'function_call',
            call_id: 'call_new',
            name: reply.call,
            arguments: '{"query":"x"}',
            status: 'completed',
          };
      const deltas =
        'text' in reply
          ? [
            {
              type: 'response.output_text.delta',
              item_id: 'msg_1',
              output_index: 0,
              content_index: 0,
              delta: reply.text,
            },
          ]
          : [
            {
              type: 'response.function_call_arguments.delta',
              item_id: 'fc_1',
              output_index: 0,
              delta: '{"query":"x"}',
            },
          ];
      const response = {
        id: 'resp_1',
        object: 'response',
        model: 'gpt-5-mini',
        status: 'completed',
        output: [item],
        usage: { input_tokens: 5, output_tokens: 5, total_tokens: 10 },
      };
      return [
        {
          type: 'response.created',
          response: { ...response, status: 'in_progress', output: [] },
        },
        {
          type: 'response.output_item.added',
          output_index: 0,
          item:
            'text' in reply
              ? { ...item, content: [] }
              : { ...item, arguments: '' },
        },
        ...deltas,
        { type: 'response.output_item.done', output_index: 0, item },
        { type: 'response.completed', response },
      ];
    },
  },
  Anthropic: {
    provider: Providers.ANTHROPIC,
    options: (anthropicApiUrl) => ({
      apiKey: 'offline',
      model: 'claude-sonnet-5-5',
      maxRetries: 0,
      _lc_stream_delay: 0,
      anthropicApiUrl,
    }),
    names: namesUnder('tools'),
    frames: (reply) => {
      const [start, delta] =
        'text' in reply
          ? [
            { type: 'text', text: '' },
            { type: 'text_delta', text: reply.text },
          ]
          : [
            {
              type: 'tool_use',
              id: 'call_new',
              name: reply.call,
              input: {},
            },
            { type: 'input_json_delta', partial_json: '{"query":"x"}' },
          ];
      return [
        { type: 'message_start', message: anthropicMessage },
        { type: 'content_block_start', index: 0, content_block: start },
        { type: 'content_block_delta', index: 0, delta },
        { type: 'content_block_stop', index: 0 },
        {
          type: 'message_delta',
          delta: {
            stop_reason: 'text' in reply ? 'end_turn' : 'tool_use',
            stop_sequence: null,
          },
          usage: { output_tokens: 5 },
        },
        { type: 'message_stop' },
      ];
    },
  },
  Google: {
    provider: Providers.GOOGLE,
    options: (baseUrl) => ({
      apiKey: 'offline',
      model: 'gemini-3-flash',
      maxRetries: 0,
      _lc_stream_delay: 0,
      baseUrl,
    }),
    names: namesUnder('tools'),
    frames: (reply) => [
      {
        candidates: [
          {
            index: 0,
            finishReason: 'STOP',
            content: {
              role: 'model',
              parts: [
                'text' in reply
                  ? { text: reply.text }
                  : {
                    functionCall: { name: reply.call, args: { query: 'x' } },
                    thoughtSignature: 'c2lnbmF0dXJl',
                  },
              ],
            },
          },
        ],
      },
    ],
  },
  Bedrock: {
    provider: Providers.BEDROCK,
    options: () => ({
      model: 'anthropic.claude-sonnet-5-5-v1:0',
      region: 'us-east-1',
      _lc_stream_delay: 0,
    }),
    names: namesUnder('toolConfig'),
    frames: (reply) => [
      { messageStart: { role: 'assistant' } },
      ...('text' in reply
        ? [
          {
            contentBlockDelta: {
              contentBlockIndex: 0,
              delta: { text: reply.text },
            },
          },
        ]
        : [
          {
            contentBlockStart: {
              contentBlockIndex: 0,
              start: { toolUse: { toolUseId: 'call_new', name: reply.call } },
            },
          },
          {
            contentBlockDelta: {
              contentBlockIndex: 0,
              delta: { toolUse: { input: '{"query":"x"}' } },
            },
          },
        ]),
      { contentBlockStop: { contentBlockIndex: 0 } },
      {
        messageStop: { stopReason: 'text' in reply ? 'end_turn' : 'tool_use' },
      },
    ],
  },
};

/** Calls its first tool by `alias` or else by the name it was given, then answers. */
class Endpoint {
  readonly bodies: string[] = [];
  private server?: Server;
  baseURL = '';

  constructor(
    private readonly wire: Wire,
    private readonly alias?: string
  ) {}

  async start(): Promise<void> {
    this.server = createServer(async (request, response) => {
      const frames = this.reply(await readBody(request));
      response.writeHead(200, { 'content-type': 'text/event-stream' });
      response.end(
        frames
          .map((frame) => {
            const event =
              typeof frame.type === 'string' ? `event: ${frame.type}\n` : '';
            return `${event}data: ${JSON.stringify(frame)}\n\n`;
          })
          .join('')
      );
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

  get options(): t.ClientOptions {
    const options = this.wire.options(this.baseURL);
    if (this.wire.provider !== Providers.BEDROCK) return options;
    const send = async (command: { input: unknown }): Promise<unknown> => {
      const frames = this.reply(JSON.stringify(command.input));
      return {
        stream: (async function* (): AsyncGenerator<Frame> {
          for (const frame of frames) yield frame;
        })(),
      };
    };
    return {
      ...options,
      client: { send } as unknown as BedrockRuntimeClient,
    } as t.ClientOptions;
  }

  private reply(body: string): Frame[] {
    this.bodies.push(body);
    if (this.bodies.length > 1) return this.wire.frames({ text: 'Done.' });
    return this.wire.frames({ call: this.alias ?? this.wire.names(body)[0] });
  }
}

async function readBody(request: IncomingMessage): Promise<string> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(chunk as Buffer);
  return Buffer.concat(chunks).toString('utf8');
}

function defineTool(name: string): t.LCTool {
  return {
    name,
    description: 'Looks something up',
    parameters: {
      type: 'object',
      properties: { query: { type: 'string' } },
    },
  };
}

/** An earlier turn, stored before the limit existed. */
const history: BaseMessage[] = [
  new HumanMessage('Find a place.'),
  new AIMessage({
    content: '',
    tool_calls: [
      {
        id: 'call_old',
        name: SIBLING,
        args: { query: 'old' },
        type: 'tool_call',
      },
    ],
  }),
  new ToolMessage({ content: 'old', tool_call_id: 'call_old', name: SIBLING }),
  new AIMessage('Found it.'),
  new HumanMessage('Find another.'),
];

/** Has chunks only, so LangChain derives its event stream from them. */
class ChunkModel extends FakeListChatModel {
  override async *_streamResponseChunks(
    messages: BaseMessage[],
    _options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun
  ): AsyncGenerator<ChatGenerationChunk> {
    const name = (messages[0] as AIMessage).tool_calls?.[0].name;
    const chunk = new ChatGenerationChunk({
      text: '',
      message: new AIMessageChunk({
        content: '',
        response_metadata: { output: [{ type: 'custom_tool_call', name }] },
        tool_call_chunks: [
          { index: 0, id: 'call_1', name, args: '{}', type: 'tool_call_chunk' },
        ],
      }),
    });
    yield chunk;
    await runManager?.handleLLMNewToken(
      '',
      undefined,
      undefined,
      undefined,
      undefined,
      {
        chunk,
      }
    );
  }
}

function toolStepNames(steps: t.RunStep[]): string[] {
  return steps.flatMap(({ stepDetails }) =>
    stepDetails.type === 'tool_calls'
      ? (stepDetails.tool_calls ?? []).map((call) =>
        'name' in call ? String(call.name) : ''
      )
      : []
  );
}

const cases = Object.entries(wires).flatMap(([provider, wire]) => [
  { title: provider, wire },
  { title: `${provider} for a tool called by an alias`, wire, alias: ALIAS },
]);

describe.each(cases)('tool name limit on $title', ({ wire, alias }) => {
  const endpoint = new Endpoint(wire, alias);

  beforeAll(() => endpoint.start());
  afterAll(() => endpoint.stop());

  it('sends accepted names and keeps full names everywhere else', async () => {
    const executed: string[] = [];
    const steps: t.RunStep[] = [];
    const run = await Run.create<t.IState>({
      runId: 'tool-name-limit',
      graphConfig: {
        type: 'standard',
        agents: [
          {
            agentId: 'agent',
            provider: wire.provider,
            clientOptions: {
              ...endpoint.options,
              toolNameMaxLength: LIMIT,
            } as t.ClientOptions,
            toolDefinitions: [LONG, SIBLING, SHORT].map(defineTool),
            toolNameAliases:
              alias == null ? undefined : [{ alias, name: LONG }],
          },
        ],
      },
      returnContent: true,
      customHandlers: {
        [GraphEvents.ON_RUN_STEP]: {
          handle: (_event, data): void => {
            steps.push(data as t.RunStep);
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
                content: 'found',
              }))
            );
          },
        },
      },
    });

    await run.processStream(
      { messages: history },
      { version: 'v2', configurable: { thread_id: 'tool-name-limit' } }
    );

    expect(endpoint.bodies).toHaveLength(2);
    for (const body of endpoint.bodies) {
      const names = wire.names(body);
      expect(new Set(names).size).toBe(3);
      expect(names).toContain(SHORT);
      for (const name of names) expect(name).toMatch(ACCEPTED);
      expect(body).not.toContain(LONG);
      expect(body).not.toContain(`"${ALIAS}"`);
      /** The replayed call uses the name its definition has in this request. */
      expect(body.split(names[1]).length).toBeGreaterThan(2);
    }
    expect(executed).toEqual([LONG]);
    expect(toolStepNames(steps)).toEqual([LONG]);
    const messages = run.getRunMessages() ?? [];
    expect(JSON.stringify(messages)).toContain(LONG);
    expect(JSON.stringify(messages)).not.toContain(`"${ALIAS}"`);
    expect(JSON.stringify(messages)).not.toContain(
      wire.names(endpoint.bodies[0])[0]
    );
  });
});

describe('initializeModel with toolNameMaxLength', () => {
  type Request = {
    tools: { function: { name: string } }[];
    tool_choice?: { function: { name: string } };
  };

  function capture(reply: (request: Request) => Frame[]): {
    requests: Request[];
    options: t.OpenAIClientOptions;
  } {
    const requests: Request[] = [];
    return {
      requests,
      options: {
        ...openAIOptions('https://custom.example/v1'),
        configuration: {
          baseURL: 'https://custom.example/v1',
          fetch: async (_url, init): Promise<Response> => {
            const request = JSON.parse(init?.body as string) as Request;
            requests.push(request);
            return new Response(
              reply(request)
                .map((frame) => `data: ${JSON.stringify(frame)}\n\n`)
                .join(''),
              { headers: { 'content-type': 'text/event-stream' } }
            );
          },
        },
      },
    };
  }

  const answer = (): Frame[] =>
    wires['OpenAI Chat Completions'].frames({ text: 'ok' });
  const functions = (...names: string[]): t.GraphTools =>
    names.map((name) => ({
      type: 'function',
      function: { name, parameters: { type: 'object', properties: {} } },
    }));

  async function send(
    clientOptions: t.OpenAIClientOptions,
    tools: t.GraphTools
  ): Promise<AIMessageChunk> {
    const model = initializeModel({
      provider: Providers.OPENAI,
      clientOptions,
      tools,
    });
    let message = new AIMessageChunk('');
    for await (const chunk of await model.stream('hi')) {
      message = message.concat(chunk as AIMessageChunk);
    }
    return message;
  }

  it('gives a tool the same short name whatever else is bound', async () => {
    const { requests, options } = capture(answer);
    const clientOptions = { ...options, toolNameMaxLength: LIMIT };
    await send(clientOptions, functions(LONG));
    await send(clientOptions, functions(SHORT, SIBLING, LONG));

    const [alone, together] = requests.map(({ tools }) =>
      tools.map((tool) => tool.function.name)
    );
    expect(together[2]).toBe(alone[0]);
    expect(LONG.startsWith(alone[0].slice(0, 50))).toBe(true);
  });

  it('never gives a long name the name of another bound tool', async () => {
    const { requests, options } = capture(answer);
    const clientOptions = { ...options, toolNameMaxLength: LIMIT };
    await send(clientOptions, functions(LONG));
    const taken = requests[0].tools[0].function.name;
    await send(clientOptions, functions(LONG, taken));

    const [first, second] = requests[1].tools;
    expect(second.function.name).toBe(taken);
    expect(first.function.name).not.toBe(taken);
    expect(first.function.name).toMatch(ACCEPTED);
  });

  it('shortens a forced tool choice to match its definition', async () => {
    const { requests, options } = capture(answer);
    const clientOptions = { ...options, toolNameMaxLength: LIMIT };
    const tool_choice = { type: 'function', function: { name: LONG } };
    await send(
      { ...clientOptions, tool_choice } as t.OpenAIClientOptions,
      functions(LONG)
    );
    const model = initializeModel({
      provider: Providers.OPENAI,
      clientOptions,
      tools: functions(LONG),
    });
    const callOptions = { tool_choice } as Parameters<typeof model.stream>[1];
    for await (const chunk of await model.stream('hi', callOptions)) {
      expect(chunk).toBeDefined();
    }

    expect(requests).toHaveLength(2);
    for (const { tools, tool_choice: choice } of requests) {
      expect(choice?.function.name).toBe(tools[0].function.name);
      expect(choice?.function.name).toMatch(ACCEPTED);
    }
  });

  it('shortens tools given on a single call along with the forced one', async () => {
    const { requests, options } = capture(answer);
    const model = initializeModel({
      provider: Providers.OPENAI,
      clientOptions: { ...options, toolNameMaxLength: LIMIT },
    });
    const callOptions = {
      tools: functions(LONG),
      tool_choice: { type: 'function', function: { name: LONG } },
    } as Parameters<typeof model.stream>[1];
    for await (const chunk of await model.stream('hi', callOptions)) {
      expect(chunk).toBeDefined();
    }

    const [{ tools, tool_choice }] = requests;
    expect(tools[0].function.name).toMatch(ACCEPTED);
    expect(tool_choice?.function.name).toBe(tools[0].function.name);
  });

  describe('when a name arrives before its arguments', () => {
    const PREFIX = LONG.slice(0, 20);
    const delta = (fields: Frame): Frame => ({
      id: 'chatcmpl_1',
      object: 'chat.completion.chunk',
      choices: [
        {
          index: 0,
          delta: { role: 'assistant', tool_calls: [{ index: 0, ...fields }] },
          finish_reason: null,
        },
      ],
    });
    const start = (name: string): Frame =>
      delta({
        id: 'call_1',
        type: 'function',
        function: { name, arguments: '' },
      });

    it.each([
      {
        title: 'joins a short name split where another tool name ends',
        frames: (name: string): Frame[] => [
          start(PREFIX),
          delta({ function: { name: name.slice(20), arguments: '' } }),
          delta({ function: { arguments: '{}' } }),
        ],
        called: LONG,
      },
      {
        title: 'joins a name around chunks of a parallel call and text',
        frames: (name: string): Frame[] => [
          start(PREFIX),
          delta({
            index: 1,
            id: 'call_2',
            type: 'function',
            function: { name: SHORT, arguments: '{}' },
          }),
          {
            id: 'chatcmpl_1',
            object: 'chat.completion.chunk',
            choices: [
              { index: 0, delta: { content: 'x' }, finish_reason: null },
            ],
          },
          delta({ function: { name: name.slice(20), arguments: '' } }),
        ],
        called: LONG,
        ids: ['call_1', 'call_2'],
      },
      {
        title: 'keeps a tool whose name starts a short name',
        frames: (): Frame[] => [
          start(PREFIX),
          delta({ function: { arguments: '{}' } }),
        ],
        called: PREFIX,
      },
      {
        title: 'keeps that tool when the stream ends without arguments',
        frames: (): Frame[] => [start(PREFIX)],
        called: PREFIX,
      },
    ])('$title', async ({ frames, called, ids = ['call_1'] }) => {
      const { options } = capture(({ tools }) =>
        frames(tools[1].function.name)
      );
      const message = await send(
        { ...options, toolNameMaxLength: LIMIT },
        functions(PREFIX, LONG, SHORT)
      );

      expect(message.tool_calls).toContainEqual({
        id: 'call_1',
        name: called,
        args: {},
        type: 'tool_call',
      });
      expect(message.tool_calls?.map(({ id }) => id).sort()).toEqual(ids);
    });
  });

  it('restores names in callbacks and events of a chunk-only model', async () => {
    const model = mapToolNames(new ChunkModel({ responses: [] }), {
      limit: LIMIT,
    });
    const reported: unknown[] = [];
    const runManager = {
      handleLLMNewToken: async (...args: unknown[]): Promise<void> => {
        reported.push(args[5]);
      },
    } as unknown as CallbackManagerForLLMRun;
    const events: unknown[] = [];
    for await (const event of model._streamChatModelEvents(
      [history[1]],
      {},
      runManager
    )) {
      events.push(event);
    }

    for (const seen of [reported, events]) {
      const names = namesUnder('seen')(JSON.stringify({ seen }));
      expect(new Set(names)).toEqual(new Set([SIBLING]));
    }
  });

  it('applies to a fallback model that sets no limit of its own', async () => {
    const { requests, options } = capture(answer);
    const run = await Run.create<t.IState>({
      runId: 'tool-name-limit-fallback',
      graphConfig: {
        type: 'standard',
        agents: [
          {
            agentId: 'agent',
            provider: Providers.OPENAI,
            clientOptions: {
              ...options,
              configuration: {
                fetch: async (): Promise<Response> =>
                  new Response('{}', { status: 400 }),
              },
              toolNameMaxLength: LIMIT,
              fallbacks: [
                { provider: Providers.OPENAI, clientOptions: options },
              ],
            } as t.ClientOptions,
            toolDefinitions: [defineTool(LONG)],
          },
        ],
      },
    });
    await run.processStream(
      { messages: [new HumanMessage('hi')] },
      { version: 'v2', configurable: { thread_id: 'fallback' } }
    );

    expect(requests).toHaveLength(1);
    expect(requests[0].tools[0].function.name).toMatch(ACCEPTED);
  });

  it('honors a higher limit and sends names unchanged without one', async () => {
    const { requests, options } = capture(answer);
    await send({ ...options, toolNameMaxLength: 128 }, functions(LONG));
    await send(options, functions(LONG));

    for (const { tools } of requests) {
      expect(tools[0].function.name).toBe(LONG);
    }
  });

  it('rejects a limit too small to stay readable', () => {
    expect(() =>
      initializeModel({
        provider: Providers.OPENAI,
        clientOptions: { ...capture(answer).options, toolNameMaxLength: 8 },
      })
    ).toThrow('toolNameMaxLength');
  });
});

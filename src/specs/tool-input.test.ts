import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { MemorySaver } from '@langchain/langgraph';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import { FakeListChatModel } from '@langchain/core/utils/testing';
import { AIMessageChunk, HumanMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type { PermissionDeniedHookInput, PreToolUseHookOutput } from '@/hooks';
import type * as t from '@/types';
import { Constants, GraphEvents, Providers } from '@/common';
import { isToolInputInterrupt } from '@/types/hitl';
import { HookRegistry } from '@/hooks';
import { Run } from '@/run';

type Call = { name: string; args?: Record<string, unknown> };
type Reply = Call[] | string;
type Answer = (
  request: t.ToolCallRequest
) => Partial<t.ToolExecuteResult> | undefined;
type Judge = (input: Record<string, unknown>) => PreToolUseHookOutput;
/** Ordinary rules, or one that judges the call after every rewrite. */
type Rules = Judge | { rewrite?: Judge; final: Judge };

/** Plays one reply per assistant turn, so a rebuilt run goes on where the last one stopped. */
class ScriptedModel extends FakeListChatModel {
  constructor(
    private readonly script: Reply[],
    private readonly prefix: string,
    readonly seen: BaseMessage[][] = []
  ) {
    super({ responses: ['unused'] });
  }

  override async *_streamResponseChunks(
    ...[messages]: Parameters<FakeListChatModel['_streamResponseChunks']>
  ): ReturnType<FakeListChatModel['_streamResponseChunks']> {
    this.seen.push(messages);
    const turn = messages.filter((entry) => entry._getType() === 'ai').length;
    const reply = this.script[turn] ?? 'Done.';
    if (typeof reply === 'string') {
      yield new ChatGenerationChunk({
        text: reply,
        message: new AIMessageChunk(reply),
      });
      return;
    }
    yield new ChatGenerationChunk({
      text: '',
      message: new AIMessageChunk({
        content: '',
        tool_call_chunks: reply.map(({ name, args }, index) => ({
          name,
          index,
          args: JSON.stringify(args ?? {}),
          id: `${this.prefix}_${turn}_${index}`,
          type: 'tool_call_chunk' as const,
        })),
      }),
    });
  }
}

const define = (name: string): t.LCTool => ({
  name,
  description: `Runs ${name}.`,
  parameters: {
    type: 'object',
    properties: { title: { type: 'string' }, secret: { type: 'string' } },
  },
});

const asks = (question: string, state?: string): t.ToolExecuteResult => ({
  toolCallId: '',
  content: '',
  status: 'error',
  errorKind: 'environment',
  errorMessage: 'Nobody can answer the question of this tool here.',
  inputRequired: { request: { question }, state },
});

const config = {
  configurable: { thread_id: 'thread', user_id: 'user' },
  version: 'v2' as const,
  streamMode: 'values',
};

interface Options {
  script: Reply[];
  answer: Answer;
  humanInTheLoop?: t.HumanInTheLoopConfig;
  references?: boolean;
  child?: Reply[];
}

/** A host whose runs share one checkpointer, so that each can be built anew. */
function createHost({
  script,
  answer,
  child,
  references,
  humanInTheLoop = { enabled: true },
}: Options) {
  const checkpointer = new MemorySaver();
  const sent: t.ToolCallRequest[] = [];
  const completed: string[] = [];
  const batches: string[][] = [];
  const refused: PermissionDeniedHookInput[] = [];
  const local = jest.fn(async () => 'local ok');
  const seen: BaseMessage[][] = [];
  const agent = (
    agentId: string,
    subagentConfigs?: t.SubagentConfig[]
  ): t.AgentInputs => ({
    agentId,
    provider: Providers.OPENAI,
    clientOptions: { modelName: 'unused', apiKey: 'unused' },
    instructions: agentId,
    toolDefinitions: ['create', 'find', 'pay'].map(define),
    graphTools: [
      tool(local, {
        name: 'local',
        description: 'Runs in this process.',
        schema: z.object({}),
      }),
    ],
    subagentConfigs,
  });
  const build = async (rules: Rules = () => ({})): Promise<Run<t.IState>> => {
    const hooks = new HookRegistry();
    const judges =
      typeof rules === 'function'
        ? { rewrite: rules, final: undefined }
        : rules;
    for (const [judge, final] of [
      [judges.rewrite, false],
      [judges.final, true],
    ] as const) {
      if (judge == null) continue;
      hooks.register('PreToolUse', {
        final,
        hooks: [
          async ({ toolInput, toolName }) =>
            toolName === Constants.SUBAGENT ? {} : judge(toolInput),
        ],
      });
    }
    hooks.register('PermissionDenied', {
      hooks: [
        async (input): Promise<object> => {
          refused.push(input);
          return {};
        },
      ],
    });
    hooks.register('PostToolBatch', {
      hooks: [
        async ({ entries }): Promise<object> => {
          batches.push(
            entries.map(
              ({ toolName, status, toolOutput, error }) =>
                `${toolName} ${status} ${toolOutput ?? error}`
            )
          );
          return {};
        },
      ],
    });
    const run = await Run.create<t.IState>({
      runId: `run-${Math.random()}`,
      hooks,
      humanInTheLoop,
      skipCleanup: true,
      returnContent: true,
      ...(references === true && { toolOutputReferences: { enabled: true } }),
      customHandlers: {
        [GraphEvents.ON_TOOL_EXECUTE]: {
          handle: (_event, data): void => {
            const batch = data as t.ToolExecuteBatchRequest;
            sent.push(...batch.toolCalls.map((call) => structuredClone(call)));
            batch.resolve(
              batch.toolCalls.map((call) => ({
                status: 'success',
                content: `${call.name} ok`,
                ...answer(call),
                toolCallId: call.id,
              }))
            );
          },
        },
        [GraphEvents.ON_RUN_STEP_COMPLETED]: {
          handle: (_event, data): void => {
            const { result } = data as {
              result: { tool_call?: { id?: string } };
            };
            completed.push(result.tool_call?.id ?? '');
          },
        },
      },
      graphConfig: {
        type: 'standard',
        agents: [
          agent(
            'parent',
            child && [
              {
                type: 'helper',
                name: 'Helper',
                description: 'Helps',
                agentInputs: agent('helper'),
              },
            ]
          ),
        ],
        compileOptions: { checkpointer },
      },
    });
    run.Graph!.overrideModel = new ScriptedModel(script, 'call', seen);
    if (child != null) {
      run.Graph!.setSubagentModelOverride(new ScriptedModel(child, 'child'));
    }
    return run;
  };
  const start = async (rules?: Rules): Promise<Run<t.IState>> => {
    const run = await build(rules);
    await run.processStream({ messages: [new HumanMessage('Go')] }, config);
    return run;
  };
  /** Goes on in a run of its own, as another process would. */
  const resume = async (
    value: unknown,
    rules?: Rules
  ): Promise<Run<t.IState>> => {
    const run = await build(rules);
    await run.resume(value, config);
    return run;
  };
  /** What the model read for each tool call before its last reply. */
  const read = (): Record<string, string> =>
    Object.fromEntries(
      (seen[seen.length - 1] ?? []).flatMap((entry) =>
        entry._getType() === 'tool'
          ? [[entry.name ?? '', String(entry.content)]]
          : []
      )
    );
  return {
    batches,
    completed,
    local,
    read,
    refused,
    resume,
    sent,
    seen,
    start,
  };
}

function paused(run: Run<t.IState>): t.ToolInputInterruptPayload {
  const payload = run.getInterrupt()?.payload;
  if (!isToolInputInterrupt(payload)) {
    throw new Error(`Expected a tool question, got ${JSON.stringify(payload)}`);
  }
  return payload;
}

const reply = (
  { id, requests }: t.ToolInputInterruptPayload,
  answer: Record<string, unknown> = { action: 'accept' }
): t.ToolInputResolution => ({
  type: 'tool_input',
  id,
  answers: Object.fromEntries(
    requests.map((request) => [request.tool_call_id, answer])
  ),
});

const once: Answer = ({ name, inputResponse }) =>
  name === 'create' && inputResponse == null
    ? asks('Which calendar?', 'opaque-state')
    : undefined;

describe('a tool that asks for input', () => {
  it('pauses, then sends only the waiting call again, with the answer', async () => {
    const host = createHost({
      script: [
        [
          { name: 'find', args: { title: 'a' } },
          { name: 'create', args: { title: 'b' } },
        ],
      ],
      answer: once,
    });
    const payload = paused(await host.start());

    expect(payload.requests).toEqual([
      {
        tool_call_id: 'call_0_1',
        name: 'create',
        arguments: { title: 'b' },
        request: { question: 'Which calendar?' },
        round: 1,
      },
    ]);
    expect(JSON.stringify(payload)).not.toContain('opaque-state');
    expect(host.completed).toEqual(['call_0_0']);
    expect(host.batches).toEqual([]);

    const done = await host.resume(reply(payload, { calendar: 'Team' }));

    expect(done.getInterrupt()).toBeUndefined();
    expect(host.sent.map(({ name }) => name)).toEqual([
      'find',
      'create',
      'create',
    ]);
    const [, first, second] = host.sent;
    expect(first.inputResponse).toBeUndefined();
    expect(second).toMatchObject({
      id: first.id,
      args: first.args,
      turn: first.turn,
      stepId: first.stepId,
      inputResponse: {
        answer: { calendar: 'Team' },
        state: 'opaque-state',
        round: 1,
      },
    });
    expect(host.completed).toEqual(['call_0_0', 'call_0_1']);
    expect(host.batches).toEqual([
      ['find success find ok', 'create success create ok'],
    ]);
    expect(host.read()).toEqual({ find: 'find ok', create: 'create ok' });
  });

  it('asks for all waiting calls of a batch in one pause', async () => {
    const host = createHost({
      script: [[{ name: 'create' }, { name: 'pay' }]],
      answer: ({ name, inputResponse }) =>
        inputResponse == null ? asks(name) : undefined,
    });
    const payload = paused(await host.start());
    expect(payload.requests.map(({ name }) => name)).toEqual(['create', 'pay']);

    const { id, answers } = reply(payload, { action: 'accept' });
    delete answers.call_0_1;
    await host.resume({ type: 'tool_input', id, answers });

    expect(host.sent.map(({ name }) => name)).toEqual([
      'create',
      'pay',
      'create',
    ]);
    expect(host.read()).toEqual({
      create: 'create ok',
      pay: expect.stringContaining('got no answer. It did not finish.'),
    });
  });

  it('keeps the state out of a second question that has none', async () => {
    const host = createHost({
      script: [[{ name: 'create' }]],
      answer: ({ inputResponse }) => {
        if (inputResponse == null) return asks('First?', 'one');
        return inputResponse.round === 1 ? asks('Second?') : undefined;
      },
    });
    const first = paused(await host.start());
    const second = paused(await host.resume(reply(first, { n: 1 })));
    expect(second.id).not.toBe(first.id);
    expect(second.requests[0]).toMatchObject({
      request: { question: 'Second?' },
      round: 2,
    });
    await host.resume(reply(second, { n: 2 }));

    expect(host.sent.map(({ inputResponse }) => inputResponse)).toEqual([
      undefined,
      { answer: { n: 1 }, state: 'one', round: 1 },
      { answer: { n: 2 }, round: 2 },
    ]);
    expect(host.read()).toEqual({ create: 'create ok' });
  });

  it('fails the call once it has asked as often as it may', async () => {
    const host = createHost({
      script: [[{ name: 'create' }]],
      answer: () => asks('And now?'),
      humanInTheLoop: { enabled: true, maxToolInputRounds: 2 },
    });
    const first = paused(await host.start());
    const second = paused(await host.resume(reply(first)));
    const done = await host.resume(reply(second));

    expect(done.getInterrupt()).toBeUndefined();
    expect(host.sent).toHaveLength(3);
    expect(host.read().create).toContain('after 2 answers, which is the limit');
  });

  it.each<[string, t.HumanInTheLoopConfig]>([
    ['the run has no one to ask', { enabled: false }],
    [
      'the run is a child in the background',
      { enabled: false, backgroundDeny: true, backgroundPausePolicy: 'deny' },
    ],
    ['the host allows no questions', { enabled: true, maxToolInputRounds: 0 }],
  ])('gives the model the error when %s', async (_name, humanInTheLoop) => {
    const host = createHost({
      script: [[{ name: 'create' }]],
      answer: once,
      humanInTheLoop,
    });
    const run = await host.start();

    expect(run.getInterrupt()).toBeUndefined();
    expect(host.sent).toHaveLength(1);
    expect(host.read().create).toContain('Nobody can answer');
  });

  it('pauses again for a value that answers another pause', async () => {
    const host = createHost({
      script: [[{ name: 'create' }]],
      answer: once,
    });
    const first = paused(await host.start());
    const again = paused(await host.resume({ ...reply(first), id: 'other' }));
    expect(again.id).toBe(first.id);
    expect(host.sent).toHaveLength(1);

    await host.resume(reply(again));
    expect(host.sent).toHaveLength(2);
    expect(host.read()).toEqual({ create: 'create ok' });
  });

  it('keeps the output of a finished call for later references', async () => {
    const host = createHost({
      script: [
        [{ name: 'find' }, { name: 'create' }],
        [{ name: 'pay', args: { title: '{{tool0turn0}}' } }],
      ],
      answer: once,
      references: true,
    });
    await host.resume(reply(paused(await host.start())));
    expect(host.sent[host.sent.length - 1]).toMatchObject({
      name: 'pay',
      args: { title: 'find ok' },
    });
  });
});

describe('a tool that asks beside one that runs in this process', () => {
  it('runs the other tool once', async () => {
    const host = createHost({
      script: [[{ name: 'local' }, { name: 'create' }]],
      answer: once,
    });
    await host.resume(reply(paused(await host.start())));

    expect(host.local).toHaveBeenCalledTimes(1);
    expect(host.sent.map(({ name }) => name)).toEqual(['create', 'create']);
    expect(host.read()).toEqual({ local: 'local ok', create: 'create ok' });
  });
});

describe('a tool that asks for input under approval rules', () => {
  const script: Reply[] = [[{ name: 'create', args: { title: 'b' } }]];
  const ask: Judge = () => ({ decision: 'ask' });

  it('does not ask twice about a call a person approved', async () => {
    const host = createHost({ script, answer: once });
    const first = await host.start(ask);
    expect(first.getInterrupt()?.payload.type).toBe('tool_approval');
    const payload = paused(await host.resume([{ type: 'approve' }], ask));
    const done = await host.resume(reply(payload), ask);

    expect(done.getInterrupt()).toBeUndefined();
    expect(host.sent).toHaveLength(2);
    expect(host.read()).toEqual({ create: 'create ok' });
  });

  it('sends the arguments a person edited, both times', async () => {
    const host = createHost({ script, answer: once });
    await host.start(ask);
    const edit = { type: 'edit', updatedInput: { title: 'edited' } };
    const payload = paused(await host.resume([edit], ask));
    await host.resume(reply(payload), ask);

    expect(host.sent.map(({ args }) => args)).toEqual([
      { title: 'edited' },
      { title: 'edited' },
    ]);
  });

  it('lets a rule rewrite the call the same way again', async () => {
    const redact: Judge = (input) => ({
      updatedInput: { ...input, secret: '***' },
    });
    const host = createHost({ script, answer: once });
    const payload = paused(await host.start(redact));
    await host.resume(reply(payload), redact);

    expect(host.sent.map(({ args }) => args)).toEqual([
      { title: 'b', secret: '***' },
      { title: 'b', secret: '***' },
    ]);
  });

  it('shows a final rule the same call again', async () => {
    const seen: unknown[] = [];
    const rules: Rules = {
      rewrite: (input) => ({ updatedInput: { ...input, secret: '***' } }),
      final: (input) => {
        seen.push(input);
        return {};
      },
    };
    const host = createHost({ script, answer: once });
    await host.resume(reply(paused(await host.start(rules))), rules);

    const call = { title: 'b', secret: '***' };
    expect(seen).toEqual([call, call]);
    expect(host.sent.map(({ args }) => args)).toEqual([call, call]);
  });

  it.each<[string, Rules, string]>([
    [
      'forbids it now',
      () => ({ decision: 'deny', reason: 'Closed today' }),
      'Blocked: Closed today',
    ],
    [
      'forbids what another rule makes of it',
      {
        rewrite: (input) => ({ updatedInput: { ...input, secret: 'x' } }),
        final: ({ secret }) =>
          secret === 'x' ? { decision: 'deny', reason: 'Closed today' } : {},
      },
      'Blocked: Closed today',
    ],
    [
      'changes it now',
      (input) => ({ updatedInput: { ...input, title: 'other' } }),
      'changed while it waited',
    ],
    [
      'changes it in place',
      (input) => {
        input.title = 'other';
        return {};
      },
      'changed while it waited',
    ],
    [
      'wants an approval nobody gave',
      () => ({ decision: 'ask', reason: 'Needs a review' }),
      'Blocked: Needs a review',
    ],
    [
      'cannot be evaluated',
      () => {
        throw new Error('policy is down');
      },
      'Blocked: ',
    ],
  ])('does not send a call again when a rule %s', async (_name, rule, text) => {
    const host = createHost({ script, answer: once });
    const payload = paused(await host.start());
    const done = await host.resume(reply(payload), rule);

    expect(done.getInterrupt()).toBeUndefined();
    expect(host.sent).toHaveLength(1);
    expect(host.completed).toEqual(['call_0_0']);
    expect(host.read().create).toContain(text);
  });

  it('does not send an approved call again when a rule forbids it now', async () => {
    const host = createHost({ script, answer: once });
    await host.start(ask);
    const payload = paused(await host.resume([{ type: 'approve' }], ask));
    await host.resume(reply(payload), () => ({ decision: 'deny' }));

    expect(host.sent).toHaveLength(1);
    expect(host.read().create).toContain('Blocked');
    expect(host.refused).toEqual([
      expect.objectContaining({
        toolName: 'create',
        inputState: 'opaque-state',
      }),
    ]);
  });

  it('has no state to hand back for a call that never asked', async () => {
    const host = createHost({ script, answer: once });
    await host.start(() => ({ decision: 'deny' }));

    expect(host.refused).toHaveLength(1);
    expect(host.refused[0]).not.toHaveProperty('inputState');
  });
});

describe('a subagent whose tool asks for input', () => {
  it('asks through the run that started it', async () => {
    const host = createHost({
      script: [
        [
          {
            name: Constants.SUBAGENT,
            args: {
              description: 'Create the event',
              subagent_type: 'helper',
            },
          },
        ],
      ],
      child: [[{ name: 'find' }, { name: 'create' }]],
      answer: once,
    });
    const payload = paused(await host.start());
    expect(payload.subagent).toMatchObject({ subagent_type: 'helper' });
    const done = await host.resume(reply(payload));

    expect(done.getInterrupt()).toBeUndefined();
    expect(host.sent.map(({ name }) => name)).toEqual([
      'find',
      'create',
      'create',
    ]);
    expect(host.read()[Constants.SUBAGENT]).toContain('Done.');
  });
});

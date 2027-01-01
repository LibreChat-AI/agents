import { WebSocketServer } from 'ws';
import type { AddressInfo } from 'node:net';
import type {
  HumanInTheLoopConfig,
  PreToolUseHookInput,
  PreToolUseHookOutput,
  RunConfig,
  ToolCallRequest,
  ToolExecuteBatchRequest,
  ToolExecuteResult,
  ToolInputInterruptPayload,
} from '@/index';
import type { RemoteSdkResumeState, RemoteSdkSnapshot } from './types';
import type { SdkPeer } from './peer';
import { GraphEvents, HookRegistry, MemorySaver, Providers } from '@/index';
import { remoteSdkLimits } from './types';
import { createRemoteSdkRun } from './client';
import { sendSnapshot } from './snapshot';
import { createSdkPeer } from './peer';

const identity = {
  runtimeId: 'custom',
  agentId: 'agent',
  userId: 'user',
  tenantId: 'tenant',
  conversationId: 'thread',
  runId: 'run',
};
const TOOL = 'remove';
const CALL = 'call-1';
const reference = { id: 'a' };
const secret = 'sdk-runtime-test-secret-at-least-32-characters';

type Judge = (input: PreToolUseHookInput) => PreToolUseHookOutput;
type Args = Record<string, unknown>;

/** What a worker can say to its host, in any order it likes. */
interface Worker {
  ask(
    args: Args,
    phase?: string,
    changes?: Partial<PreToolUseHookInput>,
    /** What the worker says the hooks should be matched by. */
    matchQuery?: string
  ): Promise<unknown>;
  send(
    args: Args,
    changes?: Partial<ToolCallRequest>
  ): Promise<ToolExecuteResult>;
}

interface Options {
  judge?: Judge;
  final?: Judge;
  resume?: unknown;
  pause?: RemoteSdkResumeState['pause'];
  humanInTheLoop?: HumanInTheLoopConfig;
  answer?: (call: ToolCallRequest) => Partial<ToolExecuteResult>;
}

const servers: WebSocketServer[] = [];
afterEach(async () => {
  for (const server of servers.splice(0)) {
    for (const socket of server.clients) socket.terminate();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

/** Runs a scripted worker against a host with rules, and returns what the host's tool received. */
async function play(
  script: (worker: Worker) => Promise<RemoteSdkSnapshot | void>,
  { judge, final, resume, pause, answer, humanInTheLoop }: Options = {}
) {
  const server = new WebSocketServer({ port: 0, host: '127.0.0.1' });
  servers.push(server);
  await new Promise<void>((resolve) => server.once('listening', resolve));
  let failure: unknown;
  server.on('connection', (socket) => {
    const peer: SdkPeer = createSdkPeer(socket, {
      ...remoteSdkLimits({}),
      timeoutMs: 2000,
      onClose: () => undefined,
      onFrame: async () => undefined,
      onCall: async (method) => {
        if (method === 'capabilities')
          return { transportVersion: 2, hostTools: 2, finalHooks: 1 };
        if (method === 'run')
          void script(worker)
            .catch((error) => {
              failure = error;
            })
            .then((snapshot) =>
              sendSnapshot(peer, snapshot ?? {}, remoteSdkLimits({}))
            );
        return null;
      },
    });
    const worker: Worker = {
      ask: (toolInput, phase = 'ordinary', changes, matchQuery = TOOL) =>
        peer.call('hook', {
          matchQuery,
          phase,
          input: {
            hook_event_name: 'PreToolUse',
            runId: identity.runId,
            executingAgentId: identity.agentId,
            toolName: TOOL,
            toolUseId: CALL,
            stepId: 'step',
            turn: 0,
            toolInput,
            ...changes,
          },
        }),
      send: async (args, changes) => {
        const results = (await peer.call('tools', {
          id: crypto.randomUUID(),
          incremental: false,
          request: {
            version: 1,
            identity,
            calls: [
              {
                reference: TOOL,
                call: { id: CALL, name: TOOL, args, ...changes },
              },
            ],
          },
        })) as ToolExecuteResult[];
        return results[0];
      },
    };
  });
  const ran: Args[] = [];
  const judged: Args[] = [];
  const denied: string[] = [];
  const deniedTo: (string | undefined)[][] = [];
  const hooks = new HookRegistry();
  for (const [rule, last] of [
    [judge, false],
    [final, true],
  ] as const) {
    if (!rule) continue;
    hooks.register('PreToolUse', {
      final: last,
      pattern: `^${TOOL}$`,
      hooks: [
        async (input) => {
          judged.push(input.toolInput);
          return rule(input);
        },
      ],
    });
  }
  hooks.register('PermissionDenied', {
    hooks: [
      async ({ reason, agentId, executingAgentId }) => {
        denied.push(reason);
        deniedTo.push([agentId, executingAgentId]);
        return {};
      },
    ],
  });
  const config: RunConfig = {
    runId: identity.runId,
    hooks,
    humanInTheLoop,
    tokenCounter: () => 1,
    graphConfig: {
      type: 'standard',
      compileOptions: { checkpointer: new MemorySaver() },
      agents: [
        {
          agentId: identity.agentId,
          provider: Providers.OPENAI,
          clientOptions: { model: 'unused' },
          toolDefinitions: [
            {
              name: TOOL,
              parameters: {
                type: 'object',
                properties: {
                  id: { type: 'string' },
                  count: { type: 'number' },
                },
              },
            },
          ],
        },
      ],
    },
    customHandlers: {
      [GraphEvents.ON_TOOL_EXECUTE]: {
        handle: (_event, data): void => {
          const { toolCalls, resolve } = data as ToolExecuteBatchRequest;
          ran.push(...toolCalls.map(({ args }) => args));
          resolve(
            toolCalls.map((call) => ({
              toolCallId: call.id,
              status: 'success',
              content: 'removed',
              ...answer?.(call),
            }))
          );
        },
      },
    },
  };
  const errors: unknown[] = [];
  const run = await createRemoteSdkRun({
    config,
    identity,
    remote: {
      url: `ws://127.0.0.1:${(server.address() as AddressInfo).port}`,
      secret,
      onError: (error) => errors.push(error),
    },
    ...(resume != null && { resumeState: { content: [], steps: [], pause } }),
  });
  const options = {
    version: 'v2' as const,
    configurable: { thread_id: identity.conversationId },
  };
  const settled = await (
    resume == null
      ? run.processStream({ messages: [] }, options)
      : run.resume(resume, options)
  ).then(
    () => undefined,
    (error: Error) => error
  );
  if (failure != null) throw failure;
  return { ran, judged, denied, deniedTo, errors, failed: settled };
}

const deny: Judge = () => ({ decision: 'deny', reason: 'Not that one' });
const ask: Judge = () => ({ decision: 'ask' });
const allow: Judge = () => ({ decision: 'allow' });
const denyOnly =
  (id: string): Judge =>
  ({ toolInput }) =>
    toolInput.id === id ? { decision: 'deny', reason: 'Not that one' } : {};

const shown = (args: Args = reference): RemoteSdkResumeState['pause'] => ({
  type: 'tool_approval',
  action_requests: [{ tool_call_id: CALL, name: TOOL, arguments: args }],
  review_configs: [
    {
      tool_call_id: CALL,
      action_name: TOOL,
      allowed_decisions: ['approve', 'edit', 'reject', 'respond'],
    },
  ],
});
const question: ToolInputInterruptPayload = {
  type: 'tool_input',
  id: 'pause-1',
  requests: [
    {
      tool_call_id: CALL,
      name: TOOL,
      arguments: reference,
      request: { question: 'Sure?' },
      round: 1,
    },
  ],
};

describe('host rules for the calls of a worker', () => {
  it('runs a call the host allowed, and judges it once', async () => {
    const { ran, judged } = await play(
      async ({ ask, send }) => {
        await ask(reference);
        expect(await send(reference)).toMatchObject({ status: 'success' });
      },
      { judge: allow }
    );
    expect(ran).toEqual([reference]);
    expect(judged).toHaveLength(1);
  });

  it('runs calls as they are without rules', async () => {
    const { ran } = await play(async ({ send }) => {
      await send(reference);
    });
    expect(ran).toEqual([reference]);
  });

  it('judges a call it was not asked about', async () => {
    const { ran, denied, errors } = await play(
      async ({ send }) => {
        expect(await send(reference)).toEqual({
          toolCallId: CALL,
          status: 'error',
          content: '',
          errorMessage: 'Blocked: Not that one',
        });
      },
      { judge: deny }
    );
    expect(ran).toEqual([]);
    expect(denied).toEqual(['Not that one']);
    expect(errors).toHaveLength(1);
  });

  it('refuses a call the host denied', async () => {
    const { ran, judged } = await play(
      async ({ ask, send }) => {
        await ask(reference);
        expect(await send(reference)).toMatchObject({ status: 'error' });
      },
      { judge: deny }
    );
    expect(ran).toEqual([]);
    expect(judged).toHaveLength(1);
  });

  it.each([
    ['other arguments', { id: 'b' }, undefined],
    ['another call id', { id: 'b' }, { id: 'call-2' }],
  ])('judges a call again that comes with %s', async (_name, args, changes) => {
    const { ran, judged } = await play(
      async ({ ask, send }) => {
        await ask(reference);
        expect(await send(args, changes)).toMatchObject({ status: 'error' });
      },
      { judge: denyOnly('b') }
    );
    expect(ran).toEqual([]);
    expect(judged).toEqual([reference, args]);
  });

  it('judges a second call with the same id again', async () => {
    let count = 0;
    const { ran } = await play(
      async ({ ask, send }) => {
        await ask(reference);
        await send(reference);
        expect(await send(reference)).toMatchObject({ status: 'error' });
      },
      { judge: () => (count++ ? { decision: 'deny' } : {}) }
    );
    expect(ran).toEqual([reference]);
  });

  it.each([
    ['a subagent', { agentId: 'other' }],
    ['another agent', { executingAgentId: 'other' }],
    ['no agent by name', { executingAgentId: undefined }],
  ])(
    'judges a call again that was asked about for %s',
    async (_name, changes) => {
      const { ran } = await play(
        async ({ ask, send }) => {
          await ask(reference, 'ordinary', changes);
          expect(await send(reference)).toMatchObject({ status: 'error' });
        },
        {
          judge: ({ agentId, executingAgentId }) =>
            agentId === undefined && executingAgentId === identity.agentId
              ? { decision: 'deny' }
              : {},
        }
      );
      expect(ran).toEqual([]);
    }
  );

  it('tells the hooks of a refused call which agent made it, as for its own calls', async () => {
    const { deniedTo } = await play(({ send }) => send(reference), {
      judge: () => ({ decision: 'deny' }),
    });
    expect(deniedTo).toEqual([[undefined, identity.agentId]]);
  });

  it('accepts arguments that only take the types of the schema', async () => {
    const { ran, judged } = await play(
      async ({ ask, send }) => {
        await ask({ id: 'a', count: '2' });
        await send({ count: 2, id: 'a' });
      },
      { judge: allow }
    );
    expect(ran).toEqual([{ id: 'a', count: 2 }]);
    expect(judged).toHaveLength(1);
  });

  it('holds a call to the rewrite of a rule', async () => {
    const judge: Judge = ({ toolInput }) =>
      toolInput.id === 'a' ? { updatedInput: { id: 'safe' } } : {};
    const kept = await play(
      async ({ ask, send }) => {
        await ask(reference);
        await send({ id: 'safe' });
      },
      { judge }
    );
    expect(kept.ran).toEqual([{ id: 'safe' }]);
    expect(kept.judged).toHaveLength(1);
    const dropped = await play(
      async ({ ask, send }) => {
        await ask(reference);
        await send(reference);
      },
      { judge }
    );
    expect(dropped.ran).toEqual([{ id: 'safe' }]);
  });

  it('counts the answers of both phases', async () => {
    const asked = await play(
      async ({ ask, send }) => {
        await ask(reference, 'ordinary');
        await ask(reference, 'final');
        expect(await send(reference)).toMatchObject({ status: 'error' });
      },
      { judge: allow, final: deny }
    );
    expect(asked.ran).toEqual([]);
    expect(asked.judged).toHaveLength(2);
    const skipped = await play(
      async ({ ask, send }) => {
        await ask(reference, 'ordinary');
        expect(await send(reference)).toMatchObject({ status: 'error' });
      },
      { judge: allow, final: deny }
    );
    expect(skipped.ran).toEqual([]);
    const swapped = await play(
      async ({ ask, send }) => {
        await ask({ id: 'b' }, 'ordinary');
        await ask(reference, 'final');
        expect(await send(reference)).toMatchObject({ status: 'error' });
      },
      { judge: denyOnly('a'), final: allow }
    );
    expect(swapped.ran).toEqual([]);
  });

  it('picks the rules by the tool, whatever the worker says', async () => {
    const { ran, judged } = await play(
      async ({ ask, send }) => {
        await ask(reference, 'ordinary', {}, 'other');
        expect(await send(reference)).toMatchObject({ status: 'error' });
      },
      { judge: deny }
    );
    expect(ran).toEqual([]);
    expect(judged).toHaveLength(1);
  });

  it('does not take an unknown phase for the last one', async () => {
    const { ran } = await play(
      async ({ ask, send }) => {
        await ask(reference, 'other');
        expect(await send(reference)).toMatchObject({ status: 'error' });
      },
      { judge: allow, final: deny }
    );
    expect(ran).toEqual([]);
  });

  it('judges a call once when a rule changes its copy of the arguments', async () => {
    const { ran, judged } = await play(
      async ({ ask, send }) => {
        await ask(reference);
        await send(reference);
      },
      {
        judge: ({ toolInput }) => {
          toolInput.id = 'changed';
          return {};
        },
      }
    );
    expect(ran).toEqual([reference]);
    expect(judged).toHaveLength(1);
  });

  it('refuses a call whose rule fails', async () => {
    const { ran } = await play(
      async ({ send }) => {
        expect(await send(reference)).toMatchObject({ status: 'error' });
      },
      {
        judge: () => {
          throw new Error('broken');
        },
      }
    );
    expect(ran).toEqual([]);
  });

  it('refuses a call that waits for an approval', async () => {
    const { ran } = await play(
      async ({ ask, send }) => {
        await ask(reference);
        expect(await send(reference)).toMatchObject({ status: 'error' });
      },
      { judge: ask, humanInTheLoop: { enabled: true } }
    );
    expect(ran).toEqual([]);
  });
});

describe('answers of a person to the calls of a worker', () => {
  const humanInTheLoop = { enabled: true };
  const review = async ({ ask, send }: Worker): Promise<void> => {
    await ask(reference);
    await send(reference);
  };

  it.each([
    ['by call id', { [CALL]: { type: 'approve' } }, shown()],
    [
      'by call id, without the pause',
      { [CALL]: { type: 'approve' } },
      undefined,
    ],
    ['by position', [{ type: 'approve' }], shown()],
    ['by position, without the pause', [{ type: 'approve' }], undefined],
    [
      'by interrupt id',
      { '0123456789abcdef0123456789abcdef': { [CALL]: { type: 'approve' } } },
      shown(),
    ],
  ])('runs an approved call once, %s', async (_name, resume, pause) => {
    const { ran } = await play(
      async (worker) => {
        await review(worker);
        await review(worker);
      },
      { judge: ask, humanInTheLoop, resume, pause }
    );
    expect(ran).toEqual([reference]);
  });

  it.each<[string, RemoteSdkResumeState['pause']]>([
    [
      'a plain question',
      { type: 'ask_user_question', question: { question: 'Which one?' } },
    ],
    [
      'an approval without calls',
      { type: 'tool_approval', action_requests: [], review_configs: [] },
    ],
  ])('takes no approval from the answer to %s', async (_name, pause) => {
    for (const resume of [{ answer: 'b' }, [{ type: 'approve' }]]) {
      const { ran, failed } = await play(review, {
        judge: ask,
        humanInTheLoop,
        resume,
        pause,
      });
      expect(failed).toBeUndefined();
      expect(ran).toEqual([]);
    }
  });

  it('finds the edited call in a list, whichever call is judged first', async () => {
    const edited = { ...reference, count: 7 };
    const { ran } = await play(
      async ({ ask, send }) => {
        await ask(edited, 'ordinary', { toolUseId: 'call-b' });
        await Promise.all([
          send(reference, { id: 'call-a' }),
          send(edited, { id: 'call-b' }),
        ]);
        expect(await send(reference, { id: 'call-c' })).toMatchObject({
          status: 'error',
        });
      },
      {
        judge: ask,
        humanInTheLoop,
        resume: [{ type: 'approve' }, { type: 'edit', updatedInput: edited }],
      }
    );
    expect(ran).toHaveLength(2);
    expect(ran).toEqual(expect.arrayContaining([reference, edited]));
  });

  it('runs an approved call that the rules allow by now', async () => {
    const { ran } = await play(review, {
      judge: allow,
      humanInTheLoop,
      resume: { [CALL]: { type: 'approve' } },
      pause: shown(),
    });
    expect(ran).toEqual([reference]);
  });

  it('refuses an approved call that the rules deny by now', async () => {
    const { ran } = await play(review, {
      judge: deny,
      humanInTheLoop,
      resume: { [CALL]: { type: 'approve' } },
      pause: shown(),
    });
    expect(ran).toEqual([]);
  });

  it.each([ask, allow])(
    'refuses other arguments than the person saw',
    async (judge) => {
      const { ran } = await play(review, {
        judge,
        humanInTheLoop,
        resume: { [CALL]: { type: 'approve' } },
        pause: shown({ id: 'b' }),
      });
      expect(ran).toEqual([]);
    }
  );

  it.each([
    [{ type: 'reject' }, ask],
    [{ type: 'reject' }, allow],
    [{ type: 'respond', responseText: 'No.' }, allow],
  ])('does not run a call answered with %j', async (decision, judge) => {
    const { ran } = await play(review, {
      judge,
      humanInTheLoop,
      resume: { [CALL]: decision },
      pause: shown(),
    });
    expect(ran).toEqual([]);
  });

  it('runs an edited call with the edited arguments only', async () => {
    const options = {
      judge: ask,
      humanInTheLoop,
      resume: { [CALL]: { type: 'edit', updatedInput: { id: 'b' } } },
      pause: shown(),
    };
    const edited = await play(async ({ ask, send }) => {
      await ask(reference);
      await ask({ id: 'b' });
      await send({ id: 'b' });
    }, options);
    expect(edited.ran).toEqual([{ id: 'b' }]);
    expect((await play(review, options)).ran).toEqual([]);
  });

  it('runs an edited call with the rewrite of a rule', async () => {
    const { ran } = await play(
      async ({ ask, send }) => {
        await ask(reference);
        await ask({ id: 'b' });
        await send({ id: 'safe' });
      },
      {
        judge: ({ toolInput }) =>
          toolInput.id === 'b'
            ? { decision: 'ask', updatedInput: { id: 'safe' } }
            : { decision: 'ask' },
        humanInTheLoop,
        resume: { [CALL]: { type: 'edit', updatedInput: { id: 'b' } } },
        pause: shown(),
      }
    );
    expect(ran).toEqual([{ id: 'safe' }]);
  });

  it('does not take the approval of another call', async () => {
    const { ran } = await play(review, {
      judge: ask,
      humanInTheLoop,
      resume: { 'call-2': { type: 'approve' } },
      pause: shown(),
    });
    expect(ran).toEqual([]);
  });

  it('sends an answered call again, with that answer only', async () => {
    const answered = (answer: Args) =>
      play(
        async ({ ask, send }) => {
          await ask(reference);
          await send(reference, { inputResponse: { answer, round: 1 } });
        },
        {
          judge: ask,
          humanInTheLoop,
          resume: {
            type: 'tool_input',
            id: question.id,
            answers: { [CALL]: { ok: 'no' } },
          },
          pause: question,
        }
      );
    expect((await answered({ ok: 'no' })).ran).toEqual([reference]);
    expect((await answered({ ok: 'yes' })).ran).toEqual([]);
  });

  it('pauses only for a question that a tool of the host asked', async () => {
    const pause = {
      interrupt: { interruptId: 'i', threadId: 'thread', payload: question },
    };
    const real = await play(
      async ({ send }) => {
        await send(reference);
        return pause;
      },
      {
        humanInTheLoop,
        answer: () => ({
          status: 'error',
          inputRequired: { request: { question: 'Sure?' } },
        }),
      }
    );
    expect(real.failed).toBeUndefined();
    const invented = await play(async () => pause, { humanInTheLoop });
    expect(invented.failed?.message).toBe('SDK runtime execution failed');
  });

  it.each([
    ['now', undefined],
    ['before the run went on', question],
  ])(
    'pauses only with the words of the tool, asked %s',
    async (_name, earlier) => {
      const ask = async (words: string) => {
        const [request] = question.requests;
        const payload = {
          ...question,
          requests: [{ ...request, request: { question: words } }],
        };
        const { failed } = await play(
          async ({ send }) => {
            if (!earlier) await send(reference);
            return {
              interrupt: { interruptId: 'i', threadId: 'thread', payload },
            };
          },
          {
            humanInTheLoop,
            ...(earlier && { resume: {}, pause: earlier }),
            answer: () => ({
              status: 'error',
              inputRequired: {
                request: { question: 'Sure?', hint: undefined },
              },
            }),
          }
        );
        return failed?.message;
      };
      expect(await ask('Sure?')).toBeUndefined();
      expect(await ask('Your password?')).toBe('SDK runtime execution failed');
    }
  );

  it.each([
    ['Sure?', 'SDK runtime execution failed'],
    ['Really sure?', undefined],
  ])('pauses with the latest question of a tool: %s', async (words, error) => {
    const questions = ['Sure?', 'Really sure?'];
    const { failed } = await play(
      async ({ send }) => {
        await send(reference);
        await send(reference);
        const payload = {
          ...question,
          requests: question.requests.map((request) => ({
            ...request,
            request: { question: words },
          })),
        };
        return { interrupt: { interruptId: 'i', threadId: 'thread', payload } };
      },
      {
        humanInTheLoop,
        answer: () => ({
          status: 'error',
          inputRequired: { request: { question: questions.shift() } },
        }),
      }
    );
    expect(failed?.message).toBe(error);
  });
});

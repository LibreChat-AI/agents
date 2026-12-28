import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { AIMessage } from '@langchain/core/messages';
import { describe, it, expect, jest, afterEach } from '@jest/globals';
import {
  END,
  START,
  Command,
  MemorySaver,
  StateGraph,
  MessagesAnnotation,
} from '@langchain/langgraph';
import type { PreToolUseHookOutput } from '@/hooks';
import type * as t from '@/types';
import * as events from '@/utils/events';
import { HookRegistry } from '@/hooks';
import { ToolNode } from '../ToolNode';

/** The arguments each call ran with, whether the node or the host ran it. */
function recordRuns(): unknown[] {
  const ran: unknown[] = [];
  jest
    .spyOn(events, 'safeDispatchCustomEvent')
    .mockImplementation(async (event, data) => {
      if (event !== 'on_tool_execute') {
        return;
      }
      const { toolCalls, resolve } = data as t.ToolExecuteBatchRequest;
      resolve(
        toolCalls.map(({ id, args }) => {
          ran.push(args);
          return { toolCallId: id, content: 'STORED', status: 'success' };
        })
      );
    });
  return ran;
}

function createNode(
  direct: boolean,
  ran: unknown[],
  hookRegistry: HookRegistry,
  approvals = true
): ToolNode {
  return new ToolNode({
    tools: [
      tool(
        async (args) => {
          ran.push(args);
          return 'STORED';
        },
        { name: 'echo', schema: z.object({ command: z.string() }) }
      ),
    ],
    agentId: 'agent',
    eventDrivenMode: true,
    ...(direct && { directToolNames: new Set(['echo']) }),
    toolCallStepIds: new Map([
      ['a', 'step_a'],
      ['b', 'step_b'],
    ]),
    toolOutputReferences: { enabled: true },
    humanInTheLoop: { enabled: approvals },
    hookRegistry,
  });
}

const callMessage = (id: string, command: string): AIMessage =>
  new AIMessage({
    content: '',
    tool_calls: [{ id, name: 'echo', args: { command } }],
  });

describe.each([
  { path: 'direct', direct: true },
  { path: 'event', direct: false },
])('final PreToolUse hooks ($path)', ({ direct }) => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('see the arguments the call runs with', async () => {
    const ran = recordRuns();
    const seen: unknown[] = [];
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      final: true,
      hooks: [
        async ({ toolInput }): Promise<PreToolUseHookOutput> => {
          seen.push(structuredClone(toolInput));
          return {};
        },
      ],
    });
    hooks.register('PreToolUse', {
      hooks: [
        async ({ toolUseId }): Promise<PreToolUseHookOutput> =>
          toolUseId === 'b'
            ? { updatedInput: { command: 'cat {{tool0turn0}}' } }
            : {},
      ],
    });
    const node = createNode(direct, ran, hooks);
    const config = { configurable: { run_id: 'run' } };
    await node.invoke({ messages: [callMessage('a', 'first')] }, config);
    await node.invoke({ messages: [callMessage('b', 'second')] }, config);
    expect(ran).toEqual([{ command: 'first' }, { command: 'cat STORED' }]);
    expect(seen).toEqual(ran);
  });

  it('see what a person made of the call, and what a hook made of that', async () => {
    const ran = recordRuns();
    const seen: unknown[] = [];
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      final: true,
      hooks: [
        async ({ toolInput }): Promise<PreToolUseHookOutput> => {
          seen.push(toolInput.command);
          return toolInput.command === 'EDITED'
            ? { decision: 'deny', reason: 'not this one' }
            : {};
        },
      ],
    });
    hooks.register('PreToolUse', {
      hooks: [
        async ({ toolInput }): Promise<PreToolUseHookOutput> => ({
          decision: 'ask',
          updatedInput: { command: String(toolInput.command).toUpperCase() },
        }),
      ],
    });
    const graph = new StateGraph(MessagesAnnotation)
      .addNode('agent', () => ({ messages: [callMessage('a', 'original')] }))
      .addNode('tools', createNode(direct, ran, hooks))
      .addEdge(START, 'agent')
      .addEdge('agent', 'tools')
      .addEdge('tools', END)
      .compile({ checkpointer: new MemorySaver() });
    const config = { configurable: { thread_id: `final-${direct}` } };
    await graph.invoke({ messages: [] }, config);
    const { messages } = await graph.invoke(
      new Command({
        resume: [{ type: 'edit', updatedInput: { command: 'edited' } }],
      }),
      config
    );
    expect(messages.at(-1)?.content).toContain('not this one');
    expect(new Set(seen)).toEqual(new Set(['ORIGINAL', 'EDITED']));
    expect(ran).toEqual([]);
  });

  const unprepared = (): Record<string, unknown> => ({
    get command(): string {
      throw new Error('not readable');
    },
  });
  const uncopied = (): Record<string, unknown> => ({
    command: 'rewritten',
    extra: (): void => undefined,
  });

  it.each([
    ['prepared', false, unprepared],
    ['prepared', true, unprepared],
    ['copied', false, uncopied],
    ['copied', true, uncopied],
  ])(
    'refuse a call that cannot be %s for them (edited by a person: %s)',
    async (_name, edited, rewrite) => {
      jest.spyOn(console, 'warn').mockImplementation(() => undefined);
      const ran = recordRuns();
      const guard = jest.fn(async (): Promise<PreToolUseHookOutput> => ({}));
      const hooks = new HookRegistry();
      hooks.register('PreToolUse', { final: true, hooks: [guard] });
      hooks.register('PreToolUse', {
        hooks: [
          async ({ toolInput }): Promise<PreToolUseHookOutput> =>
            edited && toolInput.command === 'original'
              ? { decision: 'ask' }
              : { updatedInput: rewrite() },
        ],
      });
      const graph = new StateGraph(MessagesAnnotation)
        .addNode('agent', () => ({ messages: [callMessage('a', 'original')] }))
        .addNode('tools', createNode(direct, ran, hooks, edited))
        .addEdge(START, 'agent')
        .addEdge('agent', 'tools')
        .addEdge('tools', END)
        .compile({ checkpointer: new MemorySaver() });
      const config = { configurable: { thread_id: 'refused' } };
      let state = await graph.invoke({ messages: [] }, config);
      const asked = guard.mock.calls.length;
      if (edited) {
        state = await graph.invoke(
          new Command({
            resume: [{ type: 'edit', updatedInput: { command: 'edited' } }],
          }),
          config
        );
      }
      expect(state.messages.at(-1)?.content).toContain(
        'The final arguments could not be checked'
      );
      expect(asked).toBe(edited ? 1 : 0);
      expect(ran).toEqual([]);
    }
  );
});

describe.each([
  { path: 'direct', direct: true },
  { path: 'event', direct: false },
])('PreToolUse hooks on edited arguments ($path)', ({ direct }) => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  type Answer = () => PreToolUseHookOutput;
  const ask: Answer = () => ({ decision: 'ask', reason: 'please confirm' });
  const failed: Answer = () => ({ decision: 'ask', failed: true });
  const allowed: Answer = () => ({ decision: 'allow', failed: true });
  const broken: Answer = () => {
    throw new Error('not reachable');
  };
  const edit = { type: 'edit', updatedInput: { command: 'edited' } };
  const unchecked = 'The edited arguments could not be checked';

  /** The hooks ask about the call as the model wrote it, and answer `answers` once it is edited. */
  async function resume(
    answers: Answer[],
    decision: object,
    first: Answer = ask
  ): Promise<{ ran: unknown[]; content: unknown }> {
    jest.spyOn(console, 'warn').mockImplementation(() => undefined);
    const ran = recordRuns();
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      hooks: answers.map(
        (answer) =>
          async ({ toolInput }): Promise<PreToolUseHookOutput> =>
            toolInput.command === 'original' ? first() : answer()
      ),
    });
    const graph = new StateGraph(MessagesAnnotation)
      .addNode('agent', () => ({ messages: [callMessage('a', 'original')] }))
      .addNode('tools', createNode(direct, ran, hooks))
      .addEdge(START, 'agent')
      .addEdge('agent', 'tools')
      .addEdge('tools', END)
      .compile({ checkpointer: new MemorySaver() });
    const config = { configurable: { thread_id: 'edited' } };
    await graph.invoke({ messages: [] }, config);
    expect(ran).toEqual([]);
    const { messages } = await graph.invoke(
      new Command({ resume: [decision] }),
      config
    );
    return { ran, content: messages.at(-1)?.content };
  }

  it.each([
    ['asks because it failed', [failed]],
    ['asks because it failed, after one that asks', [ask, failed]],
    ['throws', [broken]],
    ['throws, beside one that asks', [ask, broken]],
  ])('refuse the call when one %s', async (_name, answers) => {
    const { ran, content } = await resume(answers, edit);
    expect(content).toContain(unchecked);
    expect(ran).toEqual([]);
  });

  it('keep the reason of a hook that denies the call', async () => {
    const deny: Answer = () => ({ decision: 'deny', reason: 'not this one' });
    const { ran, content } = await resume([failed, deny], edit);
    expect(content).toContain('not this one');
    expect(ran).toEqual([]);
  });

  it.each([
    ['asks', [ask]],
    ['allows the call although it failed', [allowed]],
  ])('run the call when one %s', async (_name, answers) => {
    const { ran } = await resume(answers, edit);
    expect(ran).toEqual([{ command: 'edited' }]);
  });

  it('run the call as shown when a person approves it after a failure', async () => {
    const { ran } = await resume([ask], { type: 'approve' }, failed);
    expect(ran).toEqual([{ command: 'original' }]);
  });
});

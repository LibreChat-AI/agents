import { z } from 'zod';
import { join } from 'node:path';
import { readFileSync } from 'node:fs';
import { tool } from '@langchain/core/tools';
import { MemorySaver } from '@langchain/langgraph';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import { FakeListChatModel } from '@langchain/core/utils/testing';
import { BaseCallbackHandler } from '@langchain/core/callbacks/base';
import {
  AIMessageChunk,
  BaseMessage,
  HumanMessage,
  ToolMessage,
} from '@langchain/core/messages';
import type * as t from '@/types';
import { Constants, Providers } from '@/common';
import { askUserQuestion } from '@/hitl';
import { HookRegistry } from '@/hooks';
import { Run } from '@/run';

type SavedCheckpoint = [string, string, string | null | undefined];
type Call = { name: string; args: Record<string, unknown> };

/** Each agent calls its scripted tools once, then answers with its own name. */
class ScriptedModel extends FakeListChatModel {
  private readonly owners: Map<string, string>;
  constructor(
    private readonly script: Record<string, Call[]>,
    private readonly calls: string[]
  ) {
    const owners = new Map<string, string>();
    const capture = BaseCallbackHandler.fromMethods({
      handleChatModelStart(_m, _i, runId, _p, _e, _t, metadata) {
        if (typeof metadata?.activeAgentId === 'string')
          owners.set(runId, metadata.activeAgentId);
      },
    });
    capture.awaitHandlers = true;
    super({ responses: ['unused'], callbacks: [capture] });
    this.owners = owners;
  }
  override async *_streamResponseChunks(
    ...args: Parameters<FakeListChatModel['_streamResponseChunks']>
  ): ReturnType<FakeListChatModel['_streamResponseChunks']> {
    const owner = this.owners.get(args[2]?.runId ?? '') ?? 'unknown';
    this.calls.push(owner);
    const script = this.script[owner] ?? [];
    const done = args[0].some(
      (message) =>
        message._getType() === 'tool' &&
        script.some(({ name }) => name === (message as ToolMessage).name)
    );
    const message =
      script.length === 0 || done
        ? new AIMessageChunk(`${owner} complete`)
        : new AIMessageChunk({
          content: '',
          tool_call_chunks: script.map((call, index) => ({
            name: call.name,
            args: JSON.stringify(call.args),
            id: `${owner}-${index}`,
            index,
            type: 'tool_call_chunk' as const,
          })),
        });
    yield new ChatGenerationChunk({ text: String(message.content), message });
  }
}

const agent = (
  agentId: string,
  extra: Pick<
    Partial<t.AgentInputs>,
    'graphTools' | 'subagentConfigs' | 'maxSubagentDepth'
  > = {}
): t.AgentInputs => ({
  agentId,
  provider: Providers.OPENAI,
  clientOptions: { modelName: agentId, apiKey: 'unused' },
  instructions: agentId,
  ...extra,
});

const config = (thread: string) => ({
  configurable: { thread_id: thread, user_id: 'user' },
  version: 'v2' as const,
  streamMode: 'values',
});

const count = (list: string[], item: string): number =>
  list.filter((entry) => entry === item).length;

/**
 * Keeps the two values that LangGraph 1.4 cannot read in their old form, as a
 * host does that wants to be able to go back.
 */
class OldFormSaver extends MemorySaver {
  override put(
    ...[config, checkpoint, metadata]: Parameters<MemorySaver['put']>
  ): ReturnType<MemorySaver['put']> {
    const tasks = checkpoint.channel_values.__pregel_tasks;
    const channel_values = {
      ...checkpoint.channel_values,
      ...(Array.isArray(tasks) ? { __pregel_tasks: [[], tasks] } : {}),
    };
    return super.put(config, { ...checkpoint, channel_values }, metadata);
  }
  override putWrites(
    ...[config, writes, ...rest]: Parameters<MemorySaver['putWrites']>
  ): ReturnType<MemorySaver['putWrites']> {
    const old = writes.map(([channel, value]): (typeof writes)[number] => [
      channel,
      channel === '__interrupt__' && Array.isArray(value) && value.length === 1
        ? value[0]
        : value,
    ]);
    return super.putWrites(config, old, ...rest);
  }
}

async function savedTexts(
  saver: MemorySaver,
  thread: string
): Promise<string[]> {
  const tuple = await saver.getTuple({ configurable: { thread_id: thread } });
  const messages = (tuple?.checkpoint.channel_values.messages ??
    []) as BaseMessage[];
  return messages.map((message) => String(message.content));
}

async function savedQuestionIds(
  saver: MemorySaver,
  thread: string
): Promise<string[]> {
  const tuple = await saver.getTuple({ configurable: { thread_id: thread } });
  const writes = tuple?.pendingWrites ?? [];
  /** A finished agent keeps its old question next to its result. */
  const finished = new Set(
    writes.filter(([, channel]) => channel === 'messages').map(([id]) => id)
  );
  return writes
    .filter(([id, channel]) => channel === '__interrupt__' && !finished.has(id))
    .flatMap(([, , value]) => value as { id: string } | Array<{ id: string }>)
    .map(({ id }) => id);
}

/** Values are kept as the JSON text that the saver stored. */
function loadSaver(file: string): MemorySaver {
  const bytes = (text: string): Uint8Array => new TextEncoder().encode(text);
  const saved = JSON.parse(
    readFileSync(join(__dirname, 'fixtures', file), 'utf8')
  ) as {
    storage: Record<string, Record<string, Record<string, SavedCheckpoint>>>;
    writes: Record<string, Record<string, [string, string, string]>>;
  };
  const saver = new MemorySaver();
  for (const [thread, namespaces] of Object.entries(saved.storage)) {
    saver.storage[thread] = {};
    for (const [ns, checkpoints] of Object.entries(namespaces)) {
      saver.storage[thread][ns] = {};
      for (const [id, [checkpoint, metadata, parent]] of Object.entries(
        checkpoints
      ))
        saver.storage[thread][ns][id] = [
          bytes(checkpoint),
          bytes(metadata),
          parent ?? undefined,
        ];
    }
  }
  for (const [key, writes] of Object.entries(saved.writes)) {
    saver.writes[key] = {};
    for (const [index, [task, channel, value]] of Object.entries(writes))
      saver.writes[key][index] = [task, channel, bytes(value)];
  }
  return saver;
}

function ask(name: string, answers: unknown[]) {
  return tool(
    async () => {
      const answer = askUserQuestion({ question: `${name}?` });
      answers.push(answer);
      return `${name} heard ${JSON.stringify(answer)}`;
    },
    { name, description: 'Ask', schema: z.object({}) }
  );
}

describe('parallel agents that wait for an answer', () => {
  function harness(saver = new MemorySaver()) {
    const calls: string[] = [];
    const answers: unknown[] = [];
    const effect = jest.fn(async () => 'effect done');
    const build = async (): Promise<Run<t.IState>> => {
      const run = await Run.create<t.IState>({
        runId: `pause-${Math.random()}`,
        humanInTheLoop: { enabled: true },
        skipCleanup: true,
        returnContent: true,
        graphConfig: {
          type: 'multi-agent',
          entryAgentId: 'entry',
          compileOptions: { checkpointer: saver },
          agents: [
            agent('entry'),
            agent('quick', {
              graphTools: [
                tool(effect, {
                  name: 'effect',
                  description: 'Work',
                  schema: z.object({}),
                }),
              ],
            }),
            agent('left', { graphTools: [ask('ask_left', answers)] }),
            agent('right', { graphTools: [ask('ask_right', answers)] }),
            agent('result'),
          ],
          edges: [
            {
              from: 'entry',
              to: ['quick', 'left', 'right'],
              edgeType: 'direct',
            },
            {
              from: ['quick', 'left', 'right'],
              to: 'result',
              edgeType: 'direct',
            },
          ],
        },
      });
      run.Graph!.overrideModel = new ScriptedModel(
        {
          quick: [{ name: 'effect', args: {} }],
          left: [{ name: 'ask_left', args: {} }],
          right: [{ name: 'ask_right', args: {} }],
        },
        calls
      );
      return run;
    };
    return { build, calls, answers, effect, saver };
  }

  test.each([
    { rebuilt: false, Saver: MemorySaver },
    { rebuilt: true, Saver: MemorySaver },
    { rebuilt: true, Saver: OldFormSaver },
  ])(
    'takes the answers one by one and keeps finished work once, rebuilt=$rebuilt $Saver.name',
    async ({ rebuilt, Saver }) => {
      const h = harness(new Saver());
      let run = await h.build();
      await run.processStream(
        { messages: [new HumanMessage('Hi')] },
        config('one-by-one')
      );
      for (const left of [2, 1]) {
        const pending = run.getInterrupt()?.pendingInterrupts ?? [];
        expect(pending).toHaveLength(left);
        if (rebuilt) run = await h.build();
        await run.resume(
          { [pending[0].interruptId]: { answer: `answer ${left}` } },
          config('one-by-one')
        );
      }
      expect(run.getInterrupt()).toBeUndefined();
      expect(h.answers).toEqual([
        { answer: 'answer 2' },
        { answer: 'answer 1' },
      ]);
      expect(h.effect).toHaveBeenCalledTimes(1);
      expect(count(h.calls, 'entry')).toBe(1);
      expect(count(h.calls, 'quick')).toBe(2);
      expect(count(h.calls, 'left')).toBe(2);
      expect(count(h.calls, 'right')).toBe(2);
      expect(count(h.calls, 'result')).toBe(1);
      const texts = await savedTexts(h.saver, 'one-by-one');
      for (const id of ['entry', 'quick', 'left', 'right', 'result'])
        expect(count(texts, `${id} complete`)).toBe(1);
      expect(count(texts, 'effect done')).toBe(1);
    }
  );

  /** Saved by 4.2.38 on LangGraph 1.4.8, before and after the first answer. */
  test.each([
    { file: 'paused-langgraph-1.4.8.json', left: 2 },
    { file: 'paused-langgraph-1.4.8-answered.json', left: 1 },
  ])('continues a run saved in $file', async ({ file, left }) => {
    const h = harness(loadSaver(file));
    let run!: Run<t.IState>;
    let ids = await savedQuestionIds(h.saver, 'one-by-one');
    for (let remaining = left; remaining > 0; remaining--) {
      expect(ids).toHaveLength(remaining);
      run = await h.build();
      await run.resume(
        { [ids[0]]: { answer: `answer ${remaining}` } },
        config('one-by-one')
      );
      ids = (run.getInterrupt()?.pendingInterrupts ?? []).map(
        ({ interruptId }) => interruptId
      );
    }
    expect(run.getInterrupt()).toBeUndefined();
    expect(h.answers).toHaveLength(left);
    expect(h.effect).not.toHaveBeenCalled();
    expect(h.calls).toHaveLength(left + 1);
    const texts = await savedTexts(h.saver, 'one-by-one');
    for (const id of ['entry', 'quick', 'left', 'right', 'result'])
      expect(count(texts, `${id} complete`)).toBe(1);
    expect(count(texts, 'effect done')).toBe(1);
  });
});

describe('two subagents called in one message', () => {
  test('both questions are reported and can be answered one by one', async () => {
    const saver = new MemorySaver();
    const calls: string[] = [];
    const answers: unknown[] = [];
    const script = {
      parent: ['one', 'two'].map((type) => ({
        name: Constants.SUBAGENT,
        args: { description: 'Ask', subagent_type: type },
      })),
      one: [{ name: 'ask_one', args: {} }],
      two: [{ name: 'ask_two', args: {} }],
    };
    const build = async (): Promise<Run<t.IState>> => {
      const run = await Run.create<t.IState>({
        runId: `pause-${Math.random()}`,
        humanInTheLoop: { enabled: true },
        skipCleanup: true,
        returnContent: true,
        graphConfig: {
          type: 'standard',
          compileOptions: { checkpointer: saver },
          agents: [
            agent('parent', {
              maxSubagentDepth: 1,
              subagentConfigs: ['one', 'two'].map((type) => ({
                type,
                name: type,
                description: type,
                agentInputs: agent(type, {
                  graphTools: [ask(`ask_${type}`, answers)],
                }),
              })),
            }),
          ],
        },
      });
      run.Graph!.overrideModel = new ScriptedModel(script, calls);
      run.Graph!.setSubagentModelOverride(new ScriptedModel(script, calls));
      return run;
    };
    let run = await build();
    await run.processStream(
      { messages: [new HumanMessage('Hi')] },
      config('two-subagents')
    );
    const seen: number[] = [];
    for (let i = 0; i < 2; i++) {
      const pending = run.getInterrupt()?.pendingInterrupts ?? [];
      seen.push(pending.length);
      run = await build();
      await run.resume(
        { [pending[0].interruptId]: { answer: `answer ${i}` } },
        config('two-subagents')
      );
    }
    expect(run.getInterrupt()).toBeUndefined();
    expect(answers).toEqual([{ answer: 'answer 0' }, { answer: 'answer 1' }]);
    expect([count(calls, 'one'), count(calls, 'two')]).toEqual([2, 2]);
    expect(count(calls, 'parent')).toBe(2);
    expect(seen).toEqual([2, 1]);
  });
});

describe('a single waiting agent', () => {
  function build(hooks?: HookRegistry) {
    const calls: string[] = [];
    const answers: unknown[] = [];
    const slow = jest.fn(async () => 'slow done');
    const create = async (saver?: MemorySaver): Promise<Run<t.IState>> => {
      const run = await Run.create<t.IState>({
        runId: `single-${Math.random()}`,
        humanInTheLoop: { enabled: true },
        skipCleanup: true,
        returnContent: true,
        ...(hooks == null ? {} : { hooks }),
        graphConfig: {
          type: 'standard',
          ...(saver == null ? {} : { compileOptions: { checkpointer: saver } }),
          agents: [
            agent('solo', {
              graphTools: [
                ask('ask_solo', answers),
                tool(slow, {
                  name: 'work',
                  description: 'Work',
                  schema: z.object({}),
                }),
              ],
            }),
          ],
        },
      });
      run.Graph!.overrideModel = new ScriptedModel(
        { solo: [{ name: hooks == null ? 'ask_solo' : 'work', args: {} }] },
        calls
      );
      return run;
    };
    return { create, calls, answers, slow };
  }

  test.each([false, 0, '', null])('takes %j as an answer', async (value) => {
    const h = build();
    const saver = new MemorySaver();
    const run = await h.create(saver);
    await run.processStream(
      { messages: [new HumanMessage('Hi')] },
      config('falsy')
    );
    const next = await h.create(saver);
    await next.resume(value, config('falsy'));
    expect(next.getInterrupt()).toBeUndefined();
    expect(h.answers).toEqual([value]);
    expect(count(h.calls, 'solo')).toBe(2);
  });

  test.each([false, true])(
    'makes no further model call after a hook stops the run, checkpointer=%s',
    async (withSaver) => {
      const hooks = new HookRegistry();
      hooks.register('PostToolUse', {
        hooks: [
          async () => ({ preventContinuation: true, stopReason: 'enough' }),
        ],
      });
      const h = build(hooks);
      const run = await h.create(withSaver ? new MemorySaver() : undefined);
      await run.processStream(
        { messages: [new HumanMessage('Hi')] },
        config('halt')
      );
      expect(run.getHaltReason()).toBe('enough');
      await new Promise((resolve) => setTimeout(resolve, 500));
      expect(h.slow).toHaveBeenCalledTimes(1);
      expect(count(h.calls, 'solo')).toBe(1);
    }
  );

  describe('a save that fails while a hook stops the run', () => {
    class FailingSaver extends MemorySaver {
      saves = 0;
      broken = true;
      override async put(
        ...args: Parameters<MemorySaver['put']>
      ): ReturnType<MemorySaver['put']> {
        this.saves++;
        if (this.broken) throw new Error('The checkpoint was not saved');
        return super.put(...args);
      }
    }
    const stopping = (): HookRegistry => {
      const hooks = new HookRegistry();
      hooks.register('PostToolUse', {
        hooks: [
          async () => ({ preventContinuation: true, stopReason: 'enough' }),
        ],
      });
      return hooks;
    };

    test('is reported by the run', async () => {
      const saver = new FailingSaver();
      const run = await build(stopping()).create(saver);
      await expect(
        run.processStream(
          { messages: [new HumanMessage('Hi')] },
          config('failed-save')
        )
      ).rejects.toThrow('The checkpoint was not saved');
      expect(saver.saves).toBeGreaterThan(0);
      expect(run.getHaltReason()).toBe('enough');
    });

    test('does not make the next run of the same saver fail', async () => {
      const saver = new FailingSaver();
      const h = build(stopping());
      const input = { messages: [new HumanMessage('Hi')] };
      await expect(
        (await h.create(saver)).processStream(input, config('first'))
      ).rejects.toThrow('The checkpoint was not saved');
      saver.broken = false;
      const next = await h.create(saver);
      await next.processStream(input, config('second'));
      expect(next.getHaltReason()).toBe('enough');
    });
  });

  test('an error of the stream other than the stop itself is reported', async () => {
    const hooks = new HookRegistry();
    hooks.register('PostToolUse', {
      hooks: [
        async () => ({ preventContinuation: true, stopReason: 'enough' }),
      ],
    });
    const run = await build(hooks).create();
    const graph = run.graphRunnable!;
    const streamEvents = graph.streamEvents.bind(graph);
    jest.spyOn(graph, 'streamEvents').mockImplementation(((
      ...args: Parameters<typeof streamEvents>
    ) => {
      const stream = streamEvents(...args);
      const events = stream[Symbol.asyncIterator]();
      const close = events.return!.bind(events);
      events.return = async (): ReturnType<typeof close> => {
        await close().catch(() => undefined);
        throw new Error('The stream could not be closed');
      };
      return Object.assign(stream, { [Symbol.asyncIterator]: () => events });
    }) as typeof graph.streamEvents);
    await expect(
      run.processStream(
        { messages: [new HumanMessage('Hi')] },
        config('stream-error')
      )
    ).rejects.toThrow('The stream could not be closed');
  });
});

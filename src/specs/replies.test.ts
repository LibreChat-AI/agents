import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { MemorySaver } from '@langchain/langgraph';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import { FakeListChatModel } from '@langchain/core/utils/testing';
import {
  AIMessageChunk,
  HumanMessage,
  ToolMessage,
} from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { TOOL_BATCH_REPLAY_KEY } from '@/tools/toolBatchReplay';
import { stripRunStepResumeState } from '@/tools/runStepResume';
import { Constants, GraphEvents, Providers } from '@/common';
import { askUserQuestion, askUserQuestions } from '@/hitl';
import { HookRegistry } from '@/hooks';
import { Run } from '@/run';

type Plan = Record<string, string[][]>;
type Options = {
  nested?: 'child' | 'handoff';
  addressed?: boolean;
  guarded?: boolean | 'write';
  retry?: boolean;
  saver?: MemorySaver;
  event?: boolean;
  decisions?: t.ToolApprovalDecisionMap;
};

class RetrySaver extends MemorySaver {
  paused = Promise.withResolvers<void>();

  override async putWrites(...args: Parameters<MemorySaver['putWrites']>) {
    await super.putWrites(...args);
    if (args[1].some(([channel]) => channel === '__interrupt__')) {
      this.paused.resolve();
    }
  }
}

function chunk(id: string, index: number) {
  const call = (name: string, args: object) => ({
    name,
    id,
    index,
    type: 'tool_call_chunk' as const,
    args: JSON.stringify(args),
  });
  if (id === 'child')
    return call(Constants.SUBAGENT, {
      subagent_type: 'worker',
      description: 'Ask',
    });
  if (id === 'handoff') return call(Constants.LC_TRANSFER_TO_ + 'worker', {});
  if (id === 'notify') return call(id, { value: id });
  if (id === 'bad') return call('ask', {});
  return call(id.startsWith('write') ? 'write' : 'ask', { value: id });
}

async function play(
  plan: Plan,
  {
    addressed = false,
    guarded = false,
    retry = false,
    saver = new MemorySaver(),
    event = false,
    decisions,
    nested,
  }: Options = {}
) {
  const results: Record<string, string> = {};
  const pauses: string[] = [];
  const waiting: (string | undefined)[] = [];
  const writes: string[] = [];
  const config = {
    version: 'v2' as const,
    streamMode: 'values',
    configurable: { thread_id: 'questions', user_id: 'user' },
  };
  const agent = (agentId: string): t.AgentInputs => {
    class Model extends FakeListChatModel {
      override async *_streamResponseChunks(
        messages: BaseMessage[]
      ): AsyncGenerator<ChatGenerationChunk> {
        const tools = messages.filter(
          (m): m is ToolMessage =>
            m instanceof ToolMessage &&
            (agentId !== 'worker' || m.name === 'ask' || m.name === 'write')
        );
        for (const m of tools) results[m.tool_call_id] = m.text;
        let seen = 0;
        const batch = plan[agentId].find((ids) => {
          if (seen === tools.length) return true;
          seen += ids.length;
          return false;
        });
        const message = new AIMessageChunk({
          content: batch ? '' : 'done',
          tool_call_chunks: batch?.map(chunk),
        });
        yield new ChatGenerationChunk({ message, text: message.text });
      }
    }
    const schema = z.object({ value: z.string() });
    const ask = tool(
      ({ value }, { toolCall }) => {
        const options = { toolCallId: toolCall?.id };
        if (value === 'unavailable' && pauses.length > 0) {
          throw new Error('Unavailable on resume');
        }
        if (value === 'twice') {
          const first = askUserQuestion({ question: 'left' }, options);
          const second = askUserQuestion({ question: 'right' }, options);
          return [first.answer, second.answer].join(',');
        }
        return value.startsWith('batch')
          ? askUserQuestions(
            { questions: [{ question: value, id: value }] },
            options
          ).answers[value]
          : askUserQuestion({ question: value }, options).answer;
      },
      { name: 'ask', description: 'Ask', schema }
    );
    const write = tool(
      ({ value }) => {
        if (value === 'writeThenAsk') {
          const result = askUserQuestion(
            { question: value },
            { toolCallId: value }
          );
          writes.push(value);
          return result.answer;
        }
        writes.push(value);
        return value;
      },
      { name: 'write', description: 'Write', schema }
    );
    return {
      agentId,
      provider: Providers.OPENAI,
      clientOptions: { modelName: 'gpt-4o', apiKey: 'unused' },
      instructions: agentId,
      createModel: () => new Model({ responses: ['unused'] }),
      graphTools: event ? [ask] : [ask, write],
      ...((event || (saver instanceof RetrySaver && agentId === 'owner')) && {
        toolDefinitions: [
          {
            name: event ? 'write' : 'notify',
            description: 'Write',
            parameters: {
              type: 'object',
              properties: { value: { type: 'string' } },
            },
          },
        ],
      }),
    };
  };
  let failed = false;
  const build = () => {
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      hooks: [
        async ({ toolName, executingAgentId }) => {
          if (
            saver instanceof RetrySaver &&
            pauses.length === 0 &&
            executingAgentId === 'sibling'
          ) {
            await saver.paused.promise;
          }
          return decisions && toolName === 'write' ? { decision: 'ask' } : {};
        },
      ],
    });
    const agents = Object.keys(plan).map(agent);
    if (nested === 'child') {
      agents[0].subagentConfigs = [
        {
          type: 'worker',
          name: 'Worker',
          description: 'Ask',
          agentInputs: agents.pop()!,
        },
      ];
    }
    return Run.create<t.IState>({
      runId: 'test',
      humanInTheLoop: { enabled: true },
      hooks,
      skipCleanup: true,
      returnContent: true,
      interruptingToolNames:
        guarded !== false ? [guarded === true ? 'ask' : guarded] : [],
      graphConfig: {
        ...(agents.length > 1
          ? {
            type: 'multi-agent',
            edges:
                nested === 'handoff'
                  ? [{ from: 'root', to: 'worker', edgeType: 'handoff' }]
                  : [],
          }
          : { type: 'standard' }),
        agents,
        compileOptions: { checkpointer: saver },
      },
      customHandlers: {
        [GraphEvents.ON_TOOL_EXECUTE]: {
          async handle(_event, data) {
            const batch = data as t.ToolExecuteBatchRequest;
            if (saver instanceof RetrySaver && !failed) {
              await saver.paused.promise;
              failed = true;
              return batch.reject(new Error('Dispatch failed'));
            }
            batch.resolve(
              batch.toolCalls.map(({ id, args }) => {
                const content = String(args.value);
                writes.push(content);
                return { toolCallId: id, status: 'success' as const, content };
              })
            );
          },
        },
      },
    });
  };
  let run = await build();
  await run.processStream({ messages: [new HumanMessage('Start')] }, config);
  let previous: Record<string, object> | undefined;
  for (let i = 0; i < 10; i++) {
    const pause = run.getInterrupt();
    if (!pause) break;
    const { payload, interruptId } = pause;
    waiting.push(
      pause.pendingInterrupts?.find(
        (entry) => entry.payload.type === 'tool_approval'
      )?.interruptId
    );
    let reply: object;
    if (payload.type === 'ask_user_question' && payload.tool_call_id != null) {
      const id =
        payload.tool_call_id === 'twice'
          ? payload.question.question
          : payload.tool_call_id;
      pauses.push(id);
      reply = payload.questions
        ? { answers: { [id]: 'for-' + id } }
        : { answer: 'for-' + id };
    } else if (payload.type === 'tool_approval' && decisions) {
      const ids = payload.action_requests.map((r) => r.tool_call_id);
      pauses.push(ids.join(','));
      reply = Object.fromEntries(ids.map((id) => [id, decisions[id]]));
    } else throw new Error('Unexpected pause');
    run = await build();
    if (saver instanceof RetrySaver && i === 0) {
      saver.paused = Promise.withResolvers<void>();
      await expect(run.resume(reply, config)).rejects.toThrow(
        'Dispatch failed'
      );
      run = await build();
    }
    if (retry && previous) {
      await run.resume(previous, config);
      expect(run.getInterrupt()?.interruptId).toBe(interruptId);
    }
    previous = { [interruptId]: reply };
    await run.resume(addressed ? { [interruptId]: reply } : reply, config);
  }
  expect(run.getInterrupt()).toBeUndefined();
  return { pauses, results, writes, waiting };
}

it.each<Plan>([
  { a: [['first', 'second']] },
  { a: [['first', 'batchTwo', 'third']] },
  { a: [['first']], b: [['other']] },
  { a: [['first'], ['followUp']], b: [['other']] },
  { a: [['first', 'second']], b: [['other', 'batchLast']] },
])('routes each reply once across rebuilds %j', async (plan) => {
  const ids = Object.values(plan).flat(2);
  const { pauses, results } = await play(plan);
  expect(pauses.sort()).toEqual(ids.sort());
  expect(results).toEqual(
    Object.fromEntries(ids.map((id) => [id, 'for-' + id]))
  );
});

it.each([true, false])(
  'keeps completed siblings and skips invalid inputs, guarded=%s',
  async (guarded) => {
    const { pauses, results, writes } = await play(
      { a: [['bad', 'first', 'write', 'batchTwo']] },
      { guarded, addressed: true }
    );
    expect(pauses).toEqual(['first', 'batchTwo']);
    expect(results).toMatchObject({
      first: 'for-first',
      batchTwo: 'for-batchTwo',
    });
    expect(writes).toEqual(['write']);
  }
);

it.each([true, false])(
  'keeps approvals distinct from questions, event=%s',
  async (event) => {
    const decisions: t.ToolApprovalDecisionMap = {
      write1: { type: 'approve' },
      write2: { type: 'edit', updatedInput: { value: 'edited' } },
      write3: { type: 'reject', reason: 'declined' },
      write4: { type: 'respond', responseText: 'supplied' },
    };
    const ids = Object.keys(decisions);
    const { pauses, results, writes } = await play(
      { a: [['first', 'batchTwo', ...ids]] },
      { event, decisions, guarded: true }
    );
    expect(pauses).toEqual([
      'first',
      'batchTwo',
      ...(event ? [ids.join(',')] : ids),
    ]);
    expect(results).toMatchObject({
      first: 'for-first',
      batchTwo: 'for-batchTwo',
      write1: 'write1',
      write2: 'edited',
      write3: expect.stringContaining('declined'),
      write4: expect.stringContaining('supplied'),
    });
    expect(writes.sort()).toEqual(['edited', 'write1']);
  }
);

it.each(['handoff', 'child'] as const)(
  'resumes two questions inside a %s',
  async (nested) => {
    const { pauses, results } = await play(
      { root: [[nested]], worker: [['first', 'batchTwo']] },
      { nested }
    );
    expect(pauses).toEqual(['first', 'batchTwo']);
    expect(results).toMatchObject({
      first: 'for-first',
      batchTwo: 'for-batchTwo',
    });
  }
);

it.each([true, false])(
  'answers a question and approves one write, event=%s',
  async (event) => {
    const { pauses, results, writes } = await play(
      { a: [['first', 'write']] },
      { event, decisions: { write: { type: 'approve' } } }
    );
    expect(pauses).toEqual(['first', 'write']);
    expect(results).toEqual({ first: 'for-first', write: 'write' });
    expect(writes).toEqual(['write']);
  }
);

it('keeps the question beside a write proposed first', async () => {
  const { pauses, results, writes } = await play(
    { a: [['write', 'first']] },
    { decisions: { write: { type: 'approve' } } }
  );
  expect(pauses.sort()).toEqual(['first', 'write']);
  expect(results).toEqual({ first: 'for-first', write: 'write' });
  expect(writes).toEqual(['write']);
});

it('replays both questions of one tool before the next sibling', async () => {
  const { pauses, results } = await play({ a: [['first', 'twice', 'last']] });
  expect(pauses).toEqual(['first', 'left', 'right', 'last']);
  expect(results).toEqual({
    first: 'for-first',
    twice: 'for-left,for-right',
    last: 'for-last',
  });
});

it('discards the reply of a call that fails before asking again', async () => {
  const { pauses, results } = await play({ a: [['unavailable', 'next']] });
  expect(pauses).toEqual(['unavailable', 'next']);
  expect(results.next).toBe('for-next');
});

it('leaves the open question unchanged on a repeated interrupt map', async () => {
  const { results } = await play({ a: [['first', 'next']] }, { retry: true });
  expect(results).toEqual({ first: 'for-first', next: 'for-next' });
});

it('starts the deferred question after the guarded approval', async () => {
  const { pauses, results } = await play(
    { a: [['write', 'next']] },
    { guarded: 'write', decisions: { write: { type: 'approve' } } }
  );
  expect(pauses).toEqual(['write', 'next']);
  expect(results.next).toBe('for-next');
});

class LegacySaver extends MemorySaver {
  override async putWrites(...args: Parameters<MemorySaver['putWrites']>) {
    for (const [channel, value] of args[1]) {
      if (channel !== '__interrupt__') continue;
      for (const entry of value as { value: unknown }[]) {
        const payload = stripRunStepResumeState(entry.value) as {
          [TOOL_BATCH_REPLAY_KEY]: { records: { direct?: unknown }[] };
        };
        for (const record of payload[TOOL_BATCH_REPLAY_KEY].records) {
          delete record.direct;
        }
      }
    }
    return super.putWrites(...args);
  }
}

it('resumes a checkpoint that predates direct reply ownership', async () => {
  const ids = ['write1', 'write2', 'write3'];
  const { pauses, writes } = await play(
    { a: [ids] },
    {
      saver: new LegacySaver(),
      decisions: Object.fromEntries(ids.map((id) => [id, { type: 'approve' }])),
    }
  );
  expect(pauses).toEqual(ids);
  expect(writes).toEqual(ids);
});

class InterruptedSaver extends MemorySaver {
  constructor(
    private readonly decision: t.ToolApprovalDecision = { type: 'approve' }
  ) {
    super();
  }
  saved = false;
  override async putWrites(...args: Parameters<MemorySaver['putWrites']>) {
    await super.putWrites(...args);
    const [config, writes, task] = args;
    if (
      !this.saved &&
      writes.some(([channel]) => channel === '__interrupt__')
    ) {
      this.saved = true;
      await super.putWrites(
        config,
        [['__resume__', [{ write1: this.decision }]]],
        task
      );
    }
  }
}

it('finishes after an approval was saved but its result was lost', async () => {
  const { pauses, writes, results } = await play(
    { a: [['write1', 'write2']] },
    {
      saver: new InterruptedSaver(),
      decisions: { write1: { type: 'approve' }, write2: { type: 'approve' } },
    }
  );
  expect(pauses).toEqual(['write1', 'write2']);
  expect(writes).toEqual(['write2']);
  expect(results.write1).toContain('Check completion');
});

it('keeps a sibling child approval open while a tool asks again', async () => {
  const { waiting, pauses, writes } = await play(
    { root: [['twice', 'child']], worker: [['write']] },
    {
      nested: 'child',
      guarded: true,
      decisions: { write: { type: 'approve' } },
    }
  );
  expect(pauses).toEqual(['left', 'right', 'write']);
  expect(waiting[0]).toBeDefined();
  expect(waiting[1]).toBe(waiting[0]);
  expect(writes).toEqual(['write']);
});

it('keeps the first event decision when a parallel question ends early', async () => {
  const { pauses, writes } = await play(
    { a: [['first']], b: [['unavailable', 'write']] },
    { event: true, decisions: { write: { type: 'approve' } } }
  );
  expect(pauses).toEqual(['first', 'write']);
  expect(writes).toEqual(['write']);
});

it('keeps the original rejection when the host retries a failed step', async () => {
  const { results, writes } = await play(
    { a: [['write1', 'write2']] },
    {
      saver: new InterruptedSaver({ type: 'reject', reason: 'policy' }),
      decisions: { write1: { type: 'approve' }, write2: { type: 'approve' } },
    }
  );
  expect(results.write1).toContain('policy');
  expect(writes).toEqual(['write2']);
});

it('resumes a legacy question inside an approved tool beside another approval', async () => {
  const { results, writes } = await play(
    { a: [['writeThenAsk', 'write2']] },
    {
      saver: new LegacySaver(),
      decisions: {
        writeThenAsk: { type: 'approve' },
        write2: { type: 'reject' },
      },
    }
  );
  expect(results.writeThenAsk).toBe('for-writeThenAsk');
  expect(writes).toEqual(['writeThenAsk']);
});

it('keeps a retried answer with the question shown before dispatch failed', async () => {
  const { pauses, results } = await play(
    { owner: [['first', 'notify']], sibling: [['other']] },
    { saver: new RetrySaver() }
  );
  expect(pauses).toEqual(['first', 'other']);
  expect(results.other).toBe('for-other');
});

it('keeps a retried approval separate from a waiting sibling', async () => {
  const { pauses, writes } = await play(
    { sibling: [['write2']], owner: [['write1', 'notify']] },
    {
      saver: new RetrySaver(),
      decisions: { write1: { type: 'approve' }, write2: { type: 'reject' } },
    }
  );
  expect(pauses).toEqual(['write1', 'write2']);
  expect(writes).toEqual(['write1', 'notify']);
});

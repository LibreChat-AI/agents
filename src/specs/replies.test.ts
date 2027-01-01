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
import { Constants, GraphEvents, Providers } from '@/common';
import { askUserQuestion, askUserQuestions } from '@/hitl';
import { HookRegistry } from '@/hooks';
import { Run } from '@/run';

type Plan = Record<string, string[][]>;
type Options = {
  nested?: 'child' | 'handoff';
  addressed?: boolean;
  guarded?: boolean;
  event?: boolean;
  decisions?: t.ToolApprovalDecisionMap;
};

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
  if (id === 'bad') return call('ask', {});
  return call(id.startsWith('write') ? 'write' : 'ask', { value: id });
}

async function play(
  plan: Plan,
  {
    addressed = false,
    guarded = false,
    event = false,
    decisions,
    nested,
  }: Options = {}
) {
  const saver = new MemorySaver();
  const results: Record<string, string> = {};
  const pauses: string[] = [];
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
            (agentId !== 'worker' || m.name === 'ask')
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
      ...(event && {
        toolDefinitions: [
          {
            name: 'write',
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
  const build = () => {
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      hooks: [
        ({ toolName }) =>
          decisions && toolName === 'write' ? { decision: 'ask' } : {},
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
      interruptingToolNames: guarded ? ['ask'] : [],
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
  for (let i = 0; i < 10; i++) {
    const pause = run.getInterrupt();
    if (!pause) break;
    const { payload, interruptId } = pause;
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
    await run.resume(addressed ? { [interruptId]: reply } : reply, config);
  }
  expect(run.getInterrupt()).toBeUndefined();
  return { pauses, results, writes };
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

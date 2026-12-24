import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { MemorySaver } from '@langchain/langgraph';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import { FakeListChatModel } from '@langchain/core/utils/testing';
import {
  AIMessage,
  AIMessageChunk,
  HumanMessage,
} from '@langchain/core/messages';
import type { RunnableConfig } from '@langchain/core/runnables';
import type { BaseMessage } from '@langchain/core/messages';
import type { RuntimeProviderName } from '@/types';
import type { StandardGraph } from '@/graphs';
import type * as t from '@/types';
import {
  isAskUserQuestionInterrupt,
  isToolApprovalInterrupt,
} from '@/types/hitl';
import { Constants, GraphEvents, StepTypes } from '@/common';
import { registerProvider } from '@/provider-registration';
import { askUserQuestion } from '@/hitl';
import { HookRegistry } from '@/hooks';
import { Run } from '@/run';

const PROVIDER = 'create-model-test' as RuntimeProviderName;
const ASK = 'ask';

type Reply = (messages: BaseMessage[]) => AIMessageChunk | string;

class ScriptedModel extends FakeListChatModel {
  constructor(private readonly reply: Reply) {
    super({ responses: ['unused'] });
  }

  /** What a model does before it answers. */
  protected async prepare(): Promise<void> {}

  override async *_streamResponseChunks(
    messages: BaseMessage[]
  ): AsyncGenerator<ChatGenerationChunk> {
    await this.prepare();
    const reply = this.reply(messages);
    const message =
      typeof reply === 'string' ? new AIMessageChunk(reply) : reply;
    yield new ChatGenerationChunk({ text: message.text, message });
  }
}

/** Built by the graph from `provider` and `clientOptions`, as a real provider's model is. */
class ProviderModel extends ScriptedModel {
  constructor({ answer }: { answer: string }) {
    super(() => answer);
  }
}

const call = (
  calls: { id: string; name: string; args: Record<string, string> }[]
): AIMessageChunk =>
  new AIMessageChunk({
    content: '',
    tool_call_chunks: calls.map(({ id, name, args }, index) => ({
      id,
      name,
      index,
      args: JSON.stringify(args),
      type: 'tool_call_chunk' as const,
    })),
  });

const results = (messages: BaseMessage[], name: string): string[] =>
  messages
    .filter((message) => message._getType() === 'tool' && message.name === name)
    .map((message) => message.text);

const config = (
  thread: string
): Partial<RunnableConfig> & { version: 'v2'; streamMode: string } => ({
  configurable: { thread_id: thread, user_id: 'user' },
  version: 'v2',
  streamMode: 'values',
});

/** Delegates one task to each child, then repeats what came back. */
const delegate =
  (...types: string[]): Reply =>
    (messages) => {
      const done = results(messages, Constants.SUBAGENT);
      if (done.length > 0) return done.join(' | ');
      return call(
        types.map((type) => ({
          id: `call_${type}`,
          name: Constants.SUBAGENT,
          args: { description: `Task for ${type}`, subagent_type: type },
        }))
      );
    };

const child = (
  type: string,
  inputs: Pick<t.AgentInputs, 'clientOptions' | 'createModel' | 'graphTools'>
): t.SubagentConfig => ({
  type,
  name: type,
  description: type,
  agentInputs: {
    agentId: type,
    provider: PROVIDER,
    clientOptions: { answer: 'built by the graph' } as t.ClientOptions,
    ...inputs,
  },
});

const parent = (
  reply: Reply,
  subagentConfigs: t.SubagentConfig[]
): t.AgentInputs => ({
  agentId: 'parent',
  provider: PROVIDER,
  clientOptions: {},
  createModel: () => new ScriptedModel(reply),
  subagentConfigs,
});

const ask = tool(
  ({ question }: { question: string }, { toolCall }) =>
    askUserQuestion({ question }, { toolCallId: toolCall?.id }).answer,
  { name: ASK, description: 'Ask', schema: z.object({ question: z.string() }) }
);

const text = (content: t.MessageContentComplex[] | undefined): string =>
  (content ?? [])
    .map((part) =>
      part.type === 'text' ? (part as { text: string }).text : ''
    )
    .join('');

beforeAll(() => {
  registerProvider({ provider: PROVIDER, model: ProviderModel });
});

describe('an agent that supplies its own model', () => {
  it('uses it for that agent only, once per run', async () => {
    const seen: string[][] = [];
    const createModel = jest.fn(
      () =>
        new ScriptedModel((messages) => {
          seen.push(messages.map((message) => message.text));
          return 'from the supplied model';
        })
    );
    const run = await Run.create<t.IState>({
      runId: 'create-model-children',
      returnContent: true,
      graphConfig: {
        type: 'standard',
        agents: [
          parent(delegate('supplied', 'local'), [
            child('supplied', { createModel }),
            child('local', {}),
          ]),
        ],
      },
    });
    const content = await run.processStream(
      { messages: [new HumanMessage('Secret history')] },
      config('children')
    );

    expect(text(content)).toContain(
      'from the supplied model | built by the graph'
    );
    expect(seen).toEqual([['Task for supplied']]);
    expect(createModel).toHaveBeenCalledTimes(1);
  });

  it('gets the graph that runs it, and can show steps on it', async () => {
    const updates: t.SubagentUpdateEvent[] = [];
    const graphs: StandardGraph[] = [];
    class SteppingModel extends ScriptedModel {
      constructor(private readonly graph: StandardGraph) {
        super(() => 'done');
      }

      protected override async prepare(): Promise<void> {
        const { graph } = this;
        const metadata = graph.config?.metadata ?? {};
        const id = await graph.dispatchRunStep(
          graph.getStepKey(metadata),
          {
            type: StepTypes.TOOL_CALLS,
            tool_calls: [{ id: 'step', name: 'remote_step', args: {} }],
          },
          metadata
        );
        await graph.closeRunStep(id, 'completed', { metadata });
      }
    }
    const run = await Run.create<t.IState>({
      runId: 'create-model-steps',
      returnContent: true,
      skipCleanup: true,
      customHandlers: {
        [GraphEvents.ON_SUBAGENT_UPDATE]: {
          handle: (_event, data): void => {
            updates.push(data as t.SubagentUpdateEvent);
          },
        },
      },
      graphConfig: {
        type: 'standard',
        agents: [
          parent(delegate('supplied'), [
            child('supplied', {
              createModel: (graph) => {
                graphs.push(graph);
                return new SteppingModel(graph);
              },
            }),
          ]),
        ],
      },
    });
    await run.processStream(
      { messages: [new HumanMessage('Hi')] },
      config('steps')
    );

    const phases = updates.map(({ phase }) => phase);
    expect(phases).toContain('run_step_closed');
    expect(graphs).toHaveLength(1);
    expect(graphs[0]).not.toBe(run.Graph);
    const step = updates.find(
      ({ phase, data }) =>
        phase === 'run_step' && JSON.stringify(data).includes('remote_step')
    );
    expect(step).toMatchObject({ subagentAgentId: 'supplied' });
  });

  it('gives it the instructions of the agent', async () => {
    const seen: BaseMessage[][] = [];
    const run = await Run.create<t.IState>({
      runId: 'create-model-instructions',
      returnContent: true,
      graphConfig: {
        type: 'standard',
        agents: [
          {
            ...parent((messages) => {
              seen.push(messages);
              return 'done';
            }, []),
            instructions: 'Answer in French.',
          },
        ],
      },
    });
    await run.processStream(
      { messages: [new HumanMessage('Hi')] },
      config('instructions')
    );

    expect(seen).toHaveLength(1);
    expect(seen[0].map((message) => message._getType())).toEqual([
      'system',
      'human',
    ]);
    expect(seen[0][0].text).toContain('Answer in French.');
  });

  it('is not asked for it by a run that only summarizes', async () => {
    const createModel = jest.fn(() => new ScriptedModel(() => 'supplied'));
    const summaries: t.SummarizeCompleteEvent[] = [];
    const run = await Run.create<t.IState>({
      runId: 'create-model-summary',
      tokenCounter: () => 10,
      customHandlers: {
        [GraphEvents.ON_SUMMARIZE_COMPLETE]: {
          handle: (_event, data): void => {
            summaries.push(data as t.SummarizeCompleteEvent);
          },
        },
      },
      graphConfig: {
        type: 'standard',
        agents: [
          {
            agentId: 'agent',
            provider: PROVIDER,
            clientOptions: { answer: 'the summary' } as t.ClientOptions,
            createModel,
            maxContextTokens: 100_000,
            summarizationEnabled: true,
            summarizeOnly: true,
          },
        ],
      },
    });
    await run.processStream(
      {
        messages: Array.from({ length: 6 }, (_, turn) => [
          new HumanMessage(`question ${turn}`),
          new AIMessage(`answer ${turn}`),
        ]).flat(),
      },
      config('summary')
    );

    expect(JSON.stringify(summaries)).toContain('the summary');
    expect(createModel).not.toHaveBeenCalled();
  });

  it('leaves the choice to an override of the graph', async () => {
    const createModel = jest.fn(() => new ScriptedModel(() => 'supplied'));
    const run = await Run.create<t.IState>({
      runId: 'create-model-override',
      returnContent: true,
      graphConfig: {
        type: 'standard',
        agents: [
          parent(delegate('supplied'), [child('supplied', { createModel })]),
        ],
      },
    });
    run.Graph?.setSubagentModelOverride(new ScriptedModel(() => 'override'));
    const content = await run.processStream(
      { messages: [new HumanMessage('Hi')] },
      config('override')
    );

    expect(text(content)).toContain('override');
    expect(createModel).not.toHaveBeenCalled();
  });

  it.each([
    [true, 'from the fallback'],
    [false, 'The subagent could not complete the request.'],
  ])(
    'falls back only to configured models: %s',
    async (configured, expected) => {
      const run = await Run.create<t.IState>({
        runId: `create-model-fallback-${configured}`,
        returnContent: true,
        graphConfig: {
          type: 'standard',
          agents: [
            parent(delegate('supplied'), [
              child('supplied', {
                createModel: () =>
                  new ScriptedModel(() => {
                    throw new Error('unavailable');
                  }),
                ...(configured && {
                  clientOptions: {
                    fallbacks: [
                      {
                        provider: PROVIDER,
                        clientOptions: { answer: 'from the fallback' },
                      },
                    ],
                  } as t.ClientOptions,
                }),
              }),
            ]),
          ],
        },
      });
      const content = await run.processStream(
        { messages: [new HumanMessage('Hi')] },
        config(`fallback-${configured}`)
      );

      expect(text(content)).toContain(expected);
      expect(text(content)).not.toContain('built by the graph');
    }
  );
});

describe('a question of a child that supplies its own model', () => {
  const build = async (
    checkpointer: MemorySaver,
    types: string[],
    parentCalls: string[] = [],
    hooks?: HookRegistry
  ): Promise<Run<t.IState>> => {
    const reply = delegate(...types);
    return Run.create<t.IState>({
      runId: `create-model-question-${types.length}`,
      returnContent: true,
      humanInTheLoop: { enabled: true },
      hooks,
      graphConfig: {
        type: 'standard',
        compileOptions: { checkpointer },
        agents: [
          parent(
            (messages) => {
              parentCalls.push(messages.map(({ text }) => text).join('\n'));
              return reply(messages);
            },
            types.map((type) =>
              child(type, {
                graphTools: [ask],
                createModel: () =>
                  new ScriptedModel((messages) => {
                    const answer = results(messages, ASK).at(0);
                    if (answer != null) return `${type} heard ${answer}`;
                    return call([
                      {
                        id: `ask_${type}`,
                        name: ASK,
                        args: { question: `${type}?` },
                      },
                    ]);
                  }),
              })
            )
          ),
        ],
      },
    });
  };

  const pending = (run: Run<t.IState>): Map<string, string> =>
    new Map(
      (run.getInterrupt()?.pendingInterrupts ?? []).map(
        ({ interruptId, payload }) => {
          if (!isAskUserQuestionInterrupt(payload)) {
            throw new Error('Expected a question');
          }
          expect(payload.subagent).toMatchObject({
            agent_id: payload.question.question.replace('?', ''),
            parent_tool_call_id: `call_${payload.subagent?.subagent_type}`,
          });
          return [payload.subagent?.agent_id ?? '', interruptId];
        }
      )
    );

  it('names the child, and its answer reaches it in another process', async () => {
    const checkpointer = new MemorySaver();
    const parentCalls: string[] = [];
    const run = await build(checkpointer, ['left'], parentCalls);
    await run.processStream(
      { messages: [new HumanMessage('Hi')] },
      config('question')
    );
    const payload = run.getInterrupt()?.payload;

    expect(isAskUserQuestionInterrupt(payload)).toBe(true);
    expect(payload).toMatchObject({
      question: { question: 'left?' },
      tool_call_id: 'ask_left',
      subagent: {
        agent_id: 'left',
        subagent_type: 'left',
        parent_tool_call_id: 'call_left',
      },
    });
    expect(parentCalls).toHaveLength(1);

    const next = await build(checkpointer, ['left'], parentCalls);
    const content = await next.resume({ answer: 'yes' }, config('question'));
    expect(next.getInterrupt()).toBeUndefined();
    expect(text(content)).toContain('left heard yes');
    expect(parentCalls).toHaveLength(2);
  });

  it.each([
    ['left', 'right'],
    ['right', 'left'],
  ])(
    'keeps two apart, answered one after the other: %s first',
    async (first, second) => {
      const checkpointer = new MemorySaver();
      const thread = `two-${first}`;
      const run = await build(checkpointer, ['left', 'right']);
      await run.processStream(
        { messages: [new HumanMessage('Hi')] },
        config(thread)
      );
      const open = pending(run);
      expect([...open.keys()].sort()).toEqual(['left', 'right']);

      const next = await build(checkpointer, ['left', 'right']);
      await next.resume(
        { [open.get(first) ?? '']: { answer: `for ${first}` } },
        config(thread)
      );
      const rest = pending(next);
      expect([...rest.keys()]).toEqual([second]);

      const last = await build(checkpointer, ['left', 'right']);
      const content = await last.resume(
        { [rest.get(second) ?? '']: { answer: `for ${second}` } },
        config(thread)
      );
      expect(last.getInterrupt()).toBeUndefined();
      expect(text(content)).toContain(
        'left heard for left | right heard for right'
      );
    }
  );

  it('gives an answer without an address to the question it reports first', async () => {
    const checkpointer = new MemorySaver();
    const run = await build(checkpointer, ['left', 'right']);
    await run.processStream(
      { messages: [new HumanMessage('Hi')] },
      config('plain')
    );
    const first = run.getInterrupt()?.payload;
    if (!isAskUserQuestionInterrupt(first)) throw new Error('No question');
    const shown = first.subagent?.agent_id ?? '';

    const next = await build(checkpointer, ['left', 'right']);
    await next.resume({ answer: `for ${shown}` }, config('plain'));
    const rest = [...pending(next).keys()];
    expect(rest).toHaveLength(1);
    expect(rest).not.toContain(shown);

    const last = await build(checkpointer, ['left', 'right']);
    const content = await last.resume(
      { answer: `for ${rest[0]}` },
      config('plain')
    );
    expect(last.getInterrupt()).toBeUndefined();
    expect(text(content)).toContain(
      'left heard for left | right heard for right'
    );
  });

  it('names each child of two that wait for an approval', async () => {
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      pattern: ASK,
      hooks: [async () => ({ decision: 'ask' as const })],
    });
    const run = await build(new MemorySaver(), ['left', 'right'], [], hooks);
    await run.processStream(
      { messages: [new HumanMessage('Hi')] },
      config('approvals')
    );
    const names = (run.getInterrupt()?.pendingInterrupts ?? []).map(
      ({ payload }) =>
        isToolApprovalInterrupt(payload)
          ? payload.subagent?.agent_id
          : undefined
    );

    expect(names.sort()).toEqual(['left', 'right']);
  });
});

import { tool } from '@langchain/core/tools';
import { Command } from '@langchain/langgraph';
import { HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import type { AIMessage, BaseMessage } from '@langchain/core/messages';
import type { ChatGenerationChunk } from '@langchain/core/outputs';
import type { ToolCall } from '@langchain/core/messages/tool';
import type * as t from '@/types';
import { Constants, GraphEvents, Providers } from '@/common';
import { FakeChatModel } from '@/llm/fake';
import { HookRegistry } from '@/hooks';
import { Run } from '@/run';

const call = (name: string): ToolCall => ({
  id: `call_${name}`,
  name,
  args: {},
  type: 'tool_call',
});

const transferTo = (agentId: string): ToolCall =>
  call(`${Constants.LC_TRANSFER_TO_}${agentId}`);

/** Calls the given tools on its first request and keeps every later prompt. */
class RouterModel extends FakeChatModel {
  readonly received: BaseMessage[][] = [];
  private routed = false;

  constructor(private readonly calls: ToolCall[]) {
    super({ responses: [''] });
  }

  override async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun
  ): AsyncGenerator<ChatGenerationChunk> {
    const toolCalls = this.routed ? [] : this.calls;
    if (this.routed) {
      this.received.push(messages);
    }
    this.routed = true;
    const reply = new FakeChatModel({ responses: ['Working on it'], toolCalls });
    yield* reply._streamResponseChunks(messages, options, runManager);
  }
}

const callIds = (messages: BaseMessage[]): (string | undefined)[] =>
  messages.flatMap((message) =>
    message.getType() === 'ai'
      ? ((message as AIMessage).tool_calls ?? []).map(({ id }) => id)
      : []
  );

const resultIds = (messages: BaseMessage[]): string[] =>
  messages.flatMap((message) =>
    message.getType() === 'tool' ? [(message as ToolMessage).tool_call_id] : []
  );

/** Returns its result inside a state update instead of as a plain message. */
const note = tool(
  async () =>
    new Command({
      update: {
        messages: [
          new ToolMessage({ content: 'noted', tool_call_id: 'call_note' }),
        ],
      },
    }),
  { name: 'note', schema: { type: 'object', properties: {} } as const }
);

const agent = (agentId: string): t.AgentInputs => ({
  agentId,
  provider: Providers.OPENAI,
  clientOptions: { model: 'gpt-5-mini', apiKey: 'offline' },
  graphTools: [note],
  toolDefinitions: [
    {
      name: 'lookup',
      description: 'Looks up facts',
      parameters: { type: 'object', properties: {} },
    },
  ],
});

describe('history after a handoff', () => {
  it.each([
    { transfers: ['writer'], readers: 2 },
    { transfers: ['writer', 'editor'], readers: 3 },
  ])(
    'keeps the whole tool batch for later agents ($transfers)',
    async ({ transfers, readers }) => {
      const hooks = new HookRegistry();
      hooks.register('PostToolBatch', {
        hooks: [
          async () => ({
            injectedMessages: [
              { role: 'user' as const, content: 'Keep it short', source: 'steer' },
            ],
          }),
        ],
      });
      const model = new RouterModel([
        call('lookup'),
        call('note'),
        ...transfers.map(transferTo),
      ]);
      const run = await Run.create<t.IState>({
        runId: `handoff-history-${transfers.length}`,
        graphConfig: {
          type: 'multi-agent',
          agents: [
            agent('router'),
            agent('writer'),
            agent('editor'),
            agent('publisher'),
          ],
          edges: [
            { from: 'router', to: ['writer', 'editor'], edgeType: 'handoff' },
            { from: 'writer', to: 'publisher', edgeType: 'direct' },
            { from: 'editor', to: 'publisher', edgeType: 'direct' },
          ],
        },
        hooks,
        customHandlers: {
          [GraphEvents.ON_TOOL_EXECUTE]: {
            handle: (_event, data): void => {
              const batch = data as unknown as t.ToolExecuteBatchRequest;
              batch.resolve(
                batch.toolCalls.map(({ id }) => ({
                  toolCallId: id,
                  status: 'success' as const,
                  content: 'lookup result',
                }))
              );
            },
          },
        },
      });
      run.Graph!.overrideModel = model;

      await run.processStream(
        { messages: [new HumanMessage('Write about Rome')] },
        {
          configurable: { thread_id: 'handoff-history' },
          version: 'v2',
        }
      );

      expect(model.received).toHaveLength(readers);
      for (const messages of model.received) {
        expect(resultIds(messages)).toEqual(
          expect.arrayContaining(['call_lookup', 'call_note'])
        );
        expect(resultIds(messages).sort()).toEqual(callIds(messages).sort());
        expect(
          messages.filter(({ content }) => content === 'Keep it short')
        ).toHaveLength(1);
      }
    }
  );
});

import { tool } from '@langchain/core/tools';
import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import type { ChatGenerationChunk } from '@langchain/core/outputs';
import type { ToolCall } from '@langchain/core/messages/tool';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { createContentAggregator } from '@/stream';
import { GraphEvents, Providers } from '@/common';
import { FakeChatModel } from '@/llm/fake';
import { Run } from '@/run';

const LOOKUP = {
  name: 'lookup',
  description: 'Looks up a city',
  schema: {
    type: 'object',
    properties: { city: { type: 'string' } },
    required: ['city'],
  } as const,
};

const lookupCall = (city: string): ToolCall => ({
  id: 'call_0',
  name: LOOKUP.name,
  args: { city },
  type: 'tool_call',
});

/** Numbers its calls from zero in every response, as some providers do. */
class RepeatingIdModel extends FakeChatModel {
  constructor(private readonly cities: string[]) {
    super({ responses: [''] });
  }

  override async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun
  ): AsyncGenerator<ChatGenerationChunk> {
    const city = this.cities.shift();
    const reply = new FakeChatModel({
      responses: [city == null ? 'done' : 'checking'],
      toolCalls: city == null ? [] : [lookupCall(city)],
    });
    yield* reply._streamResponseChunks(messages, options, runManager);
  }
}

const earlierTurn = [
  new HumanMessage('Weather in Rome?'),
  new AIMessage({ content: '', tool_calls: [lookupCall('Rome')] }),
  new ToolMessage({ content: 'Rome result', tool_call_id: 'call_0' }),
  new AIMessage('Sunny.'),
];

describe('tool call ids repeated in a later round', () => {
  it.each([
    { mode: 'direct', eager: false },
    { mode: 'event-driven', eager: false },
    { mode: 'event-driven', eager: true },
  ])('runs and records every $mode call (eager: $eager)', async (variant) => {
    const executed: string[] = [];
    const execute = (args: unknown): string => {
      const { city } = args as { city: string };
      executed.push(city);
      return `${city} result`;
    };
    const { contentParts, aggregateContent } = createContentAggregator();
    const aggregate = {
      handle: (event: string, data: unknown): void =>
        aggregateContent({
          event: event as GraphEvents,
          data: data as t.RunStep,
        }),
    };
    const isDirect = variant.mode === 'direct';
    const run = await Run.create<t.IState>({
      runId: `repeated-ids-${variant.mode}-${variant.eager}`,
      graphConfig: {
        type: 'standard',
        agents: [
          {
            agentId: 'agent',
            provider: Providers.OPENAI,
            clientOptions: { model: 'gpt-5-mini', apiKey: 'offline' },
            ...(isDirect
              ? { tools: [tool(async (args) => execute(args), LOOKUP)] }
              : {
                toolDefinitions: [
                  {
                    name: LOOKUP.name,
                    description: LOOKUP.description,
                    parameters: LOOKUP.schema as unknown as t.JsonSchemaType,
                  },
                ],
              }),
          },
        ],
      },
      eagerEventToolExecution: { enabled: variant.eager },
      customHandlers: {
        [GraphEvents.ON_RUN_STEP]: aggregate,
        [GraphEvents.ON_RUN_STEP_DELTA]: aggregate,
        [GraphEvents.ON_RUN_STEP_COMPLETED]: aggregate,
        [GraphEvents.ON_MESSAGE_DELTA]: aggregate,
        [GraphEvents.ON_TOOL_EXECUTE]: {
          handle: (_event, data): void => {
            const batch = data as unknown as t.ToolExecuteBatchRequest;
            batch.resolve(
              batch.toolCalls.map(({ id, args }) => ({
                toolCallId: id,
                status: 'success' as const,
                content: execute(args),
              }))
            );
          },
        },
      },
    });
    run.Graph!.overrideModel = new RepeatingIdModel(['Paris', 'Oslo']);

    await run.processStream(
      { messages: [...earlierTurn, new HumanMessage('Paris, then Oslo?')] },
      {
        configurable: { thread_id: 'repeated-ids' },
        version: 'v2',
      }
    );

    expect(executed).toEqual(['Paris', 'Oslo']);
    expect(
      contentParts.flatMap((part) =>
        part?.type === 'tool_call'
          ? [[part.tool_call?.args, part.tool_call?.output]]
          : []
      )
    ).toEqual([
      [expect.stringContaining('Paris'), 'Paris result'],
      [expect.stringContaining('Oslo'), 'Oslo result'],
    ]);
  });
});

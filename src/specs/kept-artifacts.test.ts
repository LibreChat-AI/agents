import { MemorySaver } from '@langchain/langgraph';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import { FakeListChatModel } from '@langchain/core/utils/testing';
import { AIMessageChunk, HumanMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { _convertMessagesToAnthropicPayload } from '@/llm/anthropic/utils/message_inputs';
import { convertBaseMessagesToContent } from '@/llm/google/utils/common';
import { _convertMessagesToOpenAIParams } from '@/llm/openai/utils';
import { convertToConverseMessages } from '@/llm/bedrock/utils';
import { pinFirstPartyOpenAIEnv } from '@/test/openaiEnv';
import { dropExpiredArtifacts } from '@/messages';
import { GraphEvents, Providers } from '@/common';
import { HookRegistry } from '@/hooks';
import * as init from '@/llm/init';
import { Run } from '@/run';

pinFirstPartyOpenAIEnv();

const LIMITS: t.KeepArtifactsConfig = {
  images: 4,
  chars: 4_000_000,
  dropAtOnce: 2,
  previews: 16,
};
const PNG = 'data:image/png;base64,';
const encode = (label: string): string =>
  Buffer.from(`picture ${label}`).toString('base64');
const FULL = Array.from({ length: 9 }, (_, i) => encode(`full ${i}`));
const SMALL = Array.from({ length: 9 }, (_, i) => encode(`small ${i}`));

const block = (data: string): t.MessageContentComplex => ({
  type: 'image_url',
  image_url: { url: `${PNG}${data}` },
});

const convert: Record<string, (messages: BaseMessage[]) => unknown> = {
  [Providers.ANTHROPIC]: (messages) =>
    _convertMessagesToAnthropicPayload(messages),
  [Providers.BEDROCK]: (messages) => convertToConverseMessages(messages),
  [Providers.OPENAI]: (messages) => _convertMessagesToOpenAIParams(messages),
  [Providers.GOOGLE]: (messages) =>
    convertBaseMessagesToContent(messages, true),
};
const PROVIDERS = Object.keys(convert) as Providers[];

/** What the provider's own request holds, with binary data as base64 again. */
function toWire(provider: string, messages: BaseMessage[]): string {
  return JSON.stringify(convert[provider](messages), (_key, value: unknown) =>
    value instanceof Uint8Array ? Buffer.from(value).toString('base64') : value
  );
}

/** Which pictures a request holds: `F0` in full, `s0` as its preview. */
function pictures(wire: string): string {
  const found: [number, string][] = [];
  FULL.forEach((data, i) => found.push([wire.indexOf(data), `F${i}`]));
  SMALL.forEach((data, i) => found.push([wire.indexOf(data), `s${i}`]));
  return found
    .filter(([at]) => at >= 0)
    .sort(([a], [b]) => a - b)
    .map(([, name]) => name)
    .join(' ');
}

type Refuse = (wire: string) => Error | undefined;

/** Reads one picture per step, and answers once all are read. */
class LookingModel extends FakeListChatModel {
  constructor(
    private readonly provider: string,
    private readonly count: number,
    readonly wires: string[],
    private readonly refuse: Refuse = () => undefined
  ) {
    super({ responses: ['unused'] });
  }

  override async *_streamResponseChunks(
    ...[messages]: Parameters<FakeListChatModel['_streamResponseChunks']>
  ): ReturnType<FakeListChatModel['_streamResponseChunks']> {
    const wire = toWire(this.provider, messages);
    this.wires.push(wire);
    const error = this.refuse(wire);
    if (error != null) {
      throw error;
    }
    const step = messages.filter((entry) => entry.getType() === 'ai').length;
    if (step >= this.count) {
      yield new ChatGenerationChunk({
        text: 'Compared.',
        message: new AIMessageChunk('Compared.'),
      });
      return;
    }
    yield new ChatGenerationChunk({
      text: '',
      message: new AIMessageChunk({
        content: '',
        tool_call_chunks: [
          {
            name: 'look',
            index: 0,
            args: JSON.stringify({ picture: step }),
            id: `look_${step}`,
            type: 'tool_call_chunk',
          },
        ],
      }),
    });
  }
}

/** Stores a state the way a host does that must keep it small. */
class TrimmingSaver extends MemorySaver {
  override put(
    ...[config, checkpoint, metadata]: Parameters<MemorySaver['put']>
  ): ReturnType<MemorySaver['put']> {
    const messages = checkpoint.channel_values.messages;
    return super.put(
      config,
      Array.isArray(messages)
        ? {
          ...checkpoint,
          channel_values: {
            ...checkpoint.channel_values,
            messages: dropExpiredArtifacts(messages, LIMITS),
          },
        }
        : checkpoint,
      metadata
    );
  }
}

const config = {
  configurable: { thread_id: 'thread', user_id: 'user' },
  version: 'v2' as const,
  streamMode: 'values',
};

interface Options {
  count: number;
  keepArtifacts?: t.KeepArtifactsConfig;
  /** Whether the host marks its results. */
  marked?: boolean;
  /** The picture whose read waits for an approval. */
  askAt?: number;
  vision?: boolean;
  refuse?: Refuse;
  fallback?: Providers;
  maxContextTokens?: number;
}

async function look(provider: Providers, options: Options): Promise<string[]> {
  const { count, askAt, marked = true } = options;
  const wires: string[] = [];
  const checkpointer = askAt == null ? undefined : new TrimmingSaver();
  const build = async (): Promise<Run<t.IState>> => {
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      hooks: [
        async ({ toolInput }): Promise<{ decision?: 'ask' }> =>
          toolInput.picture === askAt ? { decision: 'ask' } : {},
      ],
    });
    const run = await Run.create<t.IState>({
      runId: `run-${Math.random()}`,
      hooks,
      humanInTheLoop: { enabled: askAt != null },
      skipCleanup: true,
      returnContent: true,
      ...(options.maxContextTokens != null && {
        tokenCounter: (message): number =>
          pictures(JSON.stringify(message.content))
            .split(' ')
            .reduce(
              (sum, name) => sum + (name.startsWith('F') ? 1_000 : 10),
              0
            ),
      }),
      customHandlers: {
        [GraphEvents.ON_TOOL_EXECUTE]: {
          handle: (_event, data): void => {
            const batch = data as t.ToolExecuteBatchRequest;
            batch.resolve(
              batch.toolCalls.map(({ id, args }) => {
                const picture = Number(args.picture);
                return {
                  toolCallId: id,
                  status: 'success' as const,
                  content: `Image: ${picture}`,
                  artifact: {
                    content: [block(FULL[picture])],
                    ...(marked && {
                      keep: { preview: [block(SMALL[picture])] },
                    }),
                  },
                };
              })
            );
          },
        },
      },
      graphConfig: {
        type: 'standard',
        agents: [
          {
            agentId: 'agent',
            provider,
            clientOptions: {
              modelName: 'unused',
              apiKey: 'unused',
              ...(options.fallback != null && {
                fallbacks: [{ provider: options.fallback }],
              }),
            },
            vision: options.vision,
            maxContextTokens: options.maxContextTokens,
            keepArtifacts: options.keepArtifacts,
            toolDefinitions: [
              {
                name: 'look',
                description: 'Shows a picture.',
                parameters: {
                  type: 'object',
                  properties: { picture: { type: 'number' } },
                },
              },
            ],
          },
        ],
        compileOptions: checkpointer && { checkpointer },
      },
    });
    run.Graph!.overrideModel = new LookingModel(
      provider,
      count,
      wires,
      options.refuse
    );
    return run;
  };
  const first = await build();
  await first.processStream({ messages: [new HumanMessage('Go')] }, config);
  if (askAt == null) {
    return wires;
  }
  expect(first.getInterrupt()).toBeDefined();
  expect(wires).toHaveLength(askAt + 1);
  const second = await build();
  await second.resume([{ type: 'approve' }], config);
  return wires;
}

describe.each(PROVIDERS)('kept artifacts for %s', (provider) => {
  it('sends the same requests as for unmarked results without the option', async () => {
    const plain = await look(provider, { count: 5, marked: false });
    expect(await look(provider, { count: 5 })).toEqual(plain);
    expect(plain.map(pictures)).toEqual(['', 'F0', 'F1', 'F2', 'F3', 'F4']);
  });

  it('shows the newest four, then small copies for the oldest', async () => {
    const wires = await look(provider, { count: 7, keepArtifacts: LIMITS });
    expect(wires.map(pictures)).toEqual([
      '',
      'F0',
      'F0 F1',
      'F0 F1 F2',
      'F0 F1 F2 F3',
      's0 s1 F2 F3 F4',
      's0 s1 F2 F3 F4 F5',
      's0 s1 s2 s3 F4 F5 F6',
    ]);
  });

  it.each([1, 4, 5])(
    'goes on after an approval before picture %i as without one',
    async (askAt) => {
      const options = { count: 7, keepArtifacts: LIMITS };
      expect(await look(provider, { ...options, askAt })).toEqual(
        await look(provider, options)
      );
    }
  );

  it('sends a refused request once more without earlier pictures', async () => {
    const wires = await look(provider, {
      count: 4,
      keepArtifacts: LIMITS,
      refuse: (wire) =>
        pictures(wire).split(' ').length > 2
          ? Object.assign(new Error('At most 2 images'), { status: 400 })
          : undefined,
    });
    expect(wires.map(pictures)).toEqual([
      '',
      'F0',
      'F0 F1',
      'F0 F1 F2',
      'F2',
      'F3',
    ]);
  });
});

describe('kept artifacts', () => {
  it('reports a refusal that has nothing to do with earlier pictures', async () => {
    const wires: string[] = [];
    const refuse: Refuse = (wire) => {
      wires.push(wire);
      return pictures(wire) === ''
        ? undefined
        : Object.assign(new Error('Invalid tool name'), { status: 400 });
    };
    await expect(
      look(Providers.ANTHROPIC, { count: 3, keepArtifacts: LIMITS, refuse })
    ).rejects.toThrow('Invalid tool name');
    expect(wires.map(pictures)).toEqual(['', 'F0']);
  });

  it('gives up after one more request when the refusal stays', async () => {
    const wires: string[] = [];
    const refuse: Refuse = (wire) => {
      wires.push(wire);
      return wire.includes(FULL[1])
        ? Object.assign(new Error('Bad picture'), { status: 400 })
        : undefined;
    };
    await expect(
      look(Providers.OPENAI, { count: 3, keepArtifacts: LIMITS, refuse })
    ).rejects.toThrow('Bad picture');
    expect(wires.map(pictures)).toEqual(['', 'F0', 'F0 F1', 'F1']);
  });

  it('does not repeat a request that failed for another reason', async () => {
    const wires: string[] = [];
    const refuse: Refuse = (wire) => {
      wires.push(wire);
      return pictures(wire) === 'F0 F1'
        ? Object.assign(new Error('Overloaded'), { status: 529 })
        : undefined;
    };
    await expect(
      look(Providers.ANTHROPIC, { count: 3, keepArtifacts: LIMITS, refuse })
    ).rejects.toThrow('Overloaded');
    expect(wires).toHaveLength(3);
  });

  it('lets the oldest leave when the context is too small for all', async () => {
    const wires = await look(Providers.ANTHROPIC, {
      count: 4,
      keepArtifacts: { ...LIMITS, dropAtOnce: 1, previews: 1 },
      maxContextTokens: 2_700,
    });
    expect(wires.map(pictures).slice(1)).toEqual([
      'F0',
      'F0 F1',
      's0 F1 F2',
      's1 F2 F3',
    ]);
  });

  it('shows a fallback of another kind the same pictures', async () => {
    const wires: string[] = [];
    const spy = jest
      .spyOn(init, 'initializeModel')
      .mockReturnValue(
        new LookingModel(Providers.OPENAI, 2, wires) as ReturnType<
          typeof init.initializeModel
        >
      );
    try {
      await look(Providers.ANTHROPIC, {
        count: 2,
        keepArtifacts: LIMITS,
        fallback: Providers.OPENAI,
        refuse: (wire) =>
          pictures(wire) === 'F0 F1'
            ? Object.assign(new Error('Unavailable'), { status: 503 })
            : undefined,
      });
    } finally {
      spy.mockRestore();
    }
    expect(wires.map(pictures)).toEqual(['F0 F1']);
  });

  it('sends no picture to a model without image input', async () => {
    const options = { count: 3, vision: false };
    const wires = await look(Providers.OPENAI, {
      ...options,
      keepArtifacts: LIMITS,
    });
    expect(wires.map(pictures)).toEqual(['', '', '', '']);
    expect(wires).toEqual(await look(Providers.OPENAI, options));
  });
});

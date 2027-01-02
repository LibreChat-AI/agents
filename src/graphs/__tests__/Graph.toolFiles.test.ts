import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { AIMessage, HumanMessage, ToolMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { pinFirstPartyOpenAIEnv } from '@/test/openaiEnv';
import { AgentContext } from '@/agents/AgentContext';
import { ToolNode } from '@/tools/ToolNode';
import { Providers } from '@/common';
import { Run } from '@/run';

pinFirstPartyOpenAIEnv();

type Block = Exclude<ToolMessage['content'], string>[number];

const data = 'A'.repeat(2_000_000);
const part = (text: string): Block => ({
  type: 'input_text',
  text,
});
const file: Block = {
  type: 'input_file',
  filename: 'a.pdf',
  file_data: `data:application/pdf;base64,${data}`,
};
const content = [part('before'), file, part('after')];
const history = (): BaseMessage[] => [
  new HumanMessage('Look'),
  new AIMessage({
    content: '',
    tool_calls: [{ id: 'call_1', name: 'lookup', args: {}, type: 'tool_call' }],
  }),
  new ToolMessage({ content, tool_call_id: 'call_1', name: 'lookup' }),
  new HumanMessage('What does it say?'),
];
const lookup = tool(async () => 'found', {
  name: 'lookup',
  description: 'Looks something up',
  schema: z.object({}),
});
/** One token per 1,000 characters is enough to rank a file against a window. */
const tokenCounter: t.TokenCounter = (message) =>
  Math.ceil(JSON.stringify(message.content).length / 1_000) + 1;

type Body = { input?: { type?: string; role?: string }[]; messages?: unknown };

async function run(
  llm: { useResponsesApi: boolean },
  tools: t.GraphTools | undefined,
  fallback?: { useResponsesApi: boolean }
): Promise<Body[]> {
  const bodies: Body[] = [];
  const options = (useResponsesApi: boolean): t.OpenAIClientOptions => ({
    model: 'gpt-4.1',
    apiKey: 'test',
    maxRetries: 0,
    useResponsesApi,
    configuration: {
      fetch: async (_, init) => {
        bodies.push(JSON.parse(String(init?.body)));
        return new Response('{"error":{"message":"stop"}}', {
          status: 400,
          headers: { 'Content-Type': 'application/json' },
        });
      },
    },
  });
  const instance = await Run.create<t.IState>({
    runId: 'tool-files',
    graphConfig: {
      type: 'standard',
      llmConfig: {
        provider: Providers.OPENAI,
        ...options(llm.useResponsesApi),
        ...(fallback != null && {
          fallbacks: [
            {
              provider: Providers.OPENAI,
              clientOptions: options(fallback.useResponsesApi),
            },
          ],
        }),
      },
      maxContextTokens: 200_000,
      tools,
    },
    tokenCounter,
    indexTokenCountMap: Object.fromEntries(
      history().map((message, i) => [String(i), tokenCounter(message)])
    ),
  });
  await instance
    .processStream(
      { messages: history() },
      { configurable: { thread_id: 'tool-files' }, version: 'v2' }
    )
    .catch(() => undefined);
  return bodies;
}

describe('files in tool results through the graph', () => {
  it('reaches Responses as typed parts for an agent with tools', async () => {
    const [body] = await run({ useResponsesApi: true }, [lookup]);
    expect(body.input).toContainEqual(
      expect.objectContaining({ type: 'function_call_output', output: content })
    );
  });

  it('reaches Responses as a typed part for an agent without tools', async () => {
    const [body] = await run({ useResponsesApi: true }, undefined);
    const folded = JSON.stringify(
      body.input?.map((item) => ('content' in item ? item.content : item))
    );
    expect(folded).toContain(JSON.stringify(file.filename));
    expect(body.input).toContainEqual(
      expect.objectContaining({
        role: 'user',
        content: [
          expect.objectContaining({ type: 'input_text' }),
          expect.objectContaining(file),
          expect.objectContaining({ type: 'input_text' }),
        ],
      })
    );
    expect(folded.split(data)).toHaveLength(2);
  });

  it('gives a fallback without tools a note instead of base64 text', async () => {
    const [, fallback] = await run({ useResponsesApi: true }, undefined, {
      useResponsesApi: false,
    });
    expect(JSON.stringify(fallback.messages)).toContain('left out: 1.5 MB');
    expect(JSON.stringify(fallback.messages)).not.toContain('AAAA');
  });

  it('settles the same history separately for a fallback', async () => {
    const [primary, fallback] = await run({ useResponsesApi: true }, [lookup], {
      useResponsesApi: false,
    });
    expect(primary.input).toContainEqual(
      expect.objectContaining({ type: 'function_call_output', output: content })
    );
    expect(JSON.stringify(fallback.messages)).toContain('a.pdf');
    expect(JSON.stringify(fallback.messages)).toContain('left out: 1.5 MB');
    expect(JSON.stringify(fallback.messages)).not.toContain('AAAA');
  });
});

it('counts the file in the projected context usage', () => {
  const project = (useResponsesApi: boolean): number | undefined =>
    AgentContext.fromConfig(
      {
        agentId: 'agent',
        provider: Providers.OPENAI,
        clientOptions: { model: 'gpt-4.1', apiKey: 'test', useResponsesApi },
        maxContextTokens: 200_000,
      },
      tokenCounter
    ).projectContextUsage(history())?.prePruneContextTokens;
  expect(project(true)).toBeGreaterThan(2_000);
  expect(project(false)).toBeLessThan(100);
});

describe('a live tool result', () => {
  const live = async (
    chars: number
  ): Promise<ToolMessage['content'] | undefined> => {
    const small = {
      ...file,
      file_data: `data:application/pdf;base64,${'A'.repeat(chars)}`,
    };
    const node = new ToolNode({
      tools: [
        tool(async () => [[part('before'), small], undefined], {
          name: 'lookup',
          description: 'Looks something up',
          schema: z.object({}),
          responseFormat: 'content_and_artifact',
        }),
      ],
      maxToolResultChars: 10_000,
    });
    const result: { messages: ToolMessage[] } = await node.invoke({
      messages: [history()[1]],
    });
    return result.messages[0].content;
  };

  it('keeps an input_file within the live limit as a part', async () => {
    expect(await live(4_000)).toEqual([
      part('before'),
      expect.objectContaining({ type: 'input_file' }),
    ]);
  });

  it('leaves a note for one over the live limit', async () => {
    const sent = JSON.stringify(await live(40_000));
    expect(sent).toContain('[File \\"a.pdf\\" left out: 0.03 MB');
    expect(sent).not.toContain('AAAA');
  });
});

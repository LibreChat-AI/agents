import { config } from 'dotenv';
config();
import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { HumanMessage } from '@langchain/core/messages';
import type { BaseMessage, UsageMetadata } from '@langchain/core/messages';
import type * as t from '@/types';
import { OPENAI_LIVE_TEST_MODEL } from '@/utils/llmConfig';
import { ModelEndHandler } from '@/events';
import { GraphEvents, Providers } from '@/common';
import { hasEnv } from './spec.utils';
import { Run } from '@/run';

type SentItem = {
  type?: string;
  role?: string;
  output?: unknown;
  content?: unknown;
  tool_calls?: unknown[];
  encrypted_content?: string;
};
type SentRequest = { input?: SentItem[]; messages?: SentItem[] };

/** Nothing in the prompt lets the model guess it, so an answer with it has used the tool. */
const SHELF_CODE = 'QX-4417';
const describeIfOpenAI = hasEnv('OPENAI_API_KEY') ? describe : describe.skip;

describeIfOpenAI.each([
  {
    api: 'Responses',
    options: {
      useResponsesApi: true,
      reasoning: { effort: 'medium' },
      modelKwargs: { store: false },
    },
  },
  {
    api: 'Chat Completions',
    /** Current models take function tools on this API only without reasoning. */
    options: { reasoning: { effort: 'none' } },
  },
])('OpenAI tool rounds ($api API)', ({ api, options }) => {
  jest.setTimeout(90_000);
  const isResponses = api === 'Responses';

  async function runTurn(
    messages: BaseMessage[],
    lookups: string[]
  ): Promise<{
    requests: SentRequest[];
    usage: UsageMetadata[];
    messages: BaseMessage[];
  }> {
    const requests: SentRequest[] = [];
    const usage: UsageMetadata[] = [];
    const run = await Run.create<t.IState>({
      runId: `openai-tools-${isResponses ? 'responses' : 'completions'}`,
      graphConfig: {
        type: 'standard',
        llmConfig: {
          provider: Providers.OPENAI,
          model: OPENAI_LIVE_TEST_MODEL,
          streaming: true,
          streamUsage: true,
          ...options,
          configuration: {
            fetch: async (url: RequestInfo | URL, init?: RequestInit) => {
              requests.push(JSON.parse(String(init?.body)) as SentRequest);
              return fetch(url, init);
            },
          },
        } as t.LLMConfig,
        tools: [
          tool(
            async ({ item }) => {
              lookups.push(item);
              return `Shelf code: ${SHELF_CODE}`;
            },
            {
              name: 'find_shelf',
              description: 'Finds the shelf code of an item in the warehouse.',
              schema: z.object({ item: z.string() }),
            }
          ),
        ],
        instructions:
          'You help in a warehouse. Look shelf codes up with the tool, never guess them, and repeat them exactly.',
      },
      customHandlers: {
        [GraphEvents.CHAT_MODEL_END]: new ModelEndHandler(usage),
      },
      skipCleanup: true,
    });
    await run.processStream(
      { messages },
      { configurable: { thread_id: 'openai-tools' }, version: 'v2' }
    );
    return { requests, usage, messages: run.getRunMessages() ?? [] };
  }

  it('runs a tool, answers from its result and accepts the whole turn as history', async () => {
    const lookups: string[] = [];
    const question = new HumanMessage(
      'Which shelf are the blue lamps on? Plan the lookup, then answer with the code.'
    );
    const first = await runTurn([question], lookups);

    expect(lookups.length).toBeGreaterThan(0);
    expect(lookups[0]).toMatch(/lamp/i);
    expect(first.messages.at(-1)?.text).toContain(SHELF_CODE);
    expect(first.requests.length).toBeGreaterThan(1);
    expect(first.usage).toHaveLength(first.requests.length);
    for (const { input_tokens, output_tokens } of first.usage) {
      expect(input_tokens).toBeGreaterThan(0);
      expect(output_tokens).toBeGreaterThan(0);
    }

    const lookupsBefore = lookups.length;
    const second = await runTurn(
      [
        question,
        ...first.messages,
        new HumanMessage('Repeat that code. Do not look it up again.'),
      ],
      lookups
    );
    expect(second.messages.at(-1)?.text).toContain(SHELF_CODE);
    expect(lookups).toHaveLength(lookupsBefore);

    /** Both the second call of the first turn and the next turn send the tool round back. */
    for (const request of [first.requests[1], second.requests[0]]) {
      if (!isResponses) {
        const sent = request.messages ?? [];
        expect(sent.some((item) => (item.tool_calls?.length ?? 0) > 0)).toBe(
          true
        );
        expect(sent.some((item) => item.role === 'tool')).toBe(true);
        continue;
      }
      const sent = request.input ?? [];
      expect(sent.map((item) => item.type)).toEqual(
        expect.arrayContaining([
          'reasoning',
          'function_call',
          'function_call_output',
        ])
      );
      for (const item of sent.filter(({ type }) => type === 'reasoning')) {
        expect(item.encrypted_content).toEqual(expect.any(String));
        expect(item.encrypted_content).not.toBe('');
      }
    }
  });
});

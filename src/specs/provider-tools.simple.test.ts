import { config } from 'dotenv';
config();
import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { HumanMessage } from '@langchain/core/messages';
import type { BaseMessage, UsageMetadata } from '@langchain/core/messages';
import type * as t from '@/types';
import { getLLMConfig } from '@/utils/llmConfig';
import { GraphEvents, Providers } from '@/common';
import { ModelEndHandler } from '@/events';
import { hasEveryEnv } from './spec.utils';
import { Run } from '@/run';

/** Nothing in the prompt lets the model guess it, so an answer with it has used the tool. */
const SHELF_CODE = 'QX-4417';

const providers: { provider: Providers; env: string[] }[] = [
  { provider: Providers.GOOGLE, env: ['GOOGLE_API_KEY'] },
  {
    provider: Providers.BEDROCK,
    env: [
      'BEDROCK_AWS_REGION',
      'BEDROCK_AWS_ACCESS_KEY_ID',
      'BEDROCK_AWS_SECRET_ACCESS_KEY',
    ],
  },
];

for (const { provider, env } of providers) {
  const describeIfKeys = hasEveryEnv(env) ? describe : describe.skip;

  describeIfKeys(`Tool rounds (${provider})`, () => {
    jest.setTimeout(90_000);

    async function runTurn(
      messages: BaseMessage[],
      lookups: string[]
    ): Promise<{ usage: UsageMetadata[]; messages: BaseMessage[] }> {
      const usage: UsageMetadata[] = [];
      const run = await Run.create<t.IState>({
        runId: `tools-${provider}`,
        graphConfig: {
          type: 'standard',
          llmConfig: getLLMConfig(provider),
          tools: [
            tool(
              async ({ item }) => {
                lookups.push(item);
                return `Shelf code: ${SHELF_CODE}`;
              },
              {
                name: 'find_shelf',
                description:
                  'Finds the shelf code of an item in the warehouse.',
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
        { configurable: { thread_id: `tools-${provider}` }, version: 'v2' }
      );
      return { usage, messages: run.getRunMessages() ?? [] };
    }

    it('runs a tool, answers from its result and accepts the whole turn as history', async () => {
      const lookups: string[] = [];
      const question = new HumanMessage('Which shelf are the blue lamps on?');
      const first = await runTurn([question], lookups);

      expect(lookups.length).toBeGreaterThan(0);
      expect(lookups[0]).toMatch(/lamp/i);
      expect(first.messages.at(-1)?.text).toContain(SHELF_CODE);
      expect(first.usage.length).toBeGreaterThan(1);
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
    });
  });
}

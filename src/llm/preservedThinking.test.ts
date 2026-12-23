import { z } from 'zod';
import type * as t from '@/types';
import { CustomChatBedrockConverse } from '@/llm/bedrock';
import { createTitleRunnable } from '@/utils/title';
import { CustomAnthropic } from '@/llm/anthropic';
import { initializeModel } from '@/llm/init';
import { Providers } from '@/common';

const BINDING_BETA = 'thinking-binding-controls-2026-08-01';
const binding = { prefix_mismatch_behavior: 'drop_block' };

const anthropic = (options: Record<string, unknown>): CustomAnthropic =>
  initializeModel({
    provider: Providers.ANTHROPIC,
    clientOptions: {
      apiKey: 'testing',
      ...options,
    } as t.AnthropicClientOptions,
  }) as unknown as CustomAnthropic;

const bedrock = (options: Record<string, unknown>): CustomChatBedrockConverse =>
  initializeModel({
    provider: Providers.BEDROCK,
    clientOptions: {
      region: 'us-east-1',
      credentials: { accessKeyId: 'test', secretAccessKey: 'test' },
      ...options,
    } as t.BedrockAnthropicInput,
  }) as unknown as CustomChatBedrockConverse;

describe('models the SDK builds for Claude with preserved thinking', () => {
  it.each(['claude-opus-5-6', 'claude-sonnet-5-6', 'claude-fable-5-2'])(
    'asks Anthropic to drop mismatched blocks for %s',
    (model) => {
      const params = anthropic({
        model,
        thinking: { type: 'adaptive', display: 'summarized' },
      }).invocationParams({});

      expect(params.thinking).toEqual({
        type: 'adaptive',
        display: 'summarized',
        block_binding: binding,
      });
      expect(params.betas).toContain(BINDING_BETA);
    }
  );

  it('leaves other models and an explicit opt-out alone', () => {
    for (const options of [
      { model: 'claude-opus-5' },
      { model: 'claude-opus-5-6', dropMismatchedThinkingBlocks: false },
    ]) {
      const params = anthropic({
        ...options,
        thinking: { type: 'adaptive' },
      }).invocationParams({});
      expect(params.thinking).toEqual({ type: 'adaptive' });
      expect(params.betas).not.toContain(BINDING_BETA);
    }
  });

  it('keeps the binding the host chose', () => {
    const thinking = {
      type: 'adaptive',
      block_binding: { prefix_mismatch_behavior: 'error' },
    };
    expect(
      anthropic({ model: 'claude-opus-5-6', thinking }).invocationParams({})
        .thinking
    ).toEqual(thinking);
  });

  it('keeps the display beta of an agent that replays its reasoning', () => {
    const display = 'thinking-display-updates-2026-08-18';
    const { betas } = anthropic({
      model: 'claude-opus-5-6',
      thinking: { type: 'adaptive', display: 'updates' },
      dropMismatchedThinkingBlocks: true,
      clientOptions: { defaultHeaders: { 'anthropic-beta': display } },
    }).invocationParams({});

    expect(betas).toEqual([BINDING_BETA, display]);
  });

  it('leaves the headers of a client the host builds alone', () => {
    const params = anthropic({
      model: 'claude-opus-5-6',
      createClient: () => ({}),
      clientOptions: { defaultHeaders: { 'anthropic-beta': 'host-a' } },
    }).invocationParams({});

    expect(params.thinking).toBeUndefined();
    expect(params.betas).toEqual([]);
  });

  it.each([
    ['a plain object', { 'Anthropic-Beta': 'host-a, host-b' }],
    ['Headers', new Headers({ 'anthropic-beta': 'host-a,host-b' })],
  ])('keeps beta headers the host set through %s', async (_, headers) => {
    let sent: string | null = null;
    const model = anthropic({
      model: 'claude-opus-5-6',
      clientOptions: {
        defaultHeaders: headers,
        fetch: async (_url: unknown, init?: RequestInit) => {
          sent = new Headers(init?.headers).get('anthropic-beta');
          return new Response(
            JSON.stringify({
              id: 'msg_1',
              type: 'message',
              role: 'assistant',
              model: 'claude-opus-5-6',
              content: [{ type: 'text', text: 'ok' }],
              stop_reason: 'end_turn',
              usage: { input_tokens: 1, output_tokens: 1 },
            }),
            { headers: { 'content-type': 'application/json' } }
          );
        },
      },
    });

    await model.invoke('hi');

    expect(sent).toBe(`${BINDING_BETA},host-a,host-b`);
  });

  it('retries without rejected reasoning on Bedrock', () => {
    expect(
      bedrock({ model: 'global.anthropic.claude-opus-5-6' })
        .retryWithoutReasoningOnRejection
    ).toBe(true);
    expect(
      bedrock({ model: 'anthropic.claude-opus-5' })
        .retryWithoutReasoningOnRejection
    ).toBeUndefined();
    expect(
      bedrock({
        model: 'anthropic.claude-opus-5-6',
        retryWithoutReasoningOnRejection: false,
      }).retryWithoutReasoningOnRejection
    ).toBe(false);
  });
});

describe('structured titles', () => {
  it.each(['claude-opus-5-6', 'claude-sonnet-5-5'])(
    'use native JSON output on %s instead of a forced tool',
    async (model) => {
      let body: Record<string, unknown> = {};
      const chat = anthropic({
        model,
        clientOptions: {
          fetch: async (_url: unknown, init?: RequestInit) => {
            body = JSON.parse(String(init?.body));
            return new Response(
              JSON.stringify({
                id: 'msg_1',
                type: 'message',
                role: 'assistant',
                model,
                content: [
                  { type: 'thinking', thinking: '', signature: 'SIG' },
                  {
                    type: 'text',
                    text: '{"language":"English","title":"Trip Plans"}',
                  },
                ],
                stop_reason: 'end_turn',
                usage: { input_tokens: 1, output_tokens: 1 },
              }),
              { headers: { 'content-type': 'application/json' } }
            );
          },
        },
      });
      const title = await createTitleRunnable(chat);

      expect(
        await title.invoke({ convo: 'User: hi', inputText: 'hi' })
      ).toEqual({ language: 'English', title: 'Trip Plans' });
      expect(body.tool_choice).toBeUndefined();
      expect(body.tools).toBeUndefined();
      expect(body.output_config).toMatchObject({
        format: {
          type: 'json_schema',
          schema: { additionalProperties: false },
        },
      });
    }
  );
});

describe('structured output on Claude models without forced tool use', () => {
  const requestFor = async (
    model: string
  ): Promise<{ tool_choice?: unknown; tools?: unknown[] }> => {
    let body: { tool_choice?: unknown; tools?: unknown[] } = {};
    const chat = new CustomAnthropic({
      model,
      apiKey: 'testing',
      clientOptions: {
        fetch: async (_url: unknown, init?: RequestInit) => {
          body = JSON.parse(String(init?.body));
          return new Response(
            JSON.stringify({
              id: 'msg_1',
              type: 'message',
              role: 'assistant',
              model,
              content: [
                {
                  type: 'tool_use',
                  id: 'toolu_1',
                  name: 'answer',
                  input: { value: 'yes' },
                },
              ],
              stop_reason: 'tool_use',
              usage: { input_tokens: 1, output_tokens: 1 },
            }),
            { headers: { 'content-type': 'application/json' } }
          );
        },
      },
    });
    const structured = chat.withStructuredOutput(
      z.object({ value: z.string() }),
      { name: 'answer', strict: true }
    );
    expect(await structured.invoke('hi')).toEqual({ value: 'yes' });
    return body;
  };

  it.each([
    'claude-opus-5-5',
    'claude-opus-5-6',
    'claude-sonnet-5-6',
    'claude-fable-5-1',
  ])('leaves the tool choice to %s', async (model) => {
    const body = await requestFor(model);
    expect(body.tool_choice).toBeUndefined();
    expect(body.tools).toEqual([expect.objectContaining({ strict: true })]);
  });

  it.each(['claude-opus-5', 'claude-haiku-5-5'])(
    'still forces the tool on %s',
    async (model) => {
      expect((await requestFor(model)).tool_choice).toEqual({
        type: 'tool',
        name: 'answer',
      });
    }
  );
});

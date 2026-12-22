import { HumanMessage } from '@langchain/core/messages';
import { BaseCallbackHandler } from '@langchain/core/callbacks/base';
import type { ProviderTextProtection } from '@/protection/providerText';
import type * as t from '@/types';
import { attemptInvoke, tryFallbackProviders } from '@/llm/invoke';
import { CustomAnthropic } from '@/llm/anthropic';
import { Providers } from '@/common';

type Fields = Record<string, unknown>;
type Parts = {
  message?: Fields;
  usage?: Fields;
  delta?: Fields;
  event?: Fields;
};

const PROSE = 'call me at my home address';
const policy: ProviderTextProtection = {
  version: 1,
  timeoutMs: 10_000,
  maxAttemptBytes: 64 * 1024,
  maxBufferedBytes: 256 * 1024,
  classify: () => 'prose',
  inspect: () => ({
    version: 1,
    ok: true,
    value: { content: 'Checked', replacements: 1, categories: [] },
  }),
};

/** What the API reports beside the content of an ordinary response. */
const usage = {
  input_tokens: 10,
  output_tokens: 1,
  cache_creation_input_tokens: 0,
  cache_read_input_tokens: 0,
  cache_creation: {
    ephemeral_5m_input_tokens: 0,
    ephemeral_1h_input_tokens: 0,
  },
  output_tokens_details: { thinking_tokens: 0 },
  server_tool_use: null,
  service_tier: 'standard',
  inference_geo: 'global',
  speed: 'standard',
  iterations: null,
  fallback_credit: null,
};
const nulls = {
  container: null,
  context_management: null,
  diagnostics: null,
  stop_details: null,
};
const container = {
  id: 'container_01',
  expires_at: '2026-12-22T00:00:00.000000+00:00',
  skills: [{ skill_id: 'xlsx', type: 'anthropic', version: 'latest' }],
};
const context_management = {
  applied_edits: [
    {
      type: 'clear_tool_uses_20250919',
      cleared_tool_uses: 1,
      cleared_input_tokens: 5,
    },
  ],
};
const dropped = {
  type: 'thinking_dropped',
  path: 'messages.1.content.0',
  reason: 'prefix_binding_mismatch',
};
const refusal = {
  type: 'refusal',
  category: 'cyber',
  explanation: PROSE,
  fallback_credit_token: 'opaque-token',
  fallback_has_prefill_claim: false,
  recommended_model: null,
};
const iterations = [
  { type: 'message', model: 'claude-opus-5-6', input_tokens: 1 },
  { type: 'fallback_message', model: 'claude-opus-4-8', input_tokens: 1 },
];

function stream(parts: Parts): Response {
  const frames = [
    {
      type: 'message_start',
      message: {
        id: 'msg_1',
        type: 'message',
        role: 'assistant',
        model: 'claude-opus-5-6',
        content: [],
        stop_reason: null,
        stop_sequence: null,
        ...nulls,
        input_transformations: [],
        ...parts.message,
        usage: { ...usage, ...parts.usage },
      },
    },
    {
      type: 'content_block_start',
      index: 0,
      content_block: { type: 'text', text: '' },
    },
    {
      type: 'content_block_delta',
      index: 0,
      delta: { type: 'text_delta', text: 'Raw' },
    },
    { type: 'content_block_stop', index: 0 },
    {
      type: 'message_delta',
      delta: {
        stop_reason: 'end_turn',
        stop_sequence: null,
        container: null,
        stop_details: null,
        ...parts.delta,
      },
      usage: { ...usage, output_tokens: 5, ...parts.usage },
      context_management: null,
      ...parts.event,
    },
    { type: 'message_stop' },
  ];
  return new Response(
    frames
      .map(
        (frame) => `event: ${frame.type}\ndata: ${JSON.stringify(frame)}\n\n`
      )
      .join(''),
    { headers: { 'content-type': 'text/event-stream' } }
  );
}

const whole = (parts: Parts): Response =>
  Response.json({
    id: 'msg_1',
    type: 'message',
    role: 'assistant',
    model: 'claude-opus-5-6',
    content: [{ type: 'text', text: 'Raw' }],
    stop_reason: 'end_turn',
    stop_sequence: null,
    ...nulls,
    input_transformations: [],
    ...parts.message,
    ...parts.delta,
    ...parts.event,
    usage: { ...usage, ...parts.usage },
  });

const options = (response: Response, streaming: boolean): t.ClientOptions =>
  ({
    apiKey: 'test',
    model: 'claude-opus-5-6',
    streaming,
    maxRetries: 0,
    _lc_stream_delay: 0,
    clientOptions: { maxRetries: 0, fetch: async () => response },
  }) as unknown as t.ClientOptions;

/** Everything the caller, a stream consumer, and a callback receive. */
async function call(
  parts: Parts,
  path: 'streaming' | 'non-streaming' | 'fallback'
): Promise<{ message: t.BaseGraphState['messages'][number]; seen: string }> {
  const seen: string[] = [];
  const callback = BaseCallbackHandler.fromMethods({
    handleLLMEnd: (output): void => {
      seen.push(JSON.stringify(output));
    },
  });
  callback.awaitHandlers = true;
  const streaming = path !== 'non-streaming';
  const clientOptions = options(
    streaming ? stream(parts) : whole(parts),
    streaming
  );
  const model = new CustomAnthropic(clientOptions as never);
  model.disableStreaming = !streaming;
  const shared = {
    messages: [new HumanMessage('q')],
    onChunk: (chunk: unknown): void => {
      seen.push(JSON.stringify(chunk));
    },
    providerTextProtection: policy,
  };
  const config = { callbacks: [callback] };
  const result =
    path === 'fallback'
      ? await tryFallbackProviders({
        ...shared,
        fallbacks: [{ provider: Providers.ANTHROPIC, clientOptions }],
        primaryError: new Error('overloaded'),
        config,
      })
      : await attemptInvoke(
        {
          ...shared,
          model: model as unknown as t.ChatModel,
          provider: Providers.ANTHROPIC,
        },
        config
      );
  const message = result!.messages![0];
  seen.push(JSON.stringify(message));
  return { message, seen: seen.join('\n') };
}

const paths = ['streaming', 'non-streaming', 'fallback'] as const;

describe.each(paths)(
  'Anthropic response fields under text protection (%s)',
  (path) => {
    it.each<[string, Parts]>([
      ['an ordinary response', {}],
      [
        'a dropped thinking block',
        { message: { input_transformations: [dropped] } },
      ],
      [
        'a list on the last event',
        { event: { input_transformations: [dropped] }, usage: { iterations } },
      ],
      ['a container', { message: { container }, delta: { container } }],
      ['context edits', { event: { context_management } }],
      [
        'cache diagnostics',
        {
          message: {
            diagnostics: {
              cache_miss_reason: {
                type: 'tools_changed',
                cache_missed_input_tokens: 9,
              },
            },
          },
        },
      ],
      [
        'fallback credit',
        {
          usage: {
            fallback_credit: {
              status: {
                type: 'not_applied',
                reason: 'variant_fields_present',
                remove_to_redeem: ['output_config.effort'],
              },
            },
          },
        },
      ],
    ])('accepts %s', async (_name, parts) => {
      const { message, seen } = await call(parts, path);

      expect(JSON.stringify(message.content)).toContain('Checked');
      expect(seen).not.toContain('Raw');
      expect(JSON.stringify(message)).not.toMatch(
        /transformations|dropped_thinking/
      );
    });

    it('keeps the category of a refusal, without its free text or token', async () => {
      const { message, seen } = await call(
        { delta: { stop_reason: 'refusal', stop_details: refusal } },
        path
      );

      expect(message.additional_kwargs).toMatchObject({
        stop_reason: 'refusal',
        stop_details: { type: 'refusal', category: 'cyber' },
      });
      expect(seen).not.toContain(PROSE);
      expect(seen).not.toContain('opaque-token');
    });

    it.each<[string, Parts]>([
      ['an unknown field', { message: { note: PROSE } }],
      ['an unknown field that is null', { message: { note: null } }],
      ['text in usage', { usage: { service_tier: PROSE } }],
      ['an unknown text field in usage', { usage: { note: 'text' } }],
      [
        'text in a container',
        { message: { container: { ...container, id: PROSE } } },
      ],
      [
        'an unknown container field',
        { message: { container: { ...container, note: 'x' } } },
      ],
      [
        'text in a context edit',
        {
          message: { context_management: { applied_edits: [{ type: PROSE }] } },
        },
      ],
      [
        'text in diagnostics',
        { message: { diagnostics: { cache_miss_reason: { type: PROSE } } } },
      ],
      [
        'text in a refusal category',
        { message: { stop_details: { ...refusal, category: PROSE } } },
      ],
    ])('still refuses %s', async (_name, parts) => {
      await expect(call(parts, path)).rejects.toMatchObject({
        name: 'ProviderTextProtectionError',
      });
    });
  }
);

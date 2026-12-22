import {
  AIMessageChunk,
  HumanMessage,
  ToolMessage,
} from '@langchain/core/messages';
import type { CustomAnthropicInput } from './index';
import {
  _convertMessagesToAnthropicPayload,
  stripUnsupportedAssistantPrefill,
} from './utils/message_inputs';
import { _makeMessageChunkFromAnthropicEvent } from './utils/message_outputs';
import { CustomAnthropic } from './index';

const paramsFor = (
  model: string,
  fields: CustomAnthropicInput
): ReturnType<CustomAnthropic['invocationParams']> =>
  new CustomAnthropic({
    model,
    apiKey: 'testing',
    ...fields,
  }).invocationParams({});

describe('Claude 4.7 and later request rules', () => {
  const laterModels = [
    'claude-opus-4-7',
    'claude-opus-4-8',
    'claude-opus-5',
    'claude-sonnet-5',
    'claude-opus-5-5',
    'claude-sonnet-5-5',
    'claude-haiku-5-5',
    'claude-fable-5-2',
    'claude-opus-5-6',
    'claude-sonnet-5-6',
    'claude-sonnet-5-6@20261201',
  ];
  const earlierModels = [
    'claude-opus-4-20250514',
    'claude-opus-4-6',
    'claude-sonnet-4-6',
    'claude-haiku-4-5-20251001',
    'claude-3-7-sonnet-20250219',
  ];

  test.each(laterModels)('omits default sampling params for %s', (model) => {
    const params = paramsFor(model, { temperature: 1, topP: 1 });

    expect(params).not.toHaveProperty('temperature');
    expect(params).not.toHaveProperty('top_p');
    expect(params).not.toHaveProperty('top_k');
  });

  test.each(laterModels)('rejects sampling params for %s', (model) => {
    expect(() => paramsFor(model, { temperature: 0.1 })).toThrow(
      `temperature is not supported for ${model} when set to non-default values`
    );
    expect(paramsFor(model, { topP: 0.99 })).not.toHaveProperty('top_p');
    expect(() => paramsFor(model, { topP: 0.9 })).toThrow(
      `topP is not supported for ${model} when set to non-default values`
    );
    expect(() => paramsFor(model, { topK: 40 })).toThrow(
      `topK is not supported for ${model}`
    );
  });

  test.each(laterModels)('rejects extended thinking for %s', (model) => {
    expect(() =>
      paramsFor(model, { thinking: { type: 'enabled', budget_tokens: 2048 } })
    ).toThrow(
      `thinking.type="enabled" is not supported for ${model}; use thinking.type="adaptive" instead`
    );
  });

  test.each(laterModels)('adds the task budget beta for %s', (model) => {
    const params = paramsFor(model, {
      outputConfig: {
        task_budget: { type: 'tokens', total: 128000 },
      } as CustomAnthropicInput['outputConfig'],
    });

    expect(params.betas).toContain('task-budgets-2026-03-13');
  });

  test.each(earlierModels)('keeps the earlier rules for %s', (model) => {
    expect(paramsFor(model, { temperature: 0.1, topK: 40 })).toMatchObject({
      temperature: 0.1,
      top_k: 40,
    });
    expect(
      paramsFor(model, { thinking: { type: 'enabled', budget_tokens: 2048 } })
        .thinking
    ).toEqual({ type: 'enabled', budget_tokens: 2048 });
    expect(
      paramsFor(model, {
        outputConfig: {
          task_budget: { type: 'tokens', total: 128000 },
        } as CustomAnthropicInput['outputConfig'],
      }).betas
    ).not.toContain('task-budgets-2026-03-13');
  });

  test.each([
    'claude-opus-5-5',
    'claude-sonnet-5-5',
    'claude-haiku-5-5',
    'claude-fable-5-1',
    'claude-mythos-5-2',
    'claude-opus-5-6',
    'claude-sonnet-5-6',
  ])('binds the default thinking of %s when thinking is unset', (model) => {
    const params = paramsFor(model, { dropMismatchedThinkingBlocks: true });

    expect(params.thinking).toEqual({
      type: 'adaptive',
      block_binding: { prefix_mismatch_behavior: 'drop_block' },
    });
    expect(params.betas).toContain('thinking-binding-controls-2026-08-01');
    expect(
      paramsFor(model, { dropMismatchedThinkingBlocks: false }).thinking
    ).toBeUndefined();
  });

  test.each([
    'claude-opus-4-8',
    'claude-opus-5',
    'claude-sonnet-5',
    'claude-fable-5',
  ])(
    'leaves unset thinking alone for %s, which does not bind its blocks',
    (model) => {
      const params = paramsFor(model, { dropMismatchedThinkingBlocks: true });

      expect(params.thinking).toBeUndefined();
      expect(params.betas).not.toContain(
        'thinking-binding-controls-2026-08-01'
      );
    }
  );

  test('never binds thinking that is turned off', () => {
    const params = paramsFor('claude-haiku-5-5', {
      thinking: { type: 'disabled' },
      dropMismatchedThinkingBlocks: true,
    });

    expect(params.thinking).toEqual({ type: 'disabled' });
  });
});

describe('Claude 5.6 under the version-based rules', () => {
  test.each(['claude-opus-5-6', 'claude-sonnet-5-6'])(
    'gives %s the current-generation max_tokens default',
    (model) => {
      expect(paramsFor(model, {}).max_tokens).toBe(16384);
    }
  );

  test.each([
    'claude-opus-5-6',
    'claude-sonnet-5-6',
    'anthropic/claude-opus-5.6',
    'global.anthropic.claude-sonnet-5-6',
  ])('strips a trailing assistant prefill for %s', (model) => {
    expect(
      stripUnsupportedAssistantPrefill({
        model,
        max_tokens: 100,
        messages: [
          { role: 'user', content: 'What changed?' },
          { role: 'assistant', content: 'Draft' },
        ],
      }).messages
    ).toEqual([{ role: 'user', content: 'What changed?' }]);
  });

  test('returns streamed thinking blocks unchanged, empty ones included', () => {
    // Empty deltas arrive as keepalives until the summary; a progress block can
    // follow with no text at all.
    const events = [
      {
        type: 'content_block_start',
        index: 0,
        content_block: { type: 'thinking', thinking: '', signature: '' },
      },
      {
        type: 'content_block_delta',
        index: 0,
        delta: { type: 'thinking_delta', thinking: '' },
      },
      {
        type: 'content_block_delta',
        index: 0,
        delta: { type: 'thinking_delta', thinking: '' },
      },
      {
        type: 'content_block_delta',
        index: 0,
        delta: { type: 'thinking_delta', thinking: 'Look it up.' },
      },
      {
        type: 'content_block_delta',
        index: 0,
        delta: { type: 'signature_delta', signature: 'sig-1' },
      },
      {
        type: 'content_block_start',
        index: 1,
        content_block: { type: 'thinking', thinking: '', signature: '' },
      },
      {
        type: 'content_block_delta',
        index: 1,
        delta: { type: 'signature_delta', signature: 'sig-2' },
      },
      {
        type: 'content_block_start',
        index: 2,
        content_block: {
          type: 'tool_use',
          id: 'toolu_1',
          name: 'lookup',
          input: {},
        },
      },
      {
        type: 'content_block_delta',
        index: 2,
        delta: { type: 'input_json_delta', partial_json: '{"q":"x"}' },
      },
    ] as Parameters<typeof _makeMessageChunkFromAnthropicEvent>[0][];
    const turn = events
      .map(
        (event) =>
          _makeMessageChunkFromAnthropicEvent(event, {
            streamUsage: true,
            coerceContentToString: false,
          })!.chunk
      )
      .reduce((merged, chunk) => merged.concat(chunk) as AIMessageChunk);

    const { messages } = _convertMessagesToAnthropicPayload([
      new HumanMessage('Find x'),
      turn,
      new ToolMessage({ content: 'found', tool_call_id: 'toolu_1' }),
    ]);

    expect(messages[1].content).toEqual([
      { type: 'thinking', thinking: 'Look it up.', signature: 'sig-1' },
      { type: 'thinking', thinking: '', signature: 'sig-2' },
      { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'x' } },
    ]);
  });
});

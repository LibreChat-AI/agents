import { HumanMessage, AIMessage, ToolMessage } from '@langchain/core/messages';
import type { TPayload } from '@/types';
import {
  sliceResponsesToolRound,
  alignProviderItemsWithCall,
  OPENAI_RESPONSES_ORIGIN_KEY,
  createResponsesOutputGate,
} from './responsesToolRounds';
import { annotateMessagesForLLM, ToolOutputReferenceRegistry } from '@/tools/toolOutputReferences';
import { _convertMessagesToAnthropicPayload } from '@/llm/anthropic/utils/message_inputs';
import { Constants, ContentTypes, GraphEvents, Providers } from '@/common';
import { projectOpenAIResponsesToolMessageContent } from './core';
import { HARD_MAX_TOOL_RESULT_CHARS } from '@/utils/truncation';
import { createContentAggregator } from '@/stream';
import { formatAgentMessages } from './format';

describe('formatAgentMessages tool output reference labels', () => {
  it('restores the stored key and unresolved refs, labelled as live', () => {
    const payload: TPayload = [
      { role: 'user', content: 'go' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'c1',
              name: 'echo',
              args: '{}',
              output: 'bad',
              ref: 'tool1turn3',
              unresolved_refs: ['tool0turn0'],
            },
          },
        ],
      },
    ];

    const { messages } = formatAgentMessages(payload);
    const restored = messages.find((m) => m instanceof ToolMessage)!;
    const [wire] = annotateMessagesForLLM(
      [restored],
      new ToolOutputReferenceRegistry()
    );

    expect(restored.additional_kwargs).toMatchObject({
      _refKey: 'tool1turn3',
      _unresolvedRefs: ['tool0turn0'],
    });
    expect(wire.content).toBe(
      '[ref: tool1turn3]\nbad\n[unresolved refs: tool0turn0]'
    );
    const call = (messages.find((m) => m instanceof AIMessage) as AIMessage)
      .tool_calls?.[0];
    expect(call).not.toHaveProperty('ref');
  });

  it.each([undefined, false, 'true', {}, 1])('ignores an absent or non-boolean file omission marker (%j)', (marker) => {
    const history = (output: unknown) => formatAgentMessages([
      { role: 'user', content: 'read' },
      { role: 'assistant', content: [{ type: ContentTypes.TOOL_CALL, tool_call: {
        id: 'c', name: 'read', args: '{}', output, omittedResponsesIncompatibleFile: marker,
      } }] },
    ] as TPayload).messages;
    const ordinary = history('ordinary output');
    expect(projectOpenAIResponsesToolMessageContent(ordinary).at(-1)?.content).toBe('ordinary output');
    expect(() => projectOpenAIResponsesToolMessageContent(history([
      { type: 'file', source_type: 'base64', mime_type: 'application/pdf', data: 'QUJD' },
    ]))).toThrow(/invalid.*file/i);
    const call = (ordinary.find((message) => message instanceof AIMessage) as AIMessage).tool_calls?.[0];
    expect(call).not.toHaveProperty('omittedResponsesIncompatibleFile');
  });

  it('replays the template args and never sends resolved_args (#618)', () => {
    const payload: TPayload = [
      { role: 'user', content: 'go' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'c1',
              name: 'bash_tool',
              args: '{"command":"gzip < {{tool2turn0}}"}',
              resolved_args: `{"command":"gzip < ${'x'.repeat(5000)}"}`,
              output: 'done',
              ref: 'tool0turn1',
            },
          },
        ],
      },
    ];

    const { messages } = formatAgentMessages(payload);
    const call = (messages.find((m) => m instanceof AIMessage) as AIMessage)
      .tool_calls?.[0];

    expect(call?.args).toEqual({ command: 'gzip < {{tool2turn0}}' });
    expect(call).not.toHaveProperty('resolved_args');
    expect(JSON.stringify(messages)).not.toContain('x'.repeat(100));
  });

  it('keeps the labels the content aggregator stored with the result', () => {
    const { contentParts, aggregateContent } = createContentAggregator();
    aggregateContent({
      event: GraphEvents.ON_RUN_STEP,
      data: {
        id: 'step_1',
        stepIndex: 0,
        index: 0,
        type: 'tool_calls',
        stepDetails: {
          type: 'tool_calls',
          tool_calls: [{ id: 'c1', name: 'echo', args: '{}' }],
        },
        usage: null,
      } as never,
    });
    aggregateContent({
      event: GraphEvents.ON_RUN_STEP_COMPLETED,
      data: {
        result: {
          id: 'step_1',
          index: 0,
          type: 'tool_call',
          tool_call: {
            id: 'c1',
            name: 'echo',
            args: '{}',
            output: 'out',
            progress: 1,
            ref: 'tool0turn2',
            unresolved_refs: ['tool0turn9'],
          },
        },
      } as never,
    });

    expect(contentParts[0]).toMatchObject({
      tool_call: { ref: 'tool0turn2', unresolved_refs: ['tool0turn9'] },
    });
  });
});

describe('formatAgentMessages with tools parameter', () => {
  it('should process messages normally when tools is not provided', () => {
    const payload: TPayload = [
      { role: 'user', content: 'Hello' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'Let me check that for you.',
            tool_call_ids: ['123'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: '123',
              name: 'search',
              args: '{"query":"weather"}',
              output: 'The weather is sunny.',
            },
          },
        ],
      },
    ];

    const result = formatAgentMessages(payload);

    expect(result.messages).toHaveLength(3);
    expect(result.messages[0]).toBeInstanceOf(HumanMessage);
    expect(result.messages[1]).toBeInstanceOf(AIMessage);
    expect(result.messages[2]).toBeInstanceOf(ToolMessage);
    expect((result.messages[1] as AIMessage).tool_calls).toHaveLength(1);
    expect((result.messages[2] as ToolMessage).tool_call_id).toBe('123');
  });

  it('restores persisted structured tool output for harness accounting', () => {
    const output = [
      {
        type: ContentTypes.TEXT,
        text: JSON.stringify([
          { id: 1, value: 'first' },
          { id: 2, value: 'second' },
        ]),
      },
    ];
    const payload: TPayload = [
      { role: 'user', content: 'Query the table' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'query-1',
              name: 'run_select_query',
              args: '{}',
              output,
            },
          },
        ],
      },
    ];

    const result = formatAgentMessages(payload, { 0: 5, 1: 0 });

    const toolMessage = result.messages[2] as ToolMessage;
    expect(toolMessage).toBeInstanceOf(ToolMessage);
    expect(toolMessage.content).toEqual(output);
    expect(toolMessage.tool_call_id).toBe('query-1');
  });

  it.each([false, true])(
    'retains file declarations during stored result decoding (encoded: %s)',
    (encoded) => {
      const content = [
        { type: 'json', rows: [1] },
        { type: 'input_file', filename: 'note.pdf', file_data: 'invalid' },
      ];
      const payload: TPayload = [
        { role: 'user', content: 'Inspect the document' },
        {
          role: 'assistant',
          content: [
            {
              type: ContentTypes.TOOL_CALL,
              tool_call: {
                id: 'read-1',
                name: 'read',
                args: '{}',
                ...(encoded
                  ? { output: JSON.stringify(content), outputFormat: 'blocks' }
                  : { output: content }),
              },
            },
          ],
        },
      ];
      const { messages } = formatAgentMessages(payload);
      expect(messages[2].content).toEqual(content);
    }
  );

  it('normalizes opaque persisted tool output before provider dispatch', () => {
    const output = [{ type: 'json', rows: [{ id: 1, value: 'first' }] }];
    const payload: TPayload = [
      { role: 'user', content: 'Query the table' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'query-opaque',
              name: 'run_select_query',
              args: '{}',
              output,
            },
          },
        ],
      },
    ];

    const result = formatAgentMessages(payload);
    const toolMessage = result.messages[2] as ToolMessage;

    expect(typeof toolMessage.content).toBe('string');
    expect(toolMessage.content).toBe(JSON.stringify(output));
  });

  it('hard-caps persisted structured output without invoking toJSON', () => {
    let toJSONCalls = 0;
    const output = {
      rows: [{ value: 'x'.repeat(HARD_MAX_TOOL_RESULT_CHARS + 1_000) }],
      toJSON() {
        toJSONCalls++;
        return 'y'.repeat(HARD_MAX_TOOL_RESULT_CHARS * 2);
      },
    };
    const payload: TPayload = [
      { role: 'user', content: 'Query the table' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'query-bounded',
              name: 'run_select_query',
              args: '{}',
              output,
            },
          },
        ],
      },
    ];

    const result = formatAgentMessages(payload);
    const content = (result.messages[2] as ToolMessage).content;

    expect(toJSONCalls).toBe(0);
    expect(typeof content).toBe('string');
    expect((content as string).length).toBeLessThanOrEqual(
      HARD_MAX_TOOL_RESULT_CHARS
    );
    expect(content).toContain('truncated');
    expect(content).not.toContain('y'.repeat(1_000));
  });

  it('should filter out all tool calls when tools set is empty', () => {
    const payload: TPayload = [
      { role: 'user', content: 'What\'s the weather?' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'Let me check the weather for you.',
            tool_call_ids: ['weather_1'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'weather_1',
              name: 'check_weather',
              args: '{"location":"New York"}',
              output: 'Sunny, 75°F',
            },
          },
        ],
      },
    ];

    // Provide an empty set of allowed tools
    const allowedTools = new Set<string>();

    const result = formatAgentMessages(payload, undefined, allowedTools);

    // Should filter out the tool call, keeping only text content
    expect(result.messages).toHaveLength(2);
    expect(result.messages[0]).toBeInstanceOf(HumanMessage);
    expect(result.messages[1]).toBeInstanceOf(AIMessage);

    // The AIMessage should have no tool_calls (they were filtered out)
    expect((result.messages[1] as AIMessage).tool_calls).toHaveLength(0);
  });

  it('should filter out tool calls not in the allowed set', () => {
    const payload: TPayload = [
      { role: 'user', content: 'What\'s the weather?' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'Let me check the weather for you.',
            tool_call_ids: ['weather_1'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'weather_1',
              name: 'check_weather',
              args: '{"location":"New York"}',
              output: 'Sunny, 75°F',
            },
          },
        ],
      },
    ];

    // Provide a set of allowed tools that doesn't include 'check_weather'
    const allowedTools = new Set(['search', 'calculator']);

    const result = formatAgentMessages(payload, undefined, allowedTools);

    // Should filter out the invalid tool call, keeping text content
    expect(result.messages).toHaveLength(2);
    expect(result.messages[0]).toBeInstanceOf(HumanMessage);
    expect(result.messages[1]).toBeInstanceOf(AIMessage);

    // The AIMessage should have no tool_calls (check_weather was filtered out)
    expect((result.messages[1] as AIMessage).tool_calls).toHaveLength(0);
  });

  it('should not convert tool messages when tool is in the allowed set', () => {
    const payload: TPayload = [
      { role: 'user', content: 'What\'s the weather?' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'Let me check the weather for you.',
            tool_call_ids: ['weather_1'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'weather_1',
              name: 'check_weather',
              args: '{"location":"New York"}',
              output: 'Sunny, 75°F',
            },
          },
        ],
      },
    ];

    // Provide a set of allowed tools that includes 'check_weather'
    const allowedTools = new Set(['check_weather', 'search']);

    const result = formatAgentMessages(payload, undefined, allowedTools);

    // Should keep the original structure
    expect(result.messages).toHaveLength(3);
    expect(result.messages[0]).toBeInstanceOf(HumanMessage);
    expect(result.messages[1]).toBeInstanceOf(AIMessage);
    expect(result.messages[2]).toBeInstanceOf(ToolMessage);
  });

  it('should handle multiple tool calls with mixed allowed/disallowed tools', () => {
    const payload: TPayload = [
      {
        role: 'user',
        content: 'Tell me about the weather and calculate something',
      },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'Let me check the weather first.',
            tool_call_ids: ['weather_1'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'weather_1',
              name: 'check_weather',
              args: '{"location":"New York"}',
              output: 'Sunny, 75°F',
            },
          },
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'Now let me calculate something for you.',
            tool_call_ids: ['calc_1'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'calc_1',
              name: 'calculator',
              args: '{"expression":"1+1"}',
              output: '2',
            },
          },
        ],
      },
    ];

    // Allow calculator but not check_weather
    const allowedTools = new Set(['calculator', 'search']);

    const result = formatAgentMessages(payload, undefined, allowedTools);

    // Should keep the valid tool and omit the invalid tool without rewriting its output as text
    expect(result.messages).toHaveLength(3);
    expect(result.messages[0]).toBeInstanceOf(HumanMessage);
    expect(result.messages[1]).toBeInstanceOf(AIMessage);
    expect(result.messages[2]).toBeInstanceOf(ToolMessage);

    // The AIMessage should have the calculator tool_call
    expect((result.messages[1] as AIMessage).tool_calls).toHaveLength(1);
    expect((result.messages[1] as AIMessage).tool_calls?.[0].name).toBe(
      'calculator'
    );

    expect(result.messages[1].content).not.toContain('check_weather');
    expect(result.messages[1].content).not.toContain('Sunny, 75°F');

    // The ToolMessage should be for calculator
    expect((result.messages[2] as ToolMessage).name).toBe('calculator');
    expect(result.messages[2].content).toBe('2');
  });

  it('should update indexTokenCountMap correctly when converting tool messages', () => {
    const payload: TPayload = [
      { role: 'user', content: 'What\'s the weather?' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'Let me check the weather for you.',
            tool_call_ids: ['weather_1'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'weather_1',
              name: 'check_weather',
              args: '{"location":"New York"}',
              output: 'Sunny, 75°F',
            },
          },
        ],
      },
    ];

    const indexTokenCountMap = {
      0: 10, // 10 tokens for user message
      1: 40, // 40 tokens for assistant message with tool call
    };

    // Provide a set of allowed tools that doesn't include 'check_weather'
    const allowedTools = new Set(['search', 'calculator']);

    const result = formatAgentMessages(
      payload,
      indexTokenCountMap,
      allowedTools
    );

    // Should have 2 messages and 2 entries in the token count map
    expect(result.messages).toHaveLength(2);
    expect(Object.keys(result.indexTokenCountMap || {}).length).toBe(2);

    // User message token count should be unchanged
    expect(result.indexTokenCountMap?.[0]).toBe(10);

    // All assistant message tokens should be assigned to the single AIMessage
    expect(result.indexTokenCountMap?.[1]).toBe(40);
  });

  it('omits an invalid tool and its output when no other content exists', () => {
    const payload: TPayload = [
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'tool_1',
              name: 'check_weather',
              args: '{"location":"New York"}',
              output: 'Sunny, 75°F',
            },
          },
        ],
      },
    ];

    // Provide a set of allowed tools that doesn't include 'check_weather'
    const allowedTools = new Set(['search', 'calculator']);

    const result = formatAgentMessages(payload, undefined, allowedTools);

    expect(result.messages).toHaveLength(0);
  });

  it.each([
    ['subagent', Constants.SUBAGENT],
    ['handoff', `${Constants.LC_TRANSFER_TO_}researcher`],
    ['conditional handoff', 'conditional_transfer'],
  ])('preserves an SDK-managed %s call as structured history', (_, toolName) => {
    const payload: TPayload = [
      { role: 'user', content: 'Delegate this task' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'managed_1',
              name: toolName,
              args: '{}',
              output: 'completed',
            },
          },
        ],
      },
    ];

    const result = formatAgentMessages(payload, undefined, new Set());

    expect(result.messages).toHaveLength(3);
    expect((result.messages[1] as AIMessage).tool_calls).toEqual([
      expect.objectContaining({ id: 'managed_1', name: toolName }),
    ]);
    expect(result.messages[1].content).not.toContain(`Tool: ${toolName}`);
    expect(result.messages[2]).toBeInstanceOf(ToolMessage);
    expect((result.messages[2] as ToolMessage).name).toBe(toolName);
    expect(result.messages[2].content).toBe('completed');
  });

  it('should handle complex sequences with multiple tool calls', () => {
    const payload: TPayload = [
      { role: 'user', content: 'Help me with a complex task' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'I\'ll search for information first.',
            tool_call_ids: ['search_1'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'search_1',
              name: 'search',
              args: '{"query":"complex task"}',
              output: 'Found information about complex tasks.',
            },
          },
        ],
      },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'Now I\'ll check the weather.',
            tool_call_ids: ['weather_1'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'weather_1',
              name: 'check_weather',
              args: '{"location":"New York"}',
              output: 'Sunny, 75°F',
            },
          },
        ],
      },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TEXT,
            [ContentTypes.TEXT]: 'Finally, I\'ll calculate something.',
            tool_call_ids: ['calc_1'],
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'calc_1',
              name: 'calculator',
              args: '{"expression":"1+1"}',
              output: '2',
            },
          },
        ],
      },
      {
        role: 'assistant',
        content: 'Here\'s your answer based on all that information.',
      },
    ];

    // Allow search and calculator but not check_weather
    const allowedTools = new Set(['search', 'calculator']);

    const result = formatAgentMessages(payload, undefined, allowedTools);

    // With selective filtering, valid tools are kept and invalid tools are omitted
    // 1. HumanMessage
    // 2. AIMessage (search tool_call)
    // 3. ToolMessage (search result)
    // 4. AIMessage (text only; invalid weather tool omitted)
    // 5. AIMessage (calculator tool_call)
    // 6. ToolMessage (calculator result)
    // 7. AIMessage (final text)
    expect(result.messages).toHaveLength(7);

    // Check the types of messages
    expect(result.messages[0]).toBeInstanceOf(HumanMessage);
    expect(result.messages[1]).toBeInstanceOf(AIMessage); // Search message
    expect(result.messages[2]).toBeInstanceOf(ToolMessage); // Search tool response
    expect(result.messages[3]).toBeInstanceOf(AIMessage); // Weather text
    expect(result.messages[4]).toBeInstanceOf(AIMessage); // Calculator message
    expect(result.messages[5]).toBeInstanceOf(ToolMessage); // Calculator tool response
    expect(result.messages[6]).toBeInstanceOf(AIMessage); // Final message

    // Check that search tool was kept
    expect((result.messages[1] as AIMessage).tool_calls).toHaveLength(1);
    expect((result.messages[1] as AIMessage).tool_calls?.[0].name).toBe(
      'search'
    );

    // Check that weather output is not rewritten as assistant-authored text
    expect((result.messages[3] as AIMessage).tool_calls).toHaveLength(0);
    const weatherContent = result.messages[3].content;
    const weatherContentStr =
      typeof weatherContent === 'string'
        ? weatherContent
        : JSON.stringify(weatherContent);
    expect(weatherContentStr).not.toContain('check_weather');
    expect(weatherContentStr).not.toContain('Sunny');

    // Check that calculator tool was kept
    expect((result.messages[4] as AIMessage).tool_calls).toHaveLength(1);
    expect((result.messages[4] as AIMessage).tool_calls?.[0].name).toBe(
      'calculator'
    );
  });

  describe('restored tool rounds match the live request', () => {
    const toolCall = (id: string, extra: Record<string, unknown> = {}) => ({
      type: ContentTypes.TOOL_CALL,
      tool_call: { id, name: 'lookup', args: '{}', output: 'ok', ...extra },
    });

    it('keeps client-supplied Anthropic text around calls before either result', () => {
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            toolCall('a'),
            { type: ContentTypes.TEXT, text: 'between' },
            toolCall('b'),
            { type: ContentTypes.TEXT, text: 'after' },
          ],
        },
      ];
      const formatted = formatAgentMessages(
        payload,
        {},
        new Set(['lookup']),
        undefined,
        {
          provider: Providers.ANTHROPIC,
          preserveToolTurnOrder: true,
        }
      ).messages;
      expect(formatted.map((item) => item.getType())).toEqual([
        'human',
        'ai',
        'tool',
        'tool',
      ]);
      expect(formatted[1].content).toMatchObject([
        { type: 'tool_use', id: 'a', name: 'lookup' },
        { type: 'text', text: 'between' },
        { type: 'tool_use', id: 'b', name: 'lookup' },
        { type: 'text', text: 'after' },
      ]);
    });

    it('preserves annotated text and repeated caller tools in submitted Anthropic wire order', () => {
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            { type: ContentTypes.TEXT, text: 'before', tool_call_ids: ['a'] },
            toolCall('a'),
            { type: ContentTypes.TEXT, text: 'between', tool_call_ids: ['b'] },
            toolCall('b'),
            { type: ContentTypes.TEXT, text: 'after' },
          ],
        },
      ];
      const { messages } = formatAgentMessages(
        payload,
        {},
        new Set(['lookup']),
        undefined,
        {
          provider: Providers.ANTHROPIC,
          preserveToolTurnOrder: true,
        }
      );
      const wire = _convertMessagesToAnthropicPayload(messages);
      expect(wire.messages.map((message) => message.role)).toEqual([
        'user',
        'assistant',
        'user',
      ]);
      expect(wire.messages[1].content).toEqual([
        { type: 'text', text: 'before' },
        { type: 'tool_use', id: 'a', name: 'lookup', input: {} },
        { type: 'text', text: 'between' },
        { type: 'tool_use', id: 'b', name: 'lookup', input: {} },
        { type: 'text', text: 'after' },
      ]);
      expect(wire.messages[2].content).toMatchObject([
        { type: 'tool_result', tool_use_id: 'a' },
        { type: 'tool_result', tool_use_id: 'b' },
      ]);
    });

    it('keeps sequential rounds as separate assistant messages', () => {
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            toolCall('a', { roundId: 'r1' }),
            toolCall('b', { roundId: 'r1' }),
            toolCall('c', { roundId: 'r2' }),
          ],
        },
      ];

      const { messages } = formatAgentMessages(payload);
      const rounds = messages.filter(
        (m) => m instanceof AIMessage
      ) as AIMessage[];

      expect(rounds.map((m) => m.tool_calls?.map((c) => c.id))).toEqual([
        ['a', 'b'],
        ['c'],
      ]);
    });

    it('keeps the exact text before a call when preserveTextContent is on', () => {
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            { type: ContentTypes.TEXT, text: 'Checking ' },
            { type: ContentTypes.TEXT, text: 'now. ' },
            toolCall('a'),
          ],
        },
      ];

      const { messages } = formatAgentMessages(
        payload,
        undefined,
        undefined,
        undefined,
        { preserveTextContent: true }
      );
      const [message] = messages.filter(
        (m) => m instanceof AIMessage
      ) as AIMessage[];

      expect(message.content).toBe('Checking now. ');
      expect(message.tool_calls?.map((c) => c.id)).toEqual(['a']);
    });

    it('puts stored Responses items back on the assistant message', () => {
      const items = [
        { id: 'rs_1', type: 'reasoning', summary: [] },
        {
          id: 'fc_1',
          type: 'function_call',
          status: 'completed',
          arguments: '{}',
          call_id: 'a',
          name: 'lookup',
        },
      ];
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            toolCall('a', {
              providerItems: { origin: 'o', created_at: 1, items },
            }),
          ],
        },
      ];

      const { messages } = formatAgentMessages(payload);
      const round = messages.find((m) => m instanceof AIMessage) as AIMessage;

      expect(round.response_metadata.output).toEqual(items);
      expect(round.tool_calls).toHaveLength(1);
    });

    it('sends text written after the last call once, as its stored text part', () => {
      const trailing = {
        id: 'msg_1',
        type: 'message',
        role: 'assistant',
        status: 'completed',
        content: [{ type: 'output_text', text: 'Done.', annotations: [] }],
      };
      const output = [
        { id: 'rs_1', type: 'reasoning', summary: [] },
        {
          id: 'fc_1',
          type: 'function_call',
          status: 'completed',
          arguments: '{}',
          call_id: 'a',
          name: 'lookup',
        },
        trailing,
      ];
      const slices = sliceResponsesToolRound(
        new AIMessage({
          content: '',
          tool_calls: [{ id: 'a', name: 'lookup', args: {} }],
          response_metadata: {
            output,
            created_at: 1,
            [OPENAI_RESPONSES_ORIGIN_KEY]: 'o',
          },
        })
      );
      expect(slices?.map((slice) => slice.providerItems.items)).toEqual([
        output.slice(0, 2),
      ]);

      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            toolCall('a', { providerItems: slices?.[0].providerItems }),
            { type: ContentTypes.TEXT, text: 'Done.' },
          ],
        },
      ];
      const { messages } = formatAgentMessages(payload);
      const serialized = JSON.stringify(
        messages.map((m) => [m.content, m.response_metadata])
      );

      expect(serialized.split('Done.')).toHaveLength(2);
    });

    it('sends text written between two calls of one response once, in its place', () => {
      const message = (id: string, text: string) => ({
        id,
        type: 'message',
        role: 'assistant',
        status: 'completed',
        content: [{ type: 'output_text', text, annotations: [] }],
      });
      const call = (id: string) => ({
        id: `fc_${id}`,
        type: 'function_call',
        status: 'completed',
        arguments: '{}',
        call_id: id,
        name: 'lookup',
      });
      const output = [
        message('msg_1', 'Looking.'),
        call('a'),
        message('msg_2', 'Checking.'),
        call('b'),
      ];
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            { type: ContentTypes.TEXT, text: 'Looking.' },
            toolCall('a', {
              roundId: 'r1',
              providerItems: { origin: 'o', items: output.slice(0, 2) },
            }),
            { type: ContentTypes.TEXT, text: 'Checking.' },
            toolCall('b', {
              roundId: 'r1',
              providerItems: { origin: 'o', items: output.slice(2) },
            }),
            { type: ContentTypes.TEXT, text: 'Done.' },
          ],
        },
      ];

      const { messages } = formatAgentMessages(payload);
      const ais = messages.filter((m) => m instanceof AIMessage) as AIMessage[];

      expect(ais).toHaveLength(2);
      expect(ais[0].response_metadata.output).toEqual(output);
      expect(ais[0].tool_calls?.map((c) => c.id)).toEqual(['a', 'b']);
      /** The round's output carries "Checking." to the provider; nothing after the results repeats it. */
      expect(JSON.stringify(ais[1].content)).toContain('Done.');
      expect(JSON.stringify(ais[1].content)).not.toContain('Checking.');
    });

    it('keeps text between two calls of one response before the second call', () => {
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            { type: ContentTypes.TEXT, text: 'Looking.' },
            toolCall('a', { roundId: 'r1' }),
            { type: ContentTypes.TEXT, text: 'Checking.' },
            toolCall('b', { roundId: 'r1' }),
          ],
        },
      ];

      const anthropic = formatAgentMessages(payload, undefined, undefined, undefined, {
        provider: Providers.ANTHROPIC,
      }).messages.filter((m) => m instanceof AIMessage) as AIMessage[];
      const generic = formatAgentMessages(payload).messages.filter(
        (m) => m instanceof AIMessage
      ) as AIMessage[];

      expect(anthropic).toHaveLength(1);
      expect(JSON.stringify(anthropic[0].content)).toMatch(/Looking\..*Checking\./);
      expect(anthropic[0].tool_calls?.map((c) => c.id)).toEqual(['a', 'b']);
      expect(generic).toHaveLength(1);
      expect(generic[0].content).toBe('Looking.\nChecking.');
      expect(generic[0].tool_calls?.map((c) => c.id)).toEqual(['a', 'b']);
    });

    it('aligns a stored call in one walk and keeps unchanged items as they are', () => {
      const reasoning = { id: 'rs_1', type: 'reasoning', summary: [] };
      const call = {
        id: 'fc_1',
        type: 'function_call',
        status: 'completed',
        arguments: '{}',
        call_id: 'a',
        name: 'lookup',
      };
      const providerItems = { origin: 'o', items: [reasoning, call] };

      expect(
        alignProviderItemsWithCall(providerItems as never, {
          id: 'a',
          name: 'lookup',
          args: {},
        })
      ).toBe(providerItems);

      const aligned = alignProviderItemsWithCall(providerItems as never, {
        id: 'a',
        name: 'renamed',
        args: { q: 1 },
      });
      expect(aligned?.items[0]).toBe(reasoning);
      expect(aligned?.items[1]).toEqual({
        ...call,
        name: 'renamed',
        arguments: '{"q":1}',
      });
      expect(providerItems.items[1]).toBe(call);
    });

    it('replays a stored call in the form its part carries', () => {
      const call = (name: string, args: string) => ({
        id: 'fc_1',
        type: 'function_call',
        status: 'completed',
        arguments: args,
        call_id: 'a',
        name,
      });
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            toolCall('a', {
              name: 'wrapper',
              args: '{"name":"lookup"}',
              providerItems: {
                origin: 'o',
                created_at: 1,
                items: [call('lookup', '{}')],
              },
            }),
          ],
        },
      ];

      const { messages } = formatAgentMessages(payload);
      const round = messages.find((m) => m instanceof AIMessage) as AIMessage;

      expect(round.response_metadata.output).toEqual([
        call('wrapper', '{"name":"lookup"}'),
      ]);
    });

    it('keeps the stored call when the part args did not survive storage', () => {
      const item = {
        id: 'fc_1',
        type: 'function_call',
        status: 'completed',
        arguments: '{}',
        call_id: 'a',
        name: 'lookup',
      };
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            toolCall('a', {
              name: 'wrapper',
              args: '{"name":"look',
              providerItems: { origin: 'o', created_at: 1, items: [item] },
            }),
          ],
        },
      ];

      const { messages } = formatAgentMessages(payload);
      const round = messages.find((m) => m instanceof AIMessage) as AIMessage;

      expect(round.response_metadata.output).toEqual([item]);
    });

    it('restores no items when one call carries more than the size cap', () => {
      const item = (callId: string, reasoning: string) => [
        {
          id: `rs_${callId}`,
          type: 'reasoning',
          summary: [],
          encrypted_content: reasoning,
        },
        {
          id: `fc_${callId}`,
          type: 'function_call',
          status: 'completed',
          arguments: '{}',
          call_id: callId,
          name: 'lookup',
        },
      ];
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            toolCall('a', {
              roundId: 'r1',
              providerItems: { origin: 'o', items: item('a', 'ENC') },
            }),
            toolCall('b', {
              roundId: 'r1',
              providerItems: {
                origin: 'o',
                items: item('b', 'x'.repeat(512_000)),
              },
            }),
          ],
        },
      ];

      const { messages } = formatAgentMessages(payload);
      const round = messages.find((m) => m instanceof AIMessage) as AIMessage;

      expect(round.tool_calls).toHaveLength(2);
      expect(round.response_metadata.output).toBeUndefined();
    });

    it('restores no items when the stored calls do not match the message calls one to one', () => {
      const fc = (callId: string) => ({
        id: `fc_${callId}`,
        type: 'function_call',
        status: 'completed',
        arguments: '{}',
        call_id: callId,
        name: 'lookup',
      });
      const restore = (items: unknown[]) => {
        const payload: TPayload = [
          { role: 'user', content: 'go' },
          {
            role: 'assistant',
            content: [toolCall('a', { providerItems: { origin: 'o', items } })],
          },
        ];
        const { messages } = formatAgentMessages(payload);
        return messages.find((m) => m instanceof AIMessage) as AIMessage;
      };

      for (const items of [
        [fc('a'), fc('extra')],
        [{ id: 'rs_1', type: 'reasoning', summary: [] }],
      ]) {
        const round = restore(items);
        expect(round.tool_calls).toHaveLength(1);
        expect(round.response_metadata.output).toBeUndefined();
      }
    });

    it('parses stored content blocks back into blocks', () => {
      const blocks = [{ type: 'text', text: 'one' }];
      const payload: TPayload = [
        { role: 'user', content: 'go' },
        {
          role: 'assistant',
          content: [
            toolCall('a', {
              output: JSON.stringify(blocks),
              outputFormat: 'blocks',
            }),
          ],
        },
      ];

      const { messages } = formatAgentMessages(payload);
      const result = messages.find((m) => m instanceof ToolMessage);

      expect(result?.content).toEqual(blocks);
    });
  });

  describe('Responses replay gate', () => {
    const now = 1_000 + 31 * 24 * 60 * 60;
    const output = [
      { id: 'rs_ref', type: 'reasoning', summary: [] },
      { id: 'rs_enc', type: 'reasoning', summary: [], encrypted_content: 'E' },
      {
        id: 'fc_1',
        type: 'function_call',
        status: 'completed',
        arguments: '{}',
        call_id: 'call_1',
        name: 'lookup',
      },
    ];
    const toolRound = (createdAt: number): AIMessage =>
      new AIMessage({
        content: '',
        tool_calls: [{ id: 'call_1', name: 'lookup', args: {} }],
        response_metadata: {
          output,
          created_at: createdAt,
          [OPENAI_RESPONSES_ORIGIN_KEY]: 'origin-a',
        },
      });
    const gate = (
      message: AIMessage,
      options: { origin?: string; zdr?: boolean; at?: number } = {}
    ): AIMessage =>
      createResponsesOutputGate(
        options.origin ?? 'origin-a',
        options.zdr ?? false,
        options.at ?? now
      )(message);
    const outputIds = (message: AIMessage): unknown =>
      (message.response_metadata.output as Array<{ id: string }> | undefined)?.map(
        (item) => item.id
      );

    it('keeps the output for its origin and drops it for another origin or under ZDR', () => {
      const own = toolRound(now);
      expect(gate(own)).toBe(own);

      for (const gated of [
        gate(toolRound(now), { origin: 'origin-b' }),
        gate(toolRound(now), { zdr: true }),
      ]) {
        expect(gated.response_metadata.output).toBeUndefined();
        expect(
          gated.response_metadata[OPENAI_RESPONSES_ORIGIN_KEY]
        ).toBeUndefined();
        expect(gated.tool_calls).toHaveLength(1);
        expect(gated.content).toEqual([]);
      }
    });

    it('drops reasoning references older than 29 days and keeps encrypted ones', () => {
      const limit = 29 * 24 * 60 * 60;

      expect(outputIds(gate(toolRound(1_000), { at: 1_000 + limit }))).toEqual(
        ['rs_ref', 'rs_enc', 'fc_1']
      );
      expect(
        outputIds(gate(toolRound(1_000), { at: 1_000 + limit + 1 }))
      ).toEqual(['rs_enc', 'fc_1']);
    });
  });
});

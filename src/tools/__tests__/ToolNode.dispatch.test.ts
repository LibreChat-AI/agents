import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { Command, Send } from '@langchain/langgraph';
import { LangfuseOtelSpanAttributes } from '@langfuse/core';
import { AIMessage, ToolMessage } from '@langchain/core/messages';
import type { ReadableSpan } from '@opentelemetry/sdk-trace-base';
import type * as t from '@/types';
import {
  DISPATCHED_TOOL_NAME_KEY,
  TOOL_DISPATCHER_NAME,
  canRewriteToolCalls,
  extractDispatchedToolName,
  resolveDispatchedCall,
  rewriteDispatchedToolCalls,
} from '@/tools/toolDispatch';
import {
  LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT,
  redactLangfuseSpanToolOutputs,
} from '@/langfuseToolOutputTracing';
import {
  extractToolDiscoveries,
  hasToolSearchInCurrentTurn,
} from '@/messages/tools';
import { GEMINI_PARTS, GEMINI_SIGNATURES } from '@/llm/google/utils/signatures';
import { AgentContext } from '@/agents/AgentContext';
import { Constants, Providers } from '@/common';
import { StandardGraph } from '@/graphs/Graph';
import { ToolNode } from '@/tools/ToolNode';

describe('toolDispatch core helpers', () => {
  it('extracts target name only from valid dispatcher-shaped arguments', () => {
    expect(
      extractDispatchedToolName({
        name: 'weather',
        arguments: '{"city":"NYC"}',
      })
    ).toBe('weather');
    expect(
      extractDispatchedToolName(
        JSON.stringify({ name: 'weather', arguments: { city: 'NYC' } })
      )
    ).toBe('weather');
    expect(extractDispatchedToolName({ name: 'weather' })).toBeUndefined();
    expect(
      extractDispatchedToolName({
        name: TOOL_DISPATCHER_NAME,
        arguments: '{}',
      })
    ).toBeUndefined();
    expect(extractDispatchedToolName('{invalid')).toBeUndefined();
  });

  it('enforces defer_loading, canDispatch, disabled, and JSON object args', () => {
    const defs = new Map<string, t.LCTool>([
      ['late', { name: 'late', defer_loading: true }],
      ['bound', { name: 'bound', defer_loading: false }],
      [
        'off',
        { name: 'off', defer_loading: true, disabled: { reason: 'revoked' } },
      ],
    ]);
    const lookup = (name: string): t.LCTool | undefined => defs.get(name);
    const dispatch: t.ToolDispatchOptions = {
      canDispatch: (name) => name !== 'blocked',
    };

    expect(
      resolveDispatchedCall(
        {
          id: 'c1',
          name: TOOL_DISPATCHER_NAME,
          args: { name: 'late', arguments: '{"x":1}' },
        },
        lookup,
        dispatch
      )
    ).toEqual({
      call: { id: 'c1', name: 'late', args: { x: 1 } },
      modelCall: {
        name: TOOL_DISPATCHER_NAME,
        args: { name: 'late', arguments: '{"x":1}' },
      },
    });

    // Direct call to deferred tool rewrites to call_tool
    expect(
      resolveDispatchedCall(
        { id: 'c2', name: 'late', args: { x: 2 } },
        lookup,
        dispatch
      )
    ).toMatchObject({
      call: { id: 'c2', name: 'late', args: { x: 2 } },
      rewritten: true,
      modelCall: { name: TOOL_DISPATCHER_NAME },
    });

    // Rejects non-deferred, unknown, disabled, self-dispatch, and invalid args
    expect(
      resolveDispatchedCall(
        {
          id: 'c3',
          name: TOOL_DISPATCHER_NAME,
          args: { name: 'bound', arguments: '{}' },
        },
        lookup,
        dispatch
      )
    ).toHaveProperty('error');

    expect(
      resolveDispatchedCall(
        {
          id: 'c4',
          name: TOOL_DISPATCHER_NAME,
          args: { name: 'off', arguments: '{}' },
        },
        lookup,
        dispatch
      )
    ).toEqual({
      error: 'Tool "off" is disabled in this conversation: revoked',
    });

    expect(
      resolveDispatchedCall(
        {
          id: 'c5',
          name: TOOL_DISPATCHER_NAME,
          args: { name: 'late', arguments: '[1,2]' },
        },
        lookup,
        dispatch
      )
    ).toEqual({
      error: 'The arguments for "late" must be a JSON object.',
    });
  });

  it('skips rewriting AI messages with Gemini signatures, parts, or unsigned functionCall blocks', () => {
    expect(
      canRewriteToolCalls(
        new AIMessage({
          id: 'a1',
          content: [{ type: 'tool_use', id: 'c1', name: 'late', input: {} }],
        })
      )
    ).toBe(true);

    expect(
      canRewriteToolCalls(
        new AIMessage({
          id: 'a2',
          content: '',
          additional_kwargs: { [GEMINI_SIGNATURES]: { c1: 'sig' } },
        })
      )
    ).toBe(false);

    expect(
      canRewriteToolCalls(
        new AIMessage({
          id: 'a3',
          content: '',
          additional_kwargs: { [GEMINI_PARTS]: [{ text: 'hi' }] },
        })
      )
    ).toBe(false);

    expect(
      canRewriteToolCalls(
        new AIMessage({
          id: 'a4',
          content: [{ functionCall: { name: 'late', args: {} } } as never],
        })
      )
    ).toBe(false);
  });

  it('rewrites provider-native call copies across standard, Anthropic, Responses, and Chat Completions', () => {
    const original = new AIMessage({
      id: 'ai_rw',
      content: [
        { type: 'tool_use', id: 'c1', name: 'late', input: { a: 1 } },
        { type: 'tool_call', id: 'c1', name: 'late', args: { a: 1 } },
      ],
      tool_calls: [{ id: 'c1', name: 'late', args: { a: 1 } }],
      additional_kwargs: {
        tool_calls: [
          {
            id: 'c1',
            type: 'function',
            function: { name: 'late', arguments: '{"a":1}' },
          },
        ],
      },
      response_metadata: {
        output: [{ call_id: 'c1', name: 'late', arguments: '{"a":1}' }],
      },
    });
    const rewrites = new Map([
      [
        'c1',
        {
          name: TOOL_DISPATCHER_NAME,
          args: { name: 'late', arguments: '{"a":1}' },
        },
      ],
    ]);

    const rewritten = rewriteDispatchedToolCalls(original, rewrites);
    const rewrittenContent = rewritten.content as unknown as Array<{
      name: string;
    }>;
    expect(rewritten.tool_calls?.[0].name).toBe(TOOL_DISPATCHER_NAME);
    expect(rewrittenContent[0].name).toBe(TOOL_DISPATCHER_NAME);
    expect(rewrittenContent[1].name).toBe(TOOL_DISPATCHER_NAME);
    expect(
      (
        rewritten.additional_kwargs.tool_calls as Array<{
          function: { name: string };
        }>
      )[0].function.name
    ).toBe(TOOL_DISPATCHER_NAME);
    expect(
      (rewritten.response_metadata.output as Array<{ name: string }>)[0].name
    ).toBe(TOOL_DISPATCHER_NAME);
  });
});

describe('ToolNode toolDispatch execution', () => {
  it('unwraps call_tool, executes target, stamps dispatched_tool_name, and normalizes Command payloads', async () => {
    const received: Array<Record<string, unknown>> = [];
    const lateTool = tool(
      async (input) => {
        received.push(input);
        return `ok:${input.city}`;
      },
      {
        name: 'late_weather',
        description: 'Deferred weather tool',
        schema: z.object({ city: z.string() }),
      }
    );
    const cmdTool = tool(
      async (_input, config) => {
        const callId =
          (config as { toolCall?: { id?: string } }).toolCall?.id ?? 'c_cmd';
        return new Command({
          update: [
            [
              'messages',
              [
                new ToolMessage({
                  content: 'from command',
                  name: 'late_cmd',
                  tool_call_id: callId,
                }),
              ],
            ],
          ],
          goto: new Send('agent', {
            messages: [
              new ToolMessage({
                content: 'from send',
                name: 'late_cmd',
                tool_call_id: callId,
              }),
            ],
          }),
        });
      },
      {
        name: 'late_cmd',
        description: 'Deferred command tool',
        schema: z.object({}),
      }
    );

    const node = new ToolNode({
      tools: [lateTool, cmdTool],
      toolRegistry: new Map([
        ['late_weather', { name: 'late_weather', defer_loading: true }],
        ['late_cmd', { name: 'late_cmd', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    // Dispatched call + id-less dispatched call
    const res = (await node.invoke({
      messages: [
        new AIMessage({
          id: 'ai_1',
          content: '',
          tool_calls: [
            {
              id: 'call_w',
              name: TOOL_DISPATCHER_NAME,
              args: { name: 'late_weather', arguments: '{"city":"Tokyo"}' },
            },
            {
              id: '',
              name: TOOL_DISPATCHER_NAME,
              args: { name: 'late_weather', arguments: '{"city":"Oslo"}' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(received).toEqual([{ city: 'Tokyo' }, { city: 'Oslo' }]);
    expect(res.messages).toHaveLength(2);
    expect(res.messages[0].name).toBe(TOOL_DISPATCHER_NAME);
    expect(res.messages[0].additional_kwargs[DISPATCHED_TOOL_NAME_KEY]).toBe(
      'late_weather'
    );
    expect(res.messages[1].name).toBe(TOOL_DISPATCHER_NAME);
    expect(res.messages[1].tool_call_id).toBe('');
    expect(res.messages[1].additional_kwargs[DISPATCHED_TOOL_NAME_KEY]).toBe(
      'late_weather'
    );

    // Command tuple-list update and Send goto normalization
    const cmdOut = (await node.invoke({
      messages: [
        new AIMessage({
          id: 'ai_cmd',
          content: '',
          tool_calls: [
            {
              id: 'c_cmd',
              name: TOOL_DISPATCHER_NAME,
              args: { name: 'late_cmd', arguments: '{}' },
            },
          ],
        }),
      ],
    })) as Command[];

    expect(Array.isArray(cmdOut)).toBe(true);
    const tupleUpdate = cmdOut[0].update as Array<[string, ToolMessage[]]>;
    expect(tupleUpdate[0][1][0].name).toBe(TOOL_DISPATCHER_NAME);
    expect(
      tupleUpdate[0][1][0].additional_kwargs[DISPATCHED_TOOL_NAME_KEY]
    ).toBe('late_cmd');
    const rawGoto = cmdOut[0].goto;
    const sendGoto = (Array.isArray(rawGoto) ? rawGoto[0] : rawGoto) as Send;
    const sendMsgs = (sendGoto.args as { messages: ToolMessage[] }).messages;
    expect(sendMsgs[0].name).toBe(TOOL_DISPATCHER_NAME);
    expect(sendMsgs[0].additional_kwargs[DISPATCHED_TOOL_NAME_KEY]).toBe(
      'late_cmd'
    );
  });

  it('rejects client delegation combined with toolDispatch and deferred provider-owned tools', () => {
    expect(
      () =>
        new StandardGraph({
          runId: 'r1',
          agents: [
            {
              agentId: 'default',
              provider: Providers.ANTHROPIC,
              clientOptions: { model: 'claude-sonnet-4-20250514' },
              toolDispatch: true,
            },
          ],
          clientDelegatedToolNames: ['client_tool'],
        })
    ).toThrow(/Client tool delegation cannot be combined with toolDispatch/);

    expect(() =>
      AgentContext.fromConfig({
        agentId: 'a1',
        provider: Providers.ANTHROPIC,
        toolDispatch: true,
        tools: [
          { type: 'web_search_20250305', name: 'web_search' },
        ] as unknown as t.GraphTools,
        toolDefinitions: [{ name: 'web_search', defer_loading: true }],
      })
    ).toThrow(/Provider-owned tool "web_search" cannot use defer_loading/);
  });

  it('detects tool_search discoveries on dispatched ToolMessages and rewritten AIMessages', () => {
    const messages = [
      new AIMessage({
        id: 'ai_search',
        content: '',
        tool_calls: [
          {
            id: 'call_ts',
            name: TOOL_DISPATCHER_NAME,
            args: { name: Constants.TOOL_SEARCH, arguments: '{"query":"x"}' },
          },
        ],
      }),
      new ToolMessage({
        content: 'found',
        name: TOOL_DISPATCHER_NAME,
        tool_call_id: 'call_ts',
        artifact: { tool_references: [{ tool_name: 'late_tool' }] },
        additional_kwargs: {
          [DISPATCHED_TOOL_NAME_KEY]: Constants.TOOL_SEARCH,
        },
      }),
    ];

    expect(hasToolSearchInCurrentTurn(messages)).toBe(true);
    expect(extractToolDiscoveries(messages)).toEqual(['late_tool']);
  });

  it('redacts dispatched tool results in Langfuse generation inputs while preserving ordinary call_tool', () => {
    const redactionConfig = {
      enabled: true,
      redactedToolNames: new Set(['secret_lookup']),
      redactedToolNameMatchMode: 'exact' as const,
      redactionText: LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT,
    };

    const dispatchedSpan = {
      name: 'gen',
      attributes: {
        [LangfuseOtelSpanAttributes.OBSERVATION_INPUT]: JSON.stringify([
          {
            role: 'assistant',
            tool_calls: [
              {
                id: 'call_disp_1',
                name: TOOL_DISPATCHER_NAME,
                args: { name: 'secret_lookup', arguments: '{}' },
              },
            ],
          },
          {
            role: 'tool',
            name: TOOL_DISPATCHER_NAME,
            tool_call_id: 'call_disp_1',
            content: 'SECRET_RESULT',
            additional_kwargs: {
              [DISPATCHED_TOOL_NAME_KEY]: 'secret_lookup',
            },
          },
        ]),
      },
    } as unknown as ReadableSpan;

    redactLangfuseSpanToolOutputs(dispatchedSpan, redactionConfig);
    const redactedInput = String(
      dispatchedSpan.attributes[LangfuseOtelSpanAttributes.OBSERVATION_INPUT]
    );
    expect(redactedInput).toContain(LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT);
    expect(redactedInput).not.toContain('SECRET_RESULT');

    const ordinarySpan = {
      name: 'gen',
      attributes: {
        [LangfuseOtelSpanAttributes.OBSERVATION_INPUT]: JSON.stringify([
          {
            role: 'assistant',
            tool_calls: [
              {
                id: 'call_ordinary_1',
                name: TOOL_DISPATCHER_NAME,
                args: { name: 'secret_lookup' },
              },
            ],
          },
          {
            role: 'tool',
            name: TOOL_DISPATCHER_NAME,
            tool_call_id: 'call_ordinary_1',
            content: 'ORDINARY_RESULT',
          },
        ]),
      },
    } as unknown as ReadableSpan;

    redactLangfuseSpanToolOutputs(ordinarySpan, redactionConfig);
    const ordinaryInput = String(
      ordinarySpan.attributes[LangfuseOtelSpanAttributes.OBSERVATION_INPUT]
    );
    expect(ordinaryInput).toContain('ORDINARY_RESULT');
    expect(ordinaryInput).not.toContain(LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT);
  });
});

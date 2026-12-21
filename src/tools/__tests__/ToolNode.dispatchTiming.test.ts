import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { RunnableLambda } from '@langchain/core/runnables';
import { LangfuseOtelSpanAttributes } from '@langfuse/core';
import { BaseCallbackHandler } from '@langchain/core/callbacks/base';
import { describe, it, expect, jest, afterEach } from '@jest/globals';
import {
  AIMessage,
  AIMessageChunk,
  HumanMessage,
  ToolMessage,
} from '@langchain/core/messages';
import {
  END,
  Send,
  START,
  Command,
  StateGraph,
  MemorySaver,
  MessagesAnnotation,
} from '@langchain/langgraph';
import type { StructuredToolInterface } from '@langchain/core/tools';
import type { ReadableSpan } from '@opentelemetry/sdk-trace-base';
import type { PreToolUseHookOutput } from '@/hooks';
import type * as t from '@/types';
import {
  DISPATCHED_TOOL_NAME_KEY,
  canRewriteToolCalls,
  createToolDispatcherDefinition,
  rewriteDispatchedToolCalls,
} from '../toolDispatch';
import {
  applyCallerCapabilityDefinitionOverrides,
  resolveEffectiveToolDefinition,
} from '@/tools/CallerCapabilities';
import {
  LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT,
  redactLangfuseSpanToolOutputs,
} from '@/langfuseToolOutputTracing';
import {
  buildActivityLabelPrompt,
  buildActivityPhaseLabelPrompt,
} from '@/prompts/activityLabel';
import {
  extractToolDiscoveries,
  hasToolSearchInCurrentTurn,
} from '@/messages/tools';
import { bindableToolNames } from '@/tools/local/resolveLocalExecutionTools';
import { formatAgentMessages, labelContentByAgent } from '@/messages/format';
import { Constants, ContentTypes, GraphEvents, Providers } from '@/common';
import { convertBaseMessagesToContent } from '@/llm/google/utils/common';
import { captureGeminiReplayParts } from '@/llm/google/utils/signatures';
import { MultiAgentGraph } from '@/graphs/MultiAgentGraph';
import { PreparedSubagents } from '../preparedSubagents';
import { AgentContext } from '@/agents/AgentContext';
import { tryFallbackProviders } from '@/llm/invoke';
import { createToolSearch } from '../ToolSearch';
import { StandardGraph } from '@/graphs/Graph';
import * as events from '@/utils/events';
import { HookRegistry } from '@/hooks';
import { ToolNode } from '../ToolNode';

const makeTool = (
  name: string,
  run = async (): Promise<string> => 'direct result'
) =>
  tool(run, {
    name,
    description: name,
    schema: z.object({}).passthrough(),
  }) as StructuredToolInterface;

const message = (calls: Array<{ id: string; name: string }>) =>
  new AIMessage({
    content: '',
    tool_calls: calls.map(({ id, name }) => ({ id, name, args: {} })),
  });

describe('tool dispatch timing', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('separates model preparation from two independently finishing host calls', async () => {
    let now = 4_000;
    jest.spyOn(Date, 'now').mockImplementation(() => now);
    const order: string[] = [];
    const starts: t.ToolCallsDispatchedEvent[] = [];
    const ends: t.ToolCompleteEvent[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_CALLS_DISPATCHED) {
          starts.push(data as t.ToolCallsDispatchedEvent);
          order.push('dispatched');
        } else if (event === GraphEvents.ON_TOOL_EXECUTE) {
          order.push('host');
          const batch = data as t.ToolExecuteBatchRequest;
          now = 4_025;
          batch.onResult?.({
            toolCallId: 'fast',
            content: 'fast result',
            status: 'success',
          });
          await new Promise<void>((resolve) => setTimeout(resolve, 0));
          now = 4_400;
          batch.resolve([
            { toolCallId: 'fast', content: 'fast result', status: 'success' },
            { toolCallId: 'slow', content: 'slow result', status: 'success' },
          ]);
        } else if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
          ends.push((data as { result: t.ToolCompleteEvent }).result);
          order.push(`completed:${ends.at(-1)?.tool_call.id}`);
        }
      });

    const node = new ToolNode({
      tools: [makeTool('fast_tool'), makeTool('slow_tool')],
      eventDrivenMode: true,
      toolCallStepIds: new Map([
        ['fast', 'step_fast'],
        ['slow', 'step_slow'],
      ]),
    });
    const result = (await node.invoke(
      {
        messages: [
          message([
            { id: 'fast', name: 'fast_tool' },
            { id: 'slow', name: 'slow_tool' },
          ]),
        ],
      },
      { configurable: { run_id: 'run_1' } }
    )) as { messages: ToolMessage[] };

    expect(starts).toEqual([
      {
        dispatched_at: 4_000,
        runId: 'run_1',
        toolCalls: [
          { id: 'fast', name: 'fast_tool', stepId: 'step_fast' },
          { id: 'slow', name: 'slow_tool', stepId: 'step_slow' },
        ],
      },
    ]);
    expect(order.slice(0, 2)).toEqual(['dispatched', 'host']);
    expect(ends).toEqual([
      expect.objectContaining({
        tool_call: expect.objectContaining({ id: 'fast' }),
        completed_at: 4_025,
      }),
      expect.objectContaining({
        tool_call: expect.objectContaining({ id: 'slow' }),
        completed_at: 4_400,
      }),
    ]);
    expect(
      ends.map((end) => (end.completed_at ?? 0) - starts[0].dispatched_at)
    ).toEqual([25, 400]);
    expect(result.messages).toHaveLength(2);
  });

  it('stamps the fallback host result at resolve, not after handler cleanup', async () => {
    let now = 1_000;
    jest.spyOn(Date, 'now').mockImplementation(() => now);
    const completions: t.ToolCompleteEvent[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          now = 1_200;
          (data as t.ToolExecuteBatchRequest).resolve([
            { toolCallId: 'fast', content: 'done', status: 'success' },
          ]);
          await Promise.resolve();
          now = 8_000;
        }
        if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
          completions.push((data as { result: t.ToolCompleteEvent }).result);
        }
      });
    const node = new ToolNode({
      tools: [makeTool('fast_tool')],
      eventDrivenMode: true,
      toolCallStepIds: new Map([['fast', 'step_fast']]),
    });
    await node.invoke({
      messages: [message([{ id: 'fast', name: 'fast_tool' }])],
    });
    expect(completions).toHaveLength(1);
    expect(completions[0].completed_at).toBe(1_200);
  });

  it('does not announce dispatch for a call denied before host execution', async () => {
    const starts: t.ToolCallsDispatchedEvent[] = [];
    const registry = new HookRegistry();
    registry.register('PreToolUse', {
      hooks: [
        async (input): Promise<PreToolUseHookOutput> => ({
          decision: input.toolName === 'blocked' ? 'deny' : 'allow',
        }),
      ],
    });
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_CALLS_DISPATCHED) {
          starts.push(data as t.ToolCallsDispatchedEvent);
        }
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          const batch = data as t.ToolExecuteBatchRequest;
          expect(batch.toolCalls.map(({ id }) => id)).toEqual(['allowed']);
          batch.resolve([
            { toolCallId: 'allowed', content: 'ok', status: 'success' },
          ]);
        }
      });
    const node = new ToolNode({
      tools: [makeTool('blocked'), makeTool('allowed')],
      hookRegistry: registry,
      eventDrivenMode: true,
      toolCallStepIds: new Map([
        ['blocked', 'step_blocked'],
        ['allowed', 'step_allowed'],
      ]),
    });
    const result = (await node.invoke({
      messages: [
        message([
          { id: 'blocked', name: 'blocked' },
          { id: 'allowed', name: 'allowed' },
        ]),
      ],
    })) as { messages: ToolMessage[] };

    expect(starts).toHaveLength(1);
    expect(starts[0].toolCalls.map(({ id }) => id)).toEqual(['allowed']);
    expect(result.messages.map((item) => item.status)).toEqual([
      'error',
      'success',
    ]);
  });

  it('marks an in-process tool just before invoking it, not while its hooks run', async () => {
    let now = 7_000;
    jest.spyOn(Date, 'now').mockImplementation(() => now);
    const order: string[] = [];
    const starts: t.ToolCallsDispatchedEvent[] = [];
    const registry = new HookRegistry();
    registry.register('PreToolUse', {
      hooks: [
        async (): Promise<PreToolUseHookOutput> => {
          now = 7_100;
          order.push('approved');
          return { decision: 'allow' };
        },
      ],
    });
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_CALLS_DISPATCHED) {
          starts.push(data as t.ToolCallsDispatchedEvent);
          order.push('dispatched');
        }
      });
    const node = new ToolNode({
      tools: [
        makeTool('direct', async () => {
          order.push('invoked');
          return 'ok';
        }),
      ],
      hookRegistry: registry,
      eventDrivenMode: true,
      directToolNames: new Set(['direct']),
      toolCallStepIds: new Map([['direct_id', 'step_direct']]),
    });
    await node.invoke({
      messages: [message([{ id: 'direct_id', name: 'direct' }])],
    });

    expect(starts).toEqual([
      {
        dispatched_at: 7_100,
        toolCalls: [{ id: 'direct_id', name: 'direct', stepId: 'step_direct' }],
      },
    ]);
    expect(order).toEqual(['approved', 'dispatched', 'invoked']);
  });

  it('does not announce execution for an already aborted direct call', async () => {
    const starts: t.ToolCallsDispatchedEvent[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_CALLS_DISPATCHED) {
          starts.push(data as t.ToolCallsDispatchedEvent);
        }
      });
    const controller = new AbortController();
    controller.abort(new Error('stopped'));
    const invoke = jest.fn(async (): Promise<string> => 'should not run');
    const node = new ToolNode({
      tools: [makeTool('direct', invoke)],
      directToolNames: new Set(['direct']),
      eventDrivenMode: true,
    });
    const result = (await node.invoke(
      { messages: [message([{ id: 'call_direct', name: 'direct' }])] },
      { signal: controller.signal }
    )) as { messages: ToolMessage[] };
    expect(result.messages[0].status).toBe('error');
    expect(starts).toHaveLength(0);
    expect(invoke).not.toHaveBeenCalled();
  });

  it('delivers the argument-free handoff through a real custom-event callback', async () => {
    const observed: t.ToolCallsDispatchedEvent[] = [];
    const callback = BaseCallbackHandler.fromMethods({
      handleCustomEvent: (name, data): void => {
        if (name === GraphEvents.ON_TOOL_CALLS_DISPATCHED) {
          observed.push(data as t.ToolCallsDispatchedEvent);
        }
      },
    });
    callback.awaitHandlers = true;
    const node = new ToolNode({
      tools: [makeTool('direct')],
      eventDrivenMode: true,
      directToolNames: new Set(['direct']),
      toolCallStepIds: new Map([['call_direct', 'step_direct']]),
    });
    await RunnableLambda.from(async (_input: string, config) =>
      node.invoke(
        { messages: [message([{ id: 'call_direct', name: 'direct' }])] },
        config
      )
    ).invoke('run', {
      configurable: { run_id: 'run_live' },
      callbacks: [callback],
    });

    expect(observed).toEqual([
      expect.objectContaining({
        runId: 'run_live',
        toolCalls: [
          { id: 'call_direct', name: 'direct', stepId: 'step_direct' },
        ],
      }),
    ]);
  });
});

describe('call_tool dispatcher', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  const definitions = new Map<string, t.LCTool>([
    ['bound_tool', { name: 'bound_tool' }],
    [
      'late_tool',
      {
        name: 'late_tool',
        defer_loading: true,
        parameters: { type: 'object', properties: { q: { type: 'string' } } },
      },
    ],
  ]);

  const createNode = (): ToolNode =>
    new ToolNode({
      tools: [makeTool('bound_tool'), makeTool('late_tool')],
      eventDrivenMode: true,
      toolDefinitions: definitions,
      toolDispatch: true,
      toolCallStepIds: new Map([
        ['call_ok', 'step_ok'],
        ['call_bad', 'step_bad'],
      ]),
    });

  /** Args the step-completed event carried for a call, as the host would persist them. */
  const completedArgs = (
    dispatch: { mock: { calls: unknown[][] } },
    id: string
  ): unknown => {
    type Completed = { result: { tool_call?: { id: string; args: unknown } } };
    const call = dispatch.mock.calls.find(
      ([event, data]) =>
        event === GraphEvents.ON_RUN_STEP_COMPLETED &&
        (data as Completed).result.tool_call?.id === id
    );
    const args = (call?.[1] as Completed | undefined)?.result.tool_call?.args;
    return typeof args === 'string' ? JSON.parse(args) : args;
  };

  const invoke = (
    node: ToolNode,
    id: string,
    args: Record<string, unknown>,
    name = 'call_tool'
  ): Promise<{ messages: ToolMessage[] }> =>
    node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [{ id, name, args }],
        }),
      ],
    }) as Promise<{ messages: ToolMessage[] }>;

  it('runs the target on the host and answers under the dispatcher call', async () => {
    const requests: t.ToolCallRequest[] = [];
    const completions: t.ProcessedToolCall[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          const batch = data as t.ToolExecuteBatchRequest;
          requests.push(...batch.toolCalls);
          batch.resolve([
            { toolCallId: 'call_ok', content: 'found', status: 'success' },
          ]);
        } else if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
          completions.push(
            (data as { result: t.ToolCompleteEvent }).result.tool_call
          );
        }
      });
    const dispatcherArgs = { name: 'late_tool', arguments: '{"q":"bolts"}' };

    const result = await invoke(createNode(), 'call_ok', dispatcherArgs);

    expect(requests).toEqual([
      expect.objectContaining({
        id: 'call_ok',
        name: 'late_tool',
        args: { q: 'bolts' },
      }),
    ]);
    expect(result.messages[0]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_ok',
      content: 'found',
    });
    expect(completions).toEqual([
      expect.objectContaining({
        id: 'call_ok',
        name: 'call_tool',
        args: JSON.stringify(dispatcherArgs),
        dispatched: { name: 'late_tool', args: '{"q":"bolts"}' },
      }),
    ]);
  });

  it('answers a call to a tool that is not deferred with an error and does not run it', async () => {
    const execute = jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockResolvedValue(undefined);

    const result = await invoke(createNode(), 'call_bad', {
      name: 'bound_tool',
    });

    expect(result.messages[0]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_bad',
      status: 'error',
    });
    expect(result.messages[0].content).toContain(
      'not available through call_tool'
    );
    expect(
      execute.mock.calls.some(
        ([event]) => event === GraphEvents.ON_TOOL_EXECUTE
      )
    ).toBe(false);
  });

  it('stores a direct call to a deferred tool as a dispatcher call', async () => {
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          const batch = data as t.ToolExecuteBatchRequest;
          batch.resolve([
            { toolCallId: 'call_ok', content: 'found', status: 'success' },
          ]);
        }
      });
    const ai = new AIMessage({
      id: 'ai_1',
      content: [
        {
          type: 'tool_use',
          id: 'call_ok',
          name: 'late_tool',
          input: { q: 'x' },
        },
      ],
      additional_kwargs: {
        tool_calls: [
          {
            id: 'call_ok',
            type: 'function',
            function: { name: 'late_tool', arguments: '{"q":"x"}' },
          },
        ],
      },
      response_metadata: {
        output: [
          {
            type: 'function_call',
            id: 'fc_1',
            call_id: 'call_ok',
            name: 'late_tool',
            arguments: '{"q":"x"}',
          },
        ],
      },
      tool_calls: [{ id: 'call_ok', name: 'late_tool', args: { q: 'x' } }],
    });

    const result = (await createNode().invoke({ messages: [ai] })) as {
      messages: Array<AIMessage | ToolMessage>;
    };

    const [rewritten, answer] = result.messages as [AIMessage, ToolMessage];
    const dispatcherArgs = { name: 'late_tool', arguments: '{"q":"x"}' };
    expect(rewritten.tool_calls?.[0]).toMatchObject({
      id: 'call_ok',
      name: 'call_tool',
      args: dispatcherArgs,
    });
    expect(rewritten.content).toEqual([
      {
        type: 'tool_use',
        id: 'call_ok',
        name: 'call_tool',
        input: dispatcherArgs,
      },
    ]);
    expect(rewritten.additional_kwargs.tool_calls?.[0].function).toEqual({
      name: 'call_tool',
      arguments: JSON.stringify(dispatcherArgs),
    });
    expect(rewritten.response_metadata.output).toEqual([
      {
        type: 'function_call',
        id: 'fc_1',
        call_id: 'call_ok',
        name: 'call_tool',
        arguments: JSON.stringify(dispatcherArgs),
      },
    ]);
    expect(answer).toMatchObject({ name: 'call_tool', content: 'found' });
  });

  it('keeps a direct call and its result under the target name when the message cannot be replaced', async () => {
    const completions: t.ProcessedToolCall[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          (data as t.ToolExecuteBatchRequest).resolve([
            { toolCallId: 'call_ok', content: 'found', status: 'success' },
          ]);
        } else if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
          completions.push(
            (data as { result: t.ToolCompleteEvent }).result.tool_call
          );
        }
      });
    const ai = new AIMessage({
      id: 'ai_1',
      content: '',
      tool_calls: [{ id: 'call_ok', name: 'late_tool', args: { q: 'x' } }],
    });

    const result = (await createNode().invoke([ai])) as Array<
      AIMessage | ToolMessage
    >;

    expect(result).toHaveLength(1);
    expect(result[0]).toMatchObject({ name: 'late_tool', content: 'found' });
    expect(completions).toEqual([
      expect.objectContaining({ id: 'call_ok', name: 'late_tool' }),
    ]);
    expect(completions[0].dispatched).toBeUndefined();
  });

  it('keeps a Gemini-signed direct call as signed instead of rewriting it', async () => {
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          (data as t.ToolExecuteBatchRequest).resolve([
            { toolCallId: 'call_ok', content: 'found', status: 'success' },
          ]);
        }
      });
    const model = 'gemini-3-pro-preview';
    const ai = new AIMessage({
      id: 'ai_1',
      content: '',
      tool_calls: [
        {
          id: 'call_ok',
          name: 'late_tool',
          args: { q: 'x' },
          type: 'tool_call',
        },
      ],
    });
    const signedCall = {
      functionCall: { id: 'call_ok', name: 'late_tool', args: { q: 'x' } },
      thoughtSignature: 'SIG',
    };
    captureGeminiReplayParts(ai, [signedCall], model);

    const result = (await createNode().invoke({ messages: [ai] })) as {
      messages: Array<AIMessage | ToolMessage>;
    };

    expect(result.messages).toHaveLength(1);
    const [answer] = result.messages as [ToolMessage];
    expect(answer).toMatchObject({ name: 'late_tool', content: 'found' });
    const request = convertBaseMessagesToContent(
      [new HumanMessage('hi'), ai, answer],
      false,
      false,
      model
    );
    expect(request?.[1].parts[0]).toMatchObject({
      functionCall: { name: 'late_tool' },
      thoughtSignature: 'SIG',
    });
  });

  it('keeps the target resolved_args under dispatched, beside the dispatcher args', async () => {
    const completions: t.ProcessedToolCall[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
          completions.push(
            (data as { result: t.ToolCompleteEvent }).result.tool_call
          );
        }
      });
    const echo = tool(
      async (input) => `ran ${(input as { command: string }).command}`,
      {
        name: 'echo',
        description: 'echo',
        schema: z.object({ command: z.string() }),
      }
    ) as StructuredToolInterface;
    const node = new ToolNode({
      tools: [echo],
      toolDefinitions: new Map([
        ['echo', { name: 'echo', defer_loading: true }],
      ]),
      toolDispatch: true,
      toolOutputReferences: { enabled: true },
      toolCallStepIds: new Map([
        ['c1', 'step_c1'],
        ['c2', 'step_c2'],
      ]),
    });
    const dispatch = (id: string, command: string): Promise<unknown> =>
      node.invoke(
        {
          messages: [
            new AIMessage({
              content: '',
              tool_calls: [
                {
                  id,
                  name: 'call_tool',
                  args: {
                    name: 'echo',
                    arguments: JSON.stringify({ command }),
                  },
                },
              ],
            }),
          ],
        },
        { configurable: { run_id: 'dispatch-refs' } }
      );

    await dispatch('c1', 'first');
    await dispatch('c2', 'echo {{tool0turn0}}');

    const second = completions.find((call) => call.id === 'c2');
    expect(second).toMatchObject({ name: 'call_tool' });
    expect(second).not.toHaveProperty('resolved_args');
    expect(JSON.parse(second?.dispatched?.args as string)).toEqual({
      command: 'echo {{tool0turn0}}',
    });
    expect(JSON.parse(second?.dispatched?.resolved_args as string)).toEqual({
      command: 'echo ran first',
    });
  });

  it('refuses a deferred target that canDispatch rejects without running it', async () => {
    const execute = jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockResolvedValue(undefined);
    const node = new ToolNode({
      tools: [makeTool('bound_tool'), makeTool('late_tool')],
      eventDrivenMode: true,
      toolDefinitions: definitions,
      toolDispatch: { canDispatch: (name) => name !== 'late_tool' },
      toolCallStepIds: new Map([['call_bad', 'step_bad']]),
    });

    const result = await invoke(node, 'call_bad', {
      name: 'late_tool',
      arguments: '{"q":"x"}',
    });

    expect(result.messages[0]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_bad',
      status: 'error',
    });
    expect(completedArgs(execute, 'call_bad')).toEqual({
      name: 'late_tool',
      arguments: '{"q":"x"}',
    });
    expect(result.messages[0].content).toContain(
      'not available through call_tool'
    );
    expect(
      execute.mock.calls.some(
        ([event]) => event === GraphEvents.ON_TOOL_EXECUTE
      )
    ).toBe(false);
  });

  it('refuses a disabled tool without running it', async () => {
    const execute = jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockResolvedValue(undefined);
    const node = new ToolNode({
      tools: [makeTool('off_tool')],
      eventDrivenMode: true,
      toolDefinitions: new Map([
        [
          'off_tool',
          { name: 'off_tool', disabled: { reason: 'switched off' } },
        ],
      ]),
      toolCallStepIds: new Map([['call_bad', 'step_bad']]),
    });

    const result = await invoke(node, 'call_bad', { q: 'x' }, 'off_tool');

    expect(result.messages[0]).toMatchObject({
      name: 'off_tool',
      status: 'error',
    });
    expect(result.messages[0].content).toContain('switched off');
    expect(completedArgs(execute, 'call_bad')).toEqual({ q: 'x' });
    expect(
      execute.mock.calls.some(
        ([event]) => event === GraphEvents.ON_TOOL_EXECUTE
      )
    ).toBe(false);
  });

  it('completes a failed dispatched call under the dispatcher call, not through the error handler', async () => {
    const completions: t.ProcessedToolCall[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
          completions.push(
            (data as { result: t.ToolCompleteEvent }).result.tool_call
          );
        }
      });
    const errorHandler = jest.fn(async () => true);
    const node = new ToolNode({
      tools: [
        makeTool('late_tool', async () => {
          throw new Error('boom');
        }),
      ],
      toolDefinitions: definitions,
      toolDispatch: true,
      errorHandler:
        errorHandler as unknown as t.ToolNodeConstructorParams['errorHandler'],
      toolCallStepIds: new Map([['call_ok', 'step_ok']]),
    });

    const result = await invoke(node, 'call_ok', {
      name: 'late_tool',
      arguments: '{"q":"x"}',
    });

    expect(errorHandler).not.toHaveBeenCalled();
    expect(result.messages[0]).toMatchObject({
      name: 'call_tool',
      status: 'error',
    });
    expect(completions).toEqual([
      expect.objectContaining({
        id: 'call_ok',
        name: 'call_tool',
        dispatched: { name: 'late_tool', args: '{"q":"x"}' },
      }),
    ]);
  });

  it('unwraps and refuses calls that arrive through Send like those in an assistant message', async () => {
    const requests: t.ToolCallRequest[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          const batch = data as t.ToolExecuteBatchRequest;
          requests.push(...batch.toolCalls);
          batch.resolve(
            batch.toolCalls.map((call) => ({
              toolCallId: call.id,
              content: 'found',
              status: 'success' as const,
            }))
          );
        }
      });
    const node = new ToolNode({
      tools: [makeTool('late_tool'), makeTool('off_tool')],
      eventDrivenMode: true,
      toolDefinitions: new Map([
        ...definitions,
        [
          'off_tool',
          { name: 'off_tool', disabled: { reason: 'switched off' } },
        ],
      ]),
      toolDispatch: true,
    });
    const send = (
      id: string,
      name: string,
      args: Record<string, unknown>
    ): Promise<{ messages: ToolMessage[] }> =>
      node.invoke({
        messages: [],
        lg_tool_call: { id, name, args },
      }) as Promise<{ messages: ToolMessage[] }>;

    const dispatched = await send('call_ok', 'call_tool', {
      name: 'late_tool',
      arguments: '{"q":"x"}',
    });
    const disabled = await send('call_off', 'off_tool', {});

    expect(requests).toEqual([
      expect.objectContaining({ id: 'call_ok', name: 'late_tool' }),
    ]);
    expect(dispatched.messages[0]).toMatchObject({
      name: 'call_tool',
      content: 'found',
    });
    expect(disabled.messages[0]).toMatchObject({
      name: 'off_tool',
      status: 'error',
    });
    expect(disabled.messages[0].content).toContain('switched off');
  });

  describe('hook edits of a dispatched call', () => {
    /** Collects completions; event-path calls succeed with the args they ran with. */
    const capture = (): {
      completions: t.ProcessedToolCall[];
      requests: t.ToolCallRequest[];
    } => {
      const completions: t.ProcessedToolCall[] = [];
      const requests: t.ToolCallRequest[] = [];
      jest
        .spyOn(events, 'safeDispatchCustomEvent')
        .mockImplementation(async (event, data): Promise<void> => {
          if (event === GraphEvents.ON_TOOL_EXECUTE) {
            const batch = data as t.ToolExecuteBatchRequest;
            requests.push(...batch.toolCalls);
            batch.resolve(
              batch.toolCalls.map((call) => ({
                toolCallId: call.id,
                content: 'found',
                status: 'success' as const,
              }))
            );
          } else if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
            completions.push(
              (data as { result: t.ToolCompleteEvent }).result.tool_call
            );
          }
        });
      return { completions, requests };
    };

    const hookNode = (
      hook: (input: {
        toolInput: Record<string, unknown>;
      }) => PreToolUseHookOutput,
      eventDrivenMode = true
    ): ToolNode => {
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [async (input): Promise<PreToolUseHookOutput> => hook(input)],
      });
      return new ToolNode({
        tools: [
          tool(async (input) => `ran ${(input as { q: string }).q}`, {
            name: 'late_tool',
            description: 'late_tool',
            schema: z.object({ q: z.string() }),
          }) as StructuredToolInterface,
        ],
        eventDrivenMode,
        toolDefinitions: definitions,
        toolDispatch: true,
        hookRegistry: registry,
        toolCallStepIds: new Map([['call_ok', 'step_ok']]),
      });
    };

    it('persists a PreToolUse updatedInput in the dispatcher args', async () => {
      const { completions, requests } = capture();

      await invoke(
        hookNode(() => ({ updatedInput: { q: 'safe' } })),
        'call_ok',
        { name: 'late_tool', arguments: '{"q":"unsafe"}' }
      );

      expect(requests[0].args).toEqual({ q: 'safe' });
      expect(completions[0]).toMatchObject({
        name: 'call_tool',
        args: JSON.stringify({ name: 'late_tool', arguments: '{"q":"safe"}' }),
        dispatched: { name: 'late_tool', args: '{"q":"safe"}' },
      });
    });

    it('persists an in-place PreToolUse edit in the dispatcher args', async () => {
      const { completions, requests } = capture();

      await invoke(
        hookNode((input) => {
          input.toolInput.q = 'safe';
          return {};
        }),
        'call_ok',
        { name: 'late_tool', arguments: '{"q":"unsafe"}' }
      );

      expect(requests[0].args).toEqual({ q: 'safe' });
      expect(completions[0]).toMatchObject({
        args: JSON.stringify({ name: 'late_tool', arguments: '{"q":"safe"}' }),
      });
    });

    it('persists a PreToolUse rewrite of a directly run dispatched call', async () => {
      const { completions } = capture();

      const result = await invoke(
        hookNode(() => ({ updatedInput: { q: 'safe' } }), false),
        'call_ok',
        { name: 'late_tool', arguments: '{"q":"unsafe"}' }
      );

      expect(result.messages[0].content).toBe('ran safe');
      expect(completions[0]).toMatchObject({
        name: 'call_tool',
        args: JSON.stringify({ name: 'late_tool', arguments: '{"q":"safe"}' }),
      });
    });

    it('keeps the dispatcher args as the model wrote them when a hook only looks', async () => {
      const { completions } = capture();
      const dispatcherArgs = { name: 'late_tool', arguments: '{ "q": "x" }' };

      await invoke(
        hookNode(() => ({})),
        'call_ok',
        dispatcherArgs
      );

      expect(completions[0]).toMatchObject({
        args: JSON.stringify(dispatcherArgs),
        dispatched: { name: 'late_tool', args: '{"q":"x"}' },
      });
    });

    it('keeps the dispatcher args as the model wrote them when only schema coercion changed the target args', async () => {
      const { completions, requests } = capture();
      const node = new ToolNode({
        tools: [makeTool('count_tool')],
        eventDrivenMode: true,
        toolDefinitions: new Map([
          [
            'count_tool',
            {
              name: 'count_tool',
              defer_loading: true,
              parameters: {
                type: 'object',
                properties: { n: { type: 'integer' } },
              },
            },
          ],
        ]),
        toolDispatch: true,
        toolCallStepIds: new Map([['call_ok', 'step_ok']]),
      });
      const dispatcherArgs = { name: 'count_tool', arguments: '{"n":"5"}' };

      await invoke(node, 'call_ok', dispatcherArgs);

      expect(requests[0].args).toEqual({ n: 5 });
      expect(completions[0]).toMatchObject({
        args: JSON.stringify(dispatcherArgs),
        dispatched: { name: 'count_tool', args: '{"n":5}' },
      });
    });

    it.each([true, false])(
      'persists an approval edit of a checkpoint-resumed dispatched call (event=%s)',
      async (eventDrivenMode) => {
        const { completions } = capture();
        const registry = new HookRegistry();
        registry.register('PreToolUse', {
          hooks: [
            async (): Promise<PreToolUseHookOutput> => ({ decision: 'ask' }),
          ],
        });
        const node = new ToolNode({
          tools: [makeTool('late_tool')],
          eventDrivenMode,
          toolDefinitions: definitions,
          toolDispatch: true,
          hookRegistry: registry,
          humanInTheLoop: { enabled: true },
          toolCallStepIds: new Map([['call_ok', 'step_ok']]),
        });
        const graph = new StateGraph(MessagesAnnotation)
          .addNode('tools', (state, options) => node.invoke(state, options))
          .addEdge(START, 'tools')
          .addEdge('tools', END)
          .compile({ checkpointer: new MemorySaver() });
        const options = {
          configurable: {
            run_id: 'run',
            thread_id: `dispatch-edit-${eventDrivenMode}`,
          },
        };
        await graph.invoke(
          {
            messages: [
              new AIMessage({
                content: '',
                tool_calls: [
                  {
                    id: 'call_ok',
                    name: 'call_tool',
                    args: { name: 'late_tool', arguments: '{"q":"unsafe"}' },
                  },
                ],
              }),
            ],
          },
          options
        );
        await graph.invoke(
          new Command({
            resume: [{ type: 'edit', updatedInput: { q: 'safe' } }],
          }),
          options
        );

        expect(completions.at(-1)).toMatchObject({
          name: 'call_tool',
          args: JSON.stringify({
            name: 'late_tool',
            arguments: '{"q":"safe"}',
          }),
        });
      }
    );

    it('gives PermissionDenied the target and keeps the denied dispatcher call', async () => {
      const { completions, requests } = capture();
      const denied: Array<{ toolName: string; toolInput: unknown }> = [];
      const registry = new HookRegistry();
      registry.register('PreToolUse', {
        hooks: [
          async (): Promise<PreToolUseHookOutput> => ({ decision: 'deny' }),
        ],
      });
      registry.register('PermissionDenied', {
        hooks: [
          async (input): Promise<Record<string, never>> => {
            denied.push({
              toolName: input.toolName,
              toolInput: input.toolInput,
            });
            return {};
          },
        ],
      });
      const node = new ToolNode({
        tools: [makeTool('late_tool')],
        eventDrivenMode: true,
        toolDefinitions: definitions,
        toolDispatch: true,
        hookRegistry: registry,
        toolCallStepIds: new Map([['call_ok', 'step_ok']]),
      });
      const dispatcherArgs = { name: 'late_tool', arguments: '{"q":"x"}' };

      const result = await invoke(node, 'call_ok', dispatcherArgs);

      expect(requests).toEqual([]);
      expect(denied).toEqual([
        { toolName: 'late_tool', toolInput: { q: 'x' } },
      ]);
      expect(result.messages[0]).toMatchObject({
        name: 'call_tool',
        status: 'error',
      });
      expect(completions[0]).toMatchObject({
        name: 'call_tool',
        args: JSON.stringify(dispatcherArgs),
      });
    });
  });

  it('dispatches a deferred tool added dynamically via toolAdditions', async () => {
    const completions: t.ProcessedToolCall[] = [];
    const requests: t.ToolCallRequest[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          const batch = data as t.ToolExecuteBatchRequest;
          requests.push(...batch.toolCalls);
          batch.resolve(
            batch.toolCalls.map((call) => ({
              toolCallId: call.id,
              content: 'found',
              status: 'success' as const,
            }))
          );
        } else if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
          completions.push(
            (data as { result: t.ToolCompleteEvent }).result.tool_call
          );
        }
      });
    const dynamicDeferred: t.LCTool = {
      name: 'dynamic_late_tool',
      defer_loading: true,
    };
    const node = new ToolNode({
      tools: [],
      eventDrivenMode: true,
      toolDefinitions: new Map(),
      getToolAdditions: () =>
        new Map([[dynamicDeferred.name, dynamicDeferred]]),
      toolDispatch: true,
      toolCallStepIds: new Map([['call_dyn', 'step_dyn']]),
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_dyn',
              name: 'call_tool',
              args: { name: 'dynamic_late_tool', arguments: '{"q":"dyn"}' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(requests).toMatchObject([
      { name: 'dynamic_late_tool', args: { q: 'dyn' } },
    ]);
    expect(result.messages[0]).toMatchObject({
      name: 'call_tool',
      status: 'success',
    });
    expect(completions[0]).toMatchObject({
      name: 'call_tool',
      dispatched: { name: 'dynamic_late_tool', args: '{"q":"dyn"}' },
    });
  });

  it('enforces toolRegistry caller overrides when resolving dispatched targets', async () => {
    const requests: t.ToolCallRequest[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          requests.push(...(data as t.ToolExecuteBatchRequest).toolCalls);
        }
      });
    const node = new ToolNode({
      tools: [],
      eventDrivenMode: true,
      toolDefinitions: new Map([
        ['code_only_tool', { name: 'code_only_tool', defer_loading: true }],
      ]),
      toolRegistry: new Map([
        [
          'code_only_tool',
          {
            name: 'code_only_tool',
            defer_loading: true,
            allowed_callers: ['code_execution'],
          },
        ],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_code_only',
              name: 'call_tool',
              args: { name: 'code_only_tool', arguments: '{}' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(requests).toEqual([]);
    expect(result.messages[0]).toMatchObject({
      name: 'call_tool',
      status: 'error',
    });
  });

  it('excludes disabled tools from programmatic inner tool execution', () => {
    const disabledTool = makeTool('off_ptc_tool');
    const activeTool = makeTool('on_ptc_tool');
    const node = new ToolNode({
      tools: [disabledTool, activeTool],
      toolRegistry: new Map([
        [
          'off_ptc_tool',
          {
            name: 'off_ptc_tool',
            allowed_callers: ['direct', 'code_execution'],
            disabled: { reason: 'switched off' },
          },
        ],
        [
          'on_ptc_tool',
          {
            name: 'on_ptc_tool',
            allowed_callers: ['direct', 'code_execution'],
          },
        ],
      ]),
    });

    const programmatic = (
      node as unknown as {
        getProgrammaticTools: () => t.ProgrammaticCache;
      }
    ).getProgrammaticTools();

    expect(programmatic.toolMap.has('off_ptc_tool')).toBe(false);
    expect(programmatic.toolMap.has('on_ptc_tool')).toBe(true);
    expect(programmatic.disallowedToolDefs?.map((d) => d.name)).toContain(
      'off_ptc_tool'
    );
  });

  it('preserves dispatched target identity for per-tool Langfuse output redaction', async () => {
    const node = new ToolNode({
      tools: [makeTool('secret_lookup', async () => 'TOP_SECRET_VALUE')],
      toolDefinitions: new Map([
        ['secret_lookup', { name: 'secret_lookup', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const aiMessage = new AIMessage({
      content: '',
      tool_calls: [
        {
          id: 'call_secret',
          name: 'call_tool',
          args: { name: 'secret_lookup', arguments: '{}' },
        },
      ],
    });
    const result = (await node.invoke({
      messages: [aiMessage],
    })) as { messages: ToolMessage[] };

    const toolMsg = result.messages[0];
    expect(toolMsg.name).toBe('call_tool');
    expect(toolMsg.additional_kwargs.dispatched_tool_name).toBe(
      'secret_lookup'
    );

    const span = {
      name: 'ChatAnthropic',
      attributes: {
        [LangfuseOtelSpanAttributes.OBSERVATION_INPUT]: JSON.stringify([
          {
            role: 'assistant',
            tool_calls: aiMessage.tool_calls,
          },
          {
            role: 'tool',
            name: toolMsg.name,
            tool_call_id: toolMsg.tool_call_id,
            content: toolMsg.content,
            additional_kwargs: toolMsg.additional_kwargs,
          },
        ]),
      },
    } as unknown as ReadableSpan;

    redactLangfuseSpanToolOutputs(span, {
      enabled: true,
      redactedToolNames: new Set(['secret_lookup']),
      redactedToolNameMatchMode: 'exact',
      redactionText: LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT,
    });

    const serialized = String(
      span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_INPUT]
    );
    expect(serialized).not.toContain('TOP_SECRET_VALUE');
    expect(serialized).toContain(LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT);
  });

  it('still redacts an ordinary host tool named call_tool when redactedToolNames includes call_tool', () => {
    const span = {
      name: 'ChatAnthropic',
      attributes: {
        [LangfuseOtelSpanAttributes.OBSERVATION_INPUT]: JSON.stringify([
          {
            role: 'assistant',
            tool_calls: [
              {
                id: 'call_ordinary',
                name: 'call_tool',
                args: { name: 'public_lookup' },
              },
            ],
          },
          {
            role: 'tool',
            name: 'call_tool',
            tool_call_id: 'call_ordinary',
            content: 'HOST_CALL_TOOL_SECRET',
          },
        ]),
      },
    } as unknown as ReadableSpan;

    redactLangfuseSpanToolOutputs(span, {
      enabled: true,
      redactedToolNames: new Set(['call_tool']),
      redactedToolNameMatchMode: 'exact',
      redactionText: LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT,
    });

    const serialized = String(
      span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_INPUT]
    );
    expect(serialized).not.toContain('HOST_CALL_TOOL_SECRET');
    expect(serialized).toContain(LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT);
  });

  it('refuses prepared subagent prestart when subagent is disabled in toolRegistry', () => {
    const invoked = jest.fn(async (): Promise<string> => 'ran');
    const prepared = new PreparedSubagents();
    prepared.begin('attempt-1');
    const node = new ToolNode({
      tools: [makeTool(Constants.SUBAGENT, invoked)],
      toolRegistry: new Map([
        [
          Constants.SUBAGENT,
          { name: Constants.SUBAGENT, disabled: { reason: 'switched off' } },
        ],
      ]),
      preparedSubagents: prepared,
    });

    node.prestartSubagent(
      {
        id: 'call_sub',
        name: Constants.SUBAGENT,
        args: { description: 'Research', subagent_type: 'researcher' },
      },
      'attempt-1',
      { configurable: { run_id: 'run-1' } },
      2
    );

    expect(invoked).not.toHaveBeenCalled();
  });

  it('rejects ID-less direct calls to disabled tools instead of invoking them', async () => {
    const invoked = jest.fn(async (): Promise<string> => 'ran');
    const node = new ToolNode({
      tools: [makeTool('disabled_zero_arg', invoked)],
      toolDefinitions: new Map([
        [
          'disabled_zero_arg',
          { name: 'disabled_zero_arg', disabled: { reason: 'switched off' } },
        ],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [{ name: 'disabled_zero_arg', args: {} }],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(invoked).not.toHaveBeenCalled();
    expect(result.messages[0]).toMatchObject({
      name: 'disabled_zero_arg',
      status: 'error',
    });
  });

  it('keeps non-deferred tools as already_loaded with direct guidance in createToolSearch when onlyDeferred is false', async () => {
    const toolRegistry = new Map<string, t.LCTool>([
      [
        'bound_search',
        {
          name: 'bound_search',
          description: 'Already bound search tool',
          defer_loading: false,
        },
      ],
    ]);
    const searchTool = createToolSearch({
      toolRegistry,
      mode: 'local',
      onlyDeferred: false,
      toolDispatch: true,
    });

    const raw = (await searchTool.invoke({
      query: 'bound_search',
    })) as string;
    const parsed = JSON.parse(raw) as {
      tools: Array<{ name: string; status: string }>;
      call_with?: string;
      next?: string;
    };

    expect(parsed.tools).toEqual([
      expect.objectContaining({
        name: 'bound_search',
        status: 'already_loaded',
      }),
    ]);
    expect(parsed.call_with).toBeUndefined();
    expect(parsed.next).toBeDefined();
  });

  it('refuses prepared subagent prestart when subagent is deferred under toolDispatch', () => {
    const invoked = jest.fn(async (): Promise<string> => 'ran');
    const prepared = new PreparedSubagents();
    prepared.begin('attempt-deferred');
    const node = new ToolNode({
      tools: [makeTool(Constants.SUBAGENT, invoked)],
      toolDefinitions: new Map([
        [Constants.SUBAGENT, { name: Constants.SUBAGENT, defer_loading: true }],
      ]),
      toolDispatch: { canDispatch: () => false },
      preparedSubagents: prepared,
    });

    node.prestartSubagent(
      {
        id: 'call_sub_def',
        name: Constants.SUBAGENT,
        args: { description: 'Research', subagent_type: 'researcher' },
      },
      'attempt-deferred',
      { configurable: { run_id: 'run-1' } },
      2
    );

    expect(invoked).not.toHaveBeenCalled();
  });

  it('normalizes dispatched read_file ToolMessage name to call_tool on two-phase event batches', async () => {
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          const batch = data as t.ToolExecuteBatchRequest;
          batch.resolve(
            batch.toolCalls.map((tc) => ({
              toolCallId: tc.id,
              content: `ok:${tc.name}`,
              status: 'success' as const,
            }))
          );
        }
      });

    const node = new ToolNode({
      tools: [],
      eventDrivenMode: true,
      toolDefinitions: new Map([
        ['execute_code', { name: 'execute_code' }],
        ['read_file', { name: 'read_file', defer_loading: true }],
      ]),
      toolDispatch: true,
      toolCallStepIds: new Map([
        ['call_exec', 'step_exec'],
        ['call_read', 'step_read'],
      ]),
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            { id: 'call_exec', name: 'execute_code', args: { code: '1+1' } },
            {
              id: 'call_read',
              name: 'call_tool',
              args: { name: 'read_file', arguments: '{"path":"a.txt"}' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(result.messages[0]).toMatchObject({
      name: 'execute_code',
      tool_call_id: 'call_exec',
    });
    expect(result.messages[1]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_read',
      additional_kwargs: expect.objectContaining({
        dispatched_tool_name: 'read_file',
      }),
    });
  });

  it('normalizes dispatched ToolMessages inside Command update.messages', async () => {
    const cmdTool = tool(
      async (_args, config) =>
        new Command({
          update: {
            messages: [
              new ToolMessage({
                content: 'command result',
                name: 'cmd_target',
                tool_call_id:
                  (config as { toolCall?: { id?: string } }).toolCall?.id ??
                  'call_cmd',
              }),
            ],
          },
        }),
      {
        name: 'cmd_target',
        description: 'Returns a Command with a ToolMessage',
        schema: z.object({}).passthrough(),
      }
    ) as StructuredToolInterface;

    const node = new ToolNode({
      tools: [cmdTool],
      toolDefinitions: new Map([
        ['cmd_target', { name: 'cmd_target', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_cmd',
              name: 'call_tool',
              args: { name: 'cmd_target', arguments: '{}' },
            },
          ],
        }),
      ],
    })) as Command[];

    const cmd = Array.isArray(result) ? result[0] : result;
    const msgs = (cmd.update as { messages: ToolMessage[] }).messages;
    expect(msgs[0]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_cmd',
      additional_kwargs: expect.objectContaining({
        dispatched_tool_name: 'cmd_target',
      }),
    });
  });

  it('preserves two-phase read_file ordering when rewriting a direct deferred call with an ID-bearing AI message', async () => {
    const batches: string[][] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          const batch = data as t.ToolExecuteBatchRequest;
          batches.push(batch.toolCalls.map((tc) => tc.name));
          batch.resolve(
            batch.toolCalls.map((tc) => ({
              toolCallId: tc.id,
              content: `ok:${tc.name}`,
              status: 'success' as const,
            }))
          );
        }
      });

    const node = new ToolNode({
      tools: [],
      eventDrivenMode: true,
      toolDefinitions: new Map([
        ['execute_code', { name: 'execute_code' }],
        ['read_file', { name: 'read_file', defer_loading: true }],
      ]),
      toolDispatch: true,
      toolCallStepIds: new Map([
        ['call_exec', 'step_exec'],
        ['call_read', 'step_read'],
      ]),
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          id: 'ai_with_id',
          content: '',
          tool_calls: [
            { id: 'call_exec', name: 'execute_code', args: { code: '1+1' } },
            { id: 'call_read', name: 'read_file', args: { path: 'a.txt' } },
          ],
        }),
      ],
    })) as { messages: Array<AIMessage | ToolMessage> };

    expect(batches).toEqual([['execute_code'], ['read_file']]);
    const toolMsgs = result.messages.filter((m) => ToolMessage.isInstance(m));
    expect(toolMsgs[1]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_read',
      additional_kwargs: expect.objectContaining({
        dispatched_tool_name: 'read_file',
      }),
    });
  });

  it('rewrites assistant snapshots carried inside Command.update.messages for direct deferred calls', async () => {
    const cmdTool = tool(
      async (_input, runtime) => {
        const state = (
          runtime as { state?: { messages?: Array<AIMessage | ToolMessage> } }
        ).state;
        const prior = state?.messages ?? [];
        return new Command({
          update: {
            messages: [
              ...prior,
              new ToolMessage({
                content: 'command-ok',
                name: 'cmd_target',
                tool_call_id: 'call_cmd_direct',
              }),
            ],
          },
        });
      },
      {
        name: 'cmd_target',
        description: 'Returns a Command with state snapshot',
        schema: z.object({}),
      }
    ) as StructuredToolInterface;

    const node = new ToolNode({
      tools: [cmdTool],
      toolDefinitions: new Map([
        ['cmd_target', { name: 'cmd_target', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          id: 'ai_cmd_snap',
          content: '',
          tool_calls: [{ id: 'call_cmd_direct', name: 'cmd_target', args: {} }],
        }),
      ],
    })) as Array<{ messages?: Array<AIMessage | ToolMessage> } | Command>;

    const cmd = (Array.isArray(result) ? result : [result]).find(
      (item): item is Command => item instanceof Command
    )!;
    expect(cmd).toBeDefined();
    const msgs = (cmd.update as { messages: Array<AIMessage | ToolMessage> })
      .messages;
    const aiSnapshot = msgs.find((m) => m.id === 'ai_cmd_snap') as AIMessage;
    const toolMsg = msgs.find((m) => ToolMessage.isInstance(m)) as ToolMessage;
    expect(aiSnapshot.tool_calls?.[0]).toMatchObject({
      id: 'call_cmd_direct',
      name: 'call_tool',
      args: { name: 'cmd_target', arguments: '{}' },
    });
    expect(toolMsg).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_cmd_direct',
      additional_kwargs: expect.objectContaining({
        dispatched_tool_name: 'cmd_target',
      }),
    });
  });

  it('keeps dispatcher metadata invocation-local so reused tool call IDs do not leak across calls', async () => {
    const echoTool = tool(async ({ q }: { q: string }) => `echo:${q}`, {
      name: 'echo_tool',
      description: 'Echoes text',
      schema: z.object({ q: z.string() }),
    }) as StructuredToolInterface;
    const lateTool = tool(async ({ q }: { q: string }) => `late:${q}`, {
      name: 'late_tool',
      description: 'Deferred tool',
      schema: z.object({ q: z.string() }),
    }) as StructuredToolInterface;

    const node = new ToolNode({
      tools: [echoTool, lateTool],
      toolDefinitions: new Map([
        ['echo_tool', { name: 'echo_tool' }],
        ['late_tool', { name: 'late_tool', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const first = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'shared_call_id',
              name: 'call_tool',
              args: { name: 'late_tool', arguments: '{"q":"one"}' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };
    expect(first.messages[0]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'shared_call_id',
      content: 'late:one',
    });

    const second = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            { id: 'shared_call_id', name: 'echo_tool', args: { q: 'two' } },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };
    expect(second.messages[0]).toMatchObject({
      name: 'echo_tool',
      tool_call_id: 'shared_call_id',
      content: 'echo:two',
    });
  });

  it('preserves tool_search discoveries after rewriting a streamed AIMessageChunk with a direct deferred call', () => {
    const chunk = new AIMessageChunk({
      id: 'ai_stream_search',
      content: '',
      tool_calls: [
        {
          id: 'call_search',
          name: Constants.TOOL_SEARCH,
          args: { query: 'code' },
        },
        { id: 'call_deferred', name: 'late_tool', args: { q: 'hi' } },
      ],
    });
    const rewritten = rewriteDispatchedToolCalls(
      chunk,
      new Map([
        [
          'call_deferred',
          {
            name: 'call_tool',
            args: { name: 'late_tool', arguments: '{"q":"hi"}' },
          },
        ],
      ])
    );
    const searchResult = new ToolMessage({
      name: Constants.TOOL_SEARCH,
      tool_call_id: 'call_search',
      content: 'found',
      artifact: { tool_references: [{ tool_name: 'code_tool' }] },
    });
    const deferredResult = new ToolMessage({
      name: 'call_tool',
      tool_call_id: 'call_deferred',
      content: 'ok',
    });

    expect(
      hasToolSearchInCurrentTurn([rewritten, searchResult, deferredResult])
    ).toBe(true);
    expect(
      extractToolDiscoveries([rewritten, searchResult, deferredResult])
    ).toEqual(['code_tool']);
  });

  it('resolves dispatched transfer identity in MultiAgentGraph.processHandoffReception', () => {
    const graph = new MultiAgentGraph({
      runId: 'handoff-dispatch-test',
      agents: [
        {
          agentId: 'router',
          provider: 'openai' as never,
          clientOptions: {},
          instructions: 'Route tasks.',
        },
        {
          agentId: 'worker',
          provider: 'openai' as never,
          clientOptions: {},
          instructions: 'Do work.',
        },
      ],
      edges: [{ from: 'router', to: 'worker', edgeType: 'handoff' }],
    });

    const reception = (
      graph as unknown as {
        processHandoffReception: (
          messages: Array<HumanMessage | AIMessage | ToolMessage>,
          agentId: string
        ) => {
          filteredMessages: Array<HumanMessage | AIMessage | ToolMessage>;
          instructions: string | null;
          sourceAgentName: string | null;
        } | null;
      }
    ).processHandoffReception(
      [
        new HumanMessage('Please delegate this.'),
        new AIMessage({
          id: 'ai_handoff',
          content: [
            { type: 'text', text: 'Delegating now.' },
            {
              type: 'tool_use',
              id: 'call_xfer',
              name: 'call_tool',
              input: {
                name: `${Constants.LC_TRANSFER_TO_}worker`,
                arguments: '{}',
              },
            },
          ],
          tool_calls: [
            {
              id: 'call_xfer',
              name: 'call_tool',
              args: {
                name: `${Constants.LC_TRANSFER_TO_}worker`,
                arguments: '{}',
              },
            },
          ],
        }),
        new ToolMessage({
          name: 'call_tool',
          tool_call_id: 'call_xfer',
          content: 'Transferred to worker.',
          additional_kwargs: {
            [DISPATCHED_TOOL_NAME_KEY]: `${Constants.LC_TRANSFER_TO_}worker`,
            handoff_instructions: 'Focus on the release notes.',
            handoff_source_name: 'Router Agent',
          },
        }),
      ],
      'worker'
    );

    expect(reception).not.toBeNull();
    expect(reception?.instructions).toBe('Focus on the release notes.');
    expect(reception?.sourceAgentName).toBe('Router Agent');
    expect(
      reception?.filteredMessages.some((m) => ToolMessage.isInstance(m))
    ).toBe(false);
  });

  it('retains dispatched_tool_name on ToolMessages reconstructed by formatAgentMessages while stripping display-only assistant metadata', () => {
    const { messages } = formatAgentMessages([
      {
        role: 'assistant',
        content: [
          {
            type: 'tool_call',
            tool_call: {
              id: 'call_restored',
              name: 'call_tool',
              args: JSON.stringify({
                name: 'secret_tool',
                arguments: JSON.stringify({ q: 'sensitive' }),
              }),
              output: 'top secret output',
              dispatched: {
                name: 'secret_tool',
                args: '{"q":"sensitive"}',
                resolved_args: '{"q":"resolved-secret"}',
              },
            },
          } as never,
        ],
      },
    ]);

    const aiMsg = messages.find((m) => m.getType() === 'ai') as AIMessage;
    const toolMsg = messages.find((m) =>
      ToolMessage.isInstance(m)
    ) as ToolMessage;
    expect(aiMsg.tool_calls?.[0]).not.toHaveProperty('dispatched');
    expect(toolMsg).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_restored',
      additional_kwargs: expect.objectContaining({
        [DISPATCHED_TOOL_NAME_KEY]: 'secret_tool',
      }),
    });
  });

  it('attaches parallel handoff metadata when parallel lc_transfer_to_* tools run through call_tool', async () => {
    const makeTransfer = (dest: string) =>
      tool(
        async (_input, runtime) => {
          const state = (
            runtime as { state?: { messages?: Array<AIMessage | ToolMessage> } }
          ).state;
          const callId = dest === 'worker_a' ? 'call_xfer_a' : 'call_xfer_b';
          return new Command({
            goto: dest,
            graph: Command.PARENT,
            update: {
              messages: [
                ...(state?.messages ?? []),
                new ToolMessage({
                  content: `Transferred to ${dest}`,
                  name: `${Constants.LC_TRANSFER_TO_}${dest}`,
                  tool_call_id: callId,
                }),
              ],
            },
          });
        },
        {
          name: `${Constants.LC_TRANSFER_TO_}${dest}`,
          description: `Transfer to ${dest}`,
          schema: z.object({}),
        }
      ) as StructuredToolInterface;

    const node = new ToolNode({
      tools: [makeTransfer('worker_a'), makeTransfer('worker_b')],
      toolDefinitions: new Map([
        [
          `${Constants.LC_TRANSFER_TO_}worker_a`,
          { name: `${Constants.LC_TRANSFER_TO_}worker_a`, defer_loading: true },
        ],
        [
          `${Constants.LC_TRANSFER_TO_}worker_b`,
          { name: `${Constants.LC_TRANSFER_TO_}worker_b`, defer_loading: true },
        ],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          id: 'ai_parallel_xfer',
          content: '',
          tool_calls: [
            {
              id: 'call_xfer_a',
              name: 'call_tool',
              args: {
                name: `${Constants.LC_TRANSFER_TO_}worker_a`,
                arguments: '{}',
              },
            },
            {
              id: 'call_xfer_b',
              name: 'call_tool',
              args: {
                name: `${Constants.LC_TRANSFER_TO_}worker_b`,
                arguments: '{}',
              },
            },
          ],
        }),
      ],
    })) as Command | Command[];

    const cmd = Array.isArray(result) ? result[0] : result;
    const sends = cmd.goto as unknown as Array<{
      args: { messages: Array<AIMessage | ToolMessage> };
    }>;
    expect(Array.isArray(sends)).toBe(true);
    expect(sends).toHaveLength(2);
    const firstToolMsg = sends[0].args.messages.find((m) =>
      ToolMessage.isInstance(m)
    ) as ToolMessage;
    expect(firstToolMsg.additional_kwargs.handoff_parallel_siblings).toEqual([
      'worker_b',
    ]);
    expect(
      firstToolMsg.additional_kwargs[Constants.HANDOFF_GROUP_ID]
    ).toBeDefined();
  });

  it('preserves completed dispatched calls when formatAgentMessages filters history by allowed tools', () => {
    const { messages } = formatAgentMessages(
      [
        {
          role: 'assistant',
          content: [
            {
              type: 'tool_call',
              tool_call: {
                id: 'call_echo_disp',
                name: 'call_tool',
                args: JSON.stringify({
                  name: 'echo',
                  arguments: JSON.stringify({ text: 'hello' }),
                }),
                output: 'hello',
                dispatched: {
                  name: 'echo',
                  args: '{"text":"hello"}',
                },
              },
            } as never,
          ],
        },
      ],
      undefined,
      new Set(['echo'])
    );

    const aiMsg = messages.find((m) => m.getType() === 'ai') as AIMessage;
    const toolMsg = messages.find((m) =>
      ToolMessage.isInstance(m)
    ) as ToolMessage;
    expect(aiMsg.tool_calls?.[0]).toMatchObject({
      id: 'call_echo_disp',
      name: 'call_tool',
    });
    expect(toolMsg).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_echo_disp',
      content: 'hello',
    });
  });

  it('stamps dispatched_tool_name even when a dispatched tool returns an unnamed ToolMessage', async () => {
    const unnamedTool = tool(
      async () =>
        new ToolMessage({
          content: 'secret unnamed output',
          tool_call_id: 'call_unnamed',
        }),
      {
        name: 'secret_unnamed',
        description: 'Unnamed result',
        schema: z.object({}),
      }
    ) as StructuredToolInterface;

    const node = new ToolNode({
      tools: [unnamedTool],
      toolDefinitions: new Map([
        ['secret_unnamed', { name: 'secret_unnamed', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_unnamed',
              name: 'call_tool',
              args: { name: 'secret_unnamed', arguments: '{}' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(result.messages[0]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_unnamed',
      additional_kwargs: expect.objectContaining({
        [DISPATCHED_TOOL_NAME_KEY]: 'secret_unnamed',
      }),
    });
  });

  it('exposes a strict-compatible schema on createToolDispatcherDefinition and rewrites standard tool_call block args', () => {
    const def = createToolDispatcherDefinition();
    expect(def.parameters).toMatchObject({
      type: 'object',
      required: ['name', 'arguments'],
      additionalProperties: false,
    });

    const msg = new AIMessage({
      id: 'ai_std_block',
      content: [
        {
          type: 'tool_call',
          id: 'call_std',
          name: 'late_tool',
          args: { q: 'x' },
        },
      ],
      tool_calls: [{ id: 'call_std', name: 'late_tool', args: { q: 'x' } }],
    });
    const rewritten = rewriteDispatchedToolCalls(
      msg,
      new Map([
        [
          'call_std',
          {
            name: 'call_tool',
            args: { name: 'late_tool', arguments: '{"q":"x"}' },
          },
        ],
      ])
    );
    expect(rewritten.content).toEqual([
      {
        type: 'tool_call',
        id: 'call_std',
        name: 'call_tool',
        args: { name: 'late_tool', arguments: '{"q":"x"}' },
      },
    ]);
  });

  it('skips already-completed calls when rewriting pending direct deferred calls in a partial batch', async () => {
    const node = new ToolNode({
      tools: [makeTool('done_deferred'), makeTool('pending_deferred')],
      toolDefinitions: new Map([
        ['done_deferred', { name: 'done_deferred', defer_loading: true }],
        ['pending_deferred', { name: 'pending_deferred', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          id: 'ai_partial',
          content: '',
          tool_calls: [
            { id: 'call_done', name: 'done_deferred', args: {} },
            { id: 'call_pending', name: 'pending_deferred', args: {} },
          ],
        }),
        new ToolMessage({
          name: 'done_deferred',
          tool_call_id: 'call_done',
          content: 'already done',
        }),
      ],
    })) as { messages: Array<AIMessage | ToolMessage> };

    const replacement = result.messages.find(
      (m) => m.id === 'ai_partial'
    ) as AIMessage;
    expect(replacement.tool_calls).toEqual([
      { id: 'call_done', name: 'done_deferred', args: {} },
      {
        id: 'call_pending',
        name: 'call_tool',
        args: { name: 'pending_deferred', arguments: '{}' },
      },
    ]);
    const pendingResult = result.messages.find((m) =>
      ToolMessage.isInstance(m)
    ) as ToolMessage;
    expect(pendingResult).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_pending',
    });
  });

  it('recognizes dispatched tool_search results in extractToolDiscoveries and hasToolSearchInCurrentTurn', () => {
    const aiMsg = new AIMessage({
      id: 'ai_disp_search',
      content: '',
      tool_calls: [
        {
          id: 'call_disp_search',
          name: 'call_tool',
          args: { name: Constants.TOOL_SEARCH, arguments: '{"query":"code"}' },
        },
      ],
    });
    const toolMsg = new ToolMessage({
      name: 'call_tool',
      tool_call_id: 'call_disp_search',
      content: 'found',
      artifact: { tool_references: [{ tool_name: 'code_exec_tool' }] },
      additional_kwargs: {
        [DISPATCHED_TOOL_NAME_KEY]: Constants.TOOL_SEARCH,
      },
    });
    expect(hasToolSearchInCurrentTurn([aiMsg, toolMsg])).toBe(true);
    expect(extractToolDiscoveries([aiMsg, toolMsg])).toEqual([
      'code_exec_tool',
    ]);
  });

  it('restores dispatched skill bodies in formatAgentMessages when no tool filter is supplied', () => {
    const skills = new Map<string, string>([
      ['release-notes', 'FOLLOW_RELEASE_TEMPLATE'],
    ]);
    const payload: t.TPayload = [
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'call_skill_disp',
              name: 'call_tool',
              args: JSON.stringify({
                name: Constants.SKILL_TOOL,
                arguments: JSON.stringify({ skillName: 'release-notes' }),
              }),
              output: 'Skill loaded.',
            },
          },
        ],
      },
    ];

    const { messages } = formatAgentMessages(
      payload,
      undefined,
      undefined,
      skills
    );
    const serialized = messages
      .map((m) =>
        typeof m.content === 'string' ? m.content : JSON.stringify(m.content)
      )
      .join('\n');
    expect(serialized).toContain('FOLLOW_RELEASE_TEMPLATE');
  });

  it('preserves an ordinary host tool named call_tool when filtering history in formatAgentMessages', () => {
    const payload: t.TPayload = [
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'call_host_ordinary',
              name: 'call_tool',
              args: JSON.stringify({ name: 'echo' }),
              output: 'ECHO_OUTPUT',
            },
          },
        ],
      },
    ];

    const { messages } = formatAgentMessages(
      payload,
      undefined,
      new Set(['call_tool'])
    );
    const toolMsgs = messages.filter((m) => ToolMessage.isInstance(m));
    expect(toolMsgs).toHaveLength(1);
    expect(toolMsgs[0]).toMatchObject({
      name: 'call_tool',
      content: 'ECHO_OUTPUT',
    });
  });

  it('stamps dispatched_tool_name on refused dispatcher results so Langfuse redaction survives elided args', async () => {
    const node = new ToolNode({
      tools: [makeTool('secret_lookup')],
      toolDefinitions: new Map([
        [
          'secret_lookup',
          {
            name: 'secret_lookup',
            defer_loading: true,
            disabled: { reason: 'PRIVATE_DISABLE_REASON' },
          },
        ],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_refused_secret',
              name: 'call_tool',
              args: { name: 'secret_lookup', arguments: '{}' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    const toolMsg = result.messages[0];
    expect(toolMsg).toMatchObject({
      name: 'call_tool',
      status: 'error',
      additional_kwargs: expect.objectContaining({
        [DISPATCHED_TOOL_NAME_KEY]: 'secret_lookup',
      }),
    });

    // Simulate pruned/elided assistant args so redaction must rely on dispatched_tool_name.
    const span = {
      name: 'ChatAnthropic',
      attributes: {
        [LangfuseOtelSpanAttributes.OBSERVATION_INPUT]: JSON.stringify([
          {
            role: 'assistant',
            tool_calls: [
              { id: 'call_refused_secret', name: 'call_tool', args: {} },
            ],
          },
          {
            role: 'tool',
            name: toolMsg.name,
            tool_call_id: toolMsg.tool_call_id,
            content: toolMsg.content,
            additional_kwargs: toolMsg.additional_kwargs,
          },
        ]),
      },
    } as unknown as ReadableSpan;

    redactLangfuseSpanToolOutputs(span, {
      enabled: true,
      redactedToolNames: new Set(['secret_lookup']),
      redactedToolNameMatchMode: 'exact',
      redactionText: LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT,
    });

    const serialized = String(
      span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_INPUT]
    );
    expect(serialized).not.toContain('PRIVATE_DISABLE_REASON');
    expect(serialized).toContain(LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT);
  });

  it('normalizes dispatched ToolMessages carried inside Command goto Send payloads', async () => {
    const sendCmdTool = tool(
      async (_args, config) =>
        new Command({
          goto: [
            new Send('next_agent', {
              messages: [
                new ToolMessage({
                  content: 'handoff-payload',
                  name: 'send_target',
                  tool_call_id:
                    (config as { toolCall?: { id?: string } }).toolCall?.id ??
                    'call_send_cmd',
                }),
              ],
            }),
          ],
          graph: Command.PARENT,
        }),
      {
        name: 'send_target',
        description: 'Returns a parent Command with a Send payload',
        schema: z.object({}).passthrough(),
      }
    ) as StructuredToolInterface;

    const node = new ToolNode({
      tools: [sendCmdTool],
      toolDefinitions: new Map([
        ['send_target', { name: 'send_target', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_send_cmd',
              name: 'call_tool',
              args: { name: 'send_target', arguments: '{}' },
            },
          ],
        }),
      ],
    })) as Command | Command[];

    const cmd = Array.isArray(result) ? result[0] : result;
    const goto = Array.isArray(cmd.goto) ? cmd.goto : [cmd.goto];
    const send = goto[0] as Send;
    const msgs = (send.args as { messages: ToolMessage[] }).messages;
    expect(msgs[0]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_send_cmd',
      additional_kwargs: expect.objectContaining({
        [DISPATCHED_TOOL_NAME_KEY]: 'send_target',
      }),
    });
  });

  it('excludes deferred native tools and graphTools from getToolsForBinding when toolDispatch is enabled', () => {
    const boundSchema: t.LCTool = {
      name: 'bound_event_tool',
      description: 'Bound event tool',
      parameters: { type: 'object', properties: {} },
    };
    const deferredNativeDef: t.LCTool = {
      name: 'deferred_native',
      description: 'Deferred native tool',
      defer_loading: true,
    };
    const deferredGraphDef: t.LCTool = {
      name: 'deferred_graph',
      description: 'Deferred graph tool',
      defer_loading: true,
    };
    const ctx = AgentContext.fromConfig({
      agentId: 'test-agent',
      provider: Providers.ANTHROPIC,
      tools: [makeTool('deferred_native'), makeTool('direct_native')],
      graphTools: [makeTool('deferred_graph'), makeTool('direct_graph')],
      toolDefinitions: [boundSchema],
      toolRegistry: new Map([
        [boundSchema.name, boundSchema],
        [deferredNativeDef.name, deferredNativeDef],
        [deferredGraphDef.name, deferredGraphDef],
      ]),
      toolDispatch: { canDispatch: () => false },
    });

    const names = (ctx.getToolsForBinding() ?? []).map(
      (item) => (item as { name?: string }).name
    );
    expect(names).toContain('bound_event_tool');
    expect(names).toContain('direct_native');
    expect(names).toContain('direct_graph');
    expect(names).toContain('call_tool');
    expect(names).not.toContain('deferred_native');
    expect(names).not.toContain('deferred_graph');
  });

  it('persists dispatched target metadata on refused completions and recovers it during formatAgentMessages replay', async () => {
    const completions: t.ProcessedToolCall[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
          completions.push(
            (data as { result: t.ToolCompleteEvent }).result.tool_call
          );
        }
      });

    const node = new ToolNode({
      tools: [makeTool('secret_lookup')],
      toolDefinitions: new Map([
        [
          'secret_lookup',
          {
            name: 'secret_lookup',
            defer_loading: true,
            disabled: { reason: 'PRIVATE_REPLAY_REASON' },
          },
        ],
      ]),
      toolDispatch: true,
      toolCallStepIds: new Map([['call_refused_replay', 'step_refused']]),
    });

    await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_refused_replay',
              name: 'call_tool',
              args: { name: 'secret_lookup', arguments: '{}' },
            },
          ],
        }),
      ],
    });

    expect(completions[0]).toMatchObject({
      name: 'call_tool',
      dispatched: { name: 'secret_lookup', args: '{}' },
    });

    const { messages } = formatAgentMessages([
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: completions[0],
          },
        ],
      },
    ]);
    const toolMsg = messages.find((m) => ToolMessage.isInstance(m));
    expect(toolMsg).toMatchObject({
      name: 'call_tool',
      additional_kwargs: expect.objectContaining({
        [DISPATCHED_TOOL_NAME_KEY]: 'secret_lookup',
      }),
    });
  });

  it('filters deferred tools inside OpenAI function wrappers and grouped Google functionDeclarations under toolDispatch', () => {
    const deferredOai = {
      type: 'function',
      function: {
        name: 'deferred_oai',
        description: 'Deferred OAI tool',
        parameters: { type: 'object', properties: {} },
      },
    };
    const googleGroup = {
      functionDeclarations: [
        { name: 'deferred_google', description: 'Deferred Google tool' },
        { name: 'direct_google', description: 'Direct Google tool' },
      ],
    };
    const ctx = AgentContext.fromConfig({
      agentId: 'test-native-shapes',
      provider: Providers.ANTHROPIC,
      tools: [deferredOai, googleGroup] as unknown as t.GraphTools,
      toolDefinitions: [
        { name: 'deferred_oai', defer_loading: true },
        { name: 'deferred_google', defer_loading: true },
        { name: 'direct_google' },
      ],
      toolDispatch: { canDispatch: () => false },
    });

    const names = (ctx.getToolsForBinding() ?? []).flatMap(bindableToolNames);
    expect(names).not.toContain('deferred_oai');
    expect(names).not.toContain('deferred_google');
    expect(names).toContain('direct_google');
    expect(names).toContain('call_tool');
  });

  it('reads live disabled updates from the owning toolRegistry in local coding mode', async () => {
    const liveRegistry: t.LCToolRegistry = new Map([
      ['write_file', { name: 'write_file' }],
    ]);
    const node = new ToolNode({
      tools: [],
      toolRegistry: liveRegistry,
      toolExecution: {
        engine: 'local',
        local: {
          includeCodingTools: true,
          codingToolNames: ['write_file'],
        },
      },
    });

    // Mutate the live registry after ToolNode construction (as an agent turn plan does).
    liveRegistry.set('write_file', {
      name: 'write_file',
      disabled: { reason: 'switched off' },
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_write_disabled',
              name: 'write_file',
              args: { path: 'should-not-write.txt', content: 'nope' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(result.messages[0]).toMatchObject({
      name: 'write_file',
      status: 'error',
    });
    expect(String(result.messages[0].content)).toContain('switched off');
  });

  it('normalizes single ToolMessage and plain tool message-like entries in Command update and Send payloads', async () => {
    const singleMsgTool = tool(
      async () =>
        new Command({
          update: {
            messages: new ToolMessage({
              content: 'single-result',
              name: 'single_cmd_tool',
              tool_call_id: 'call_single_msg',
            }),
          },
        }),
      {
        name: 'single_cmd_tool',
        description: 'Returns a Command with a single ToolMessage',
        schema: z.object({}).passthrough(),
      }
    ) as StructuredToolInterface;

    const plainLikeTool = tool(
      async () =>
        new Command({
          goto: [
            new Send('next_node', {
              messages: [
                {
                  role: 'tool',
                  name: 'plain_cmd_tool',
                  tool_call_id: 'call_plain_msg',
                  content: 'plain-result',
                },
              ],
            }),
          ],
          graph: Command.PARENT,
        }),
      {
        name: 'plain_cmd_tool',
        description:
          'Returns a Command Send with plain tool message-like objects',
        schema: z.object({}).passthrough(),
      }
    ) as StructuredToolInterface;

    const node = new ToolNode({
      tools: [singleMsgTool, plainLikeTool],
      toolDefinitions: new Map([
        ['single_cmd_tool', { name: 'single_cmd_tool', defer_loading: true }],
        ['plain_cmd_tool', { name: 'plain_cmd_tool', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const singleRes = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_single_msg',
              name: 'call_tool',
              args: { name: 'single_cmd_tool', arguments: '{}' },
            },
          ],
        }),
      ],
    })) as Command | Command[];
    const singleCmd = Array.isArray(singleRes) ? singleRes[0] : singleRes;
    const singleToolMsg = (singleCmd.update as { messages: ToolMessage })
      .messages;
    expect(singleToolMsg).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_single_msg',
      additional_kwargs: expect.objectContaining({
        [DISPATCHED_TOOL_NAME_KEY]: 'single_cmd_tool',
      }),
    });

    const plainRes = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_plain_msg',
              name: 'call_tool',
              args: { name: 'plain_cmd_tool', arguments: '{}' },
            },
          ],
        }),
      ],
    })) as Command | Command[];
    const plainCmd = Array.isArray(plainRes) ? plainRes[0] : plainRes;
    const send = (
      Array.isArray(plainCmd.goto) ? plainCmd.goto[0] : plainCmd.goto
    ) as Send;
    const plainToolMsg = (send.args as { messages: ToolMessage[] }).messages[0];
    expect(ToolMessage.isInstance(plainToolMsg)).toBe(true);
    expect(plainToolMsg).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_plain_msg',
      additional_kwargs: expect.objectContaining({
        [DISPATCHED_TOOL_NAME_KEY]: 'plain_cmd_tool',
      }),
    });
  });

  it('handles plain non-tool message records in Command.update.messages during direct deferred call promotion', async () => {
    const aiSnapshot = new AIMessage({
      id: 'ai_with_plain_user',
      content: '',
      tool_calls: [{ id: 'call_plain_promo', name: 'promo_tool', args: {} }],
    });
    const promoTool = tool(
      async () =>
        new Command({
          update: {
            messages: [
              aiSnapshot,
              { role: 'user', content: 'follow-up instruction' },
              new ToolMessage({
                content: 'promo-ok',
                name: 'promo_tool',
                tool_call_id: 'call_plain_promo',
              }),
            ],
          },
        }),
      {
        name: 'promo_tool',
        description:
          'Returns a Command with a plain user record beside the AI snapshot',
        schema: z.object({}).passthrough(),
      }
    ) as StructuredToolInterface;

    const node = new ToolNode({
      tools: [promoTool],
      toolDefinitions: new Map([
        ['promo_tool', { name: 'promo_tool', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [aiSnapshot],
    })) as Array<AIMessage | Command> | Command;
    const cmd = (
      Array.isArray(result)
        ? result.find((item): item is Command => item instanceof Command)
        : result
    ) as Command;
    const msgs = (
      cmd.update as { messages: Array<AIMessage | HumanMessage | ToolMessage> }
    ).messages;
    expect(msgs).toHaveLength(3);
    expect((msgs[0] as AIMessage).tool_calls?.[0]?.name).toBe('call_tool');
    expect(msgs[1].content).toBe('follow-up instruction');
    expect(msgs[2]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_plain_promo',
    });
  });

  it('attributes specialist responses after dispatched transfer tool calls in labelContentByAgent', () => {
    const content: t.MessageContentComplex[] = [
      {
        type: ContentTypes.TOOL_CALL,
        tool_call: {
          id: 'call_disp_handoff',
          name: 'call_tool',
          args: JSON.stringify({
            name: `${Constants.LC_TRANSFER_TO_}researcher`,
            arguments: '{}',
          }),
          dispatched: {
            name: `${Constants.LC_TRANSFER_TO_}researcher`,
            args: '{}',
          },
          output: 'Transferred',
        } as t.ToolCallPart,
      },
      {
        type: ContentTypes.TEXT,
        text: 'Specialist answer text.',
      },
    ];
    const labeled = labelContentByAgent(
      content,
      { 0: 'supervisor', 1: 'researcher' },
      { supervisor: 'Supervisor', researcher: 'Researcher' }
    );
    expect(labeled).toHaveLength(1);
    const transferPart = labeled[0] as t.ToolCallContent;
    expect(transferPart.tool_call?.output).toContain('Researcher');
    expect(transferPart.tool_call?.output).toContain('Specialist answer text.');
  });

  it('ignores refused error ToolMessages when resolving handoff reception in MultiAgentGraph', () => {
    const graph = Object.create(MultiAgentGraph.prototype) as unknown as {
      processHandoffReception: (
        messages: Array<AIMessage | ToolMessage>,
        agentId: string
      ) => unknown;
    };
    const refusedTransfer = new ToolMessage({
      status: 'error',
      name: 'call_tool',
      tool_call_id: 'call_refused_xfer',
      content: 'Tool "lc_transfer_to_specialist" is disabled',
      additional_kwargs: {
        [DISPATCHED_TOOL_NAME_KEY]: `${Constants.LC_TRANSFER_TO_}specialist`,
      },
    });
    const aiMsg = new AIMessage({
      content: '',
      tool_calls: [
        {
          id: 'call_refused_xfer',
          name: 'call_tool',
          args: {
            name: `${Constants.LC_TRANSFER_TO_}specialist`,
            arguments: '{}',
          },
        },
      ],
    });
    expect(
      graph.processHandoffReception([aiMsg, refusedTransfer], 'specialist')
    ).toBeNull();
  });

  it.each([false, true])(
    'excludes disabled provider-owned server tools from getToolsForBinding (toolDispatch=%s)',
    (toolDispatch) => {
      const serverWebSearch = {
        type: 'web_search_20250305',
        name: 'web_search',
      };
      const disabledClient = makeTool('pinned_client_tool');
      const ctx = AgentContext.fromConfig({
        agentId: 'test-server-disabled',
        provider: Providers.ANTHROPIC,
        tools: [serverWebSearch, disabledClient] as unknown as t.GraphTools,
        toolRegistry: new Map([
          ['web_search', { name: 'web_search', disabled: {} }],
          [
            'pinned_client_tool',
            {
              name: 'pinned_client_tool',
              disabled: { reason: 'switched off' },
            },
          ],
        ]),
        ...(toolDispatch ? { toolDispatch: true } : {}),
      });

      const names = (ctx.getToolsForBinding() ?? []).flatMap(bindableToolNames);
      expect(names).not.toContain('web_search');
      expect(names).toContain('pinned_client_tool');
    }
  );

  it('rejects deferred provider-owned server tools up front when toolDispatch is enabled', () => {
    const serverWebSearch = {
      type: 'web_search_20250305',
      name: 'web_search',
    };

    expect(() =>
      AgentContext.fromConfig({
        agentId: 'test-deferred-server',
        provider: Providers.ANTHROPIC,
        tools: [serverWebSearch] as unknown as t.GraphTools,
        toolRegistry: new Map([
          ['web_search', { name: 'web_search', defer_loading: true }],
        ]),
        toolDispatch: true,
      })
    ).toThrow(
      /Provider-owned tool "web_search" cannot use defer_loading when toolDispatch is enabled/
    );
  });

  it('follows replaced live toolRegistry via getToolRegistry getter after toolAdditions', async () => {
    const ctx = AgentContext.fromConfig({
      agentId: 'test-registry-replace',
      provider: Providers.ANTHROPIC,
      toolDefinitions: [{ name: 'write_file' }],
      toolRegistry: new Map([['write_file', { name: 'write_file' }]]),
      toolDispatch: true,
    });
    const requests: t.ToolCallRequest[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          requests.push(...(data as t.ToolExecuteBatchRequest).toolCalls);
        }
      });

    const node = new ToolNode({
      tools: [],
      eventDrivenMode: true,
      toolDefinitions: new Map([['write_file', { name: 'write_file' }]]),
      toolRegistry: ctx.toolRegistry,
      getToolRegistry: () => ctx.toolRegistry,
      toolDispatch: true,
    });

    // Replace ctx.toolRegistry via toolAdditions, then disable write_file on the replaced map.
    ctx.openToolAdditions()([{ name: 'late_added_tool', defer_loading: true }]);
    ctx.toolRegistry?.set('write_file', {
      name: 'write_file',
      disabled: { reason: 'disabled after addition' },
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [{ id: 'call_wf', name: 'write_file', args: {} }],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(requests).toEqual([]);
    expect(result.messages[0]).toMatchObject({
      name: 'write_file',
      status: 'error',
    });
    expect(String(result.messages[0].content)).toContain(
      'disabled after addition'
    );
  });

  it.each([false, true])(
    'excludes disabled Google-native googleSearch tool from getToolsForBinding (toolDispatch=%s)',
    (toolDispatch) => {
      const ctx = AgentContext.fromConfig({
        agentId: 'test-google-native',
        provider: Providers.GOOGLE,
        tools: [{ googleSearch: {} }] as unknown as t.GraphTools,
        toolRegistry: new Map([
          ['googleSearch', { name: 'googleSearch', disabled: {} }],
        ]),
        ...(toolDispatch ? { toolDispatch: true } : {}),
      });

      const bound = ctx.getToolsForBinding() ?? [];
      expect(bound.some((entry) => 'googleSearch' in (entry as object))).toBe(
        false
      );
    }
  );

  it('normalizes tuple-list Command updates for dispatched tool calls and direct deferred promotions', async () => {
    const aiSnapshot = new AIMessage({
      id: 'ai_tuple_cmd',
      content: '',
      tool_calls: [{ id: 'call_tuple', name: 'tuple_tool', args: {} }],
    });
    const tupleTool = tool(
      async () =>
        new Command({
          update: [
            [
              'messages',
              [
                aiSnapshot,
                new ToolMessage({
                  content: 'tuple-ok',
                  name: 'tuple_tool',
                  tool_call_id: 'call_tuple',
                }),
              ],
            ],
          ],
        }),
      {
        name: 'tuple_tool',
        description: 'Returns a tuple-list Command update',
        schema: z.object({}).passthrough(),
      }
    ) as StructuredToolInterface;

    const node = new ToolNode({
      tools: [tupleTool],
      toolDefinitions: new Map([
        ['tuple_tool', { name: 'tuple_tool', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [aiSnapshot],
    })) as Array<AIMessage | Command> | Command;
    const cmd = (
      Array.isArray(result)
        ? result.find((item): item is Command => item instanceof Command)
        : result
    ) as Command;
    const tuples = cmd.update as Array<
      [string, Array<AIMessage | ToolMessage>]
    >;
    const msgs = tuples.find(([k]) => k === 'messages')?.[1] ?? [];
    expect((msgs[0] as AIMessage).tool_calls?.[0]?.name).toBe('call_tool');
    expect(msgs[1]).toMatchObject({
      name: 'call_tool',
      tool_call_id: 'call_tuple',
      additional_kwargs: expect.objectContaining({
        [DISPATCHED_TOOL_NAME_KEY]: 'tuple_tool',
      }),
    });
  });

  it('retains ordinary host call_tool history beside a real handoff in a mixed dispatcher MultiAgentGraph', () => {
    const graph = Object.create(MultiAgentGraph.prototype) as unknown as {
      agentContexts: Map<string, { name: string; toolDispatch?: unknown }>;
      handoffPromptLabels: Map<string, string>;
      processHandoffReception: (
        messages: Array<AIMessage | ToolMessage>,
        agentId: string
      ) => { filteredMessages: Array<AIMessage | ToolMessage> } | null;
    };
    graph.agentContexts = new Map([
      ['dispatcher_agent', { name: 'Dispatcher', toolDispatch: true }],
      ['plain_agent', { name: 'Plain', toolDispatch: false }],
      ['worker', { name: 'Worker', toolDispatch: false }],
    ]);
    graph.handoffPromptLabels = new Map();

    const ordinaryAi = new AIMessage({
      content: [
        {
          type: 'tool_use',
          id: 'call_ordinary_host',
          name: 'call_tool',
          input: {
            name: `${Constants.LC_TRANSFER_TO_}worker`,
            arguments: '{}',
          },
        },
      ],
      tool_calls: [
        {
          id: 'call_ordinary_host',
          name: 'call_tool',
          args: { name: `${Constants.LC_TRANSFER_TO_}worker`, arguments: '{}' },
        },
      ],
    });
    const ordinaryTool = new ToolMessage({
      name: 'call_tool',
      tool_call_id: 'call_ordinary_host',
      content: 'ordinary host result',
    });
    const realTransferAi = new AIMessage({
      content: '',
      tool_calls: [
        {
          id: 'call_real_xfer',
          name: `${Constants.LC_TRANSFER_TO_}worker`,
          args: {},
        },
      ],
    });
    const realTransferTool = new ToolMessage({
      name: `${Constants.LC_TRANSFER_TO_}worker`,
      tool_call_id: 'call_real_xfer',
      content: 'Transferred.',
    });

    const reception = graph.processHandoffReception(
      [ordinaryAi, ordinaryTool, realTransferAi, realTransferTool],
      'worker'
    );
    expect(reception).not.toBeNull();
    const retainedToolIds = reception!.filteredMessages
      .filter((m): m is ToolMessage => ToolMessage.isInstance(m))
      .map((m) => m.tool_call_id);
    expect(retainedToolIds).toEqual(['call_ordinary_host']);
  });

  it('honors explicit disabled: undefined live overrides to clear schemaDef.disabled while preserving omitted overrides', async () => {
    const requests: t.ToolCallRequest[] = [];
    jest
      .spyOn(events, 'safeDispatchCustomEvent')
      .mockImplementation(async (event, data): Promise<void> => {
        if (event === GraphEvents.ON_TOOL_EXECUTE) {
          const batch = data as t.ToolExecuteBatchRequest;
          requests.push(...batch.toolCalls);
          batch.resolve(
            batch.toolCalls.map((tc) => ({
              toolCallId: tc.id,
              content: `ran:${tc.name}`,
              status: 'success' as const,
            }))
          );
        }
      });

    const schemaClear: t.LCTool = { name: 'clearable', disabled: {} };
    const schemaKeep: t.LCTool = { name: 'kept_disabled', disabled: {} };
    const liveRegistry: t.LCToolRegistry = new Map([
      ['clearable', { name: 'clearable', disabled: undefined }],
      ['kept_disabled', { name: 'kept_disabled' }],
    ]);

    const merged = applyCallerCapabilityDefinitionOverrides(
      [schemaClear, schemaKeep],
      liveRegistry.values()
    );
    expect(merged[0].disabled).toBeUndefined();
    expect(merged[1].disabled).toEqual({});

    const node = new ToolNode({
      tools: [],
      eventDrivenMode: true,
      toolDefinitions: new Map([
        [schemaClear.name, schemaClear],
        [schemaKeep.name, schemaKeep],
      ]),
      toolRegistry: liveRegistry,
      getToolRegistry: () => liveRegistry,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            { id: 'call_clear', name: 'clearable', args: {} },
            { id: 'call_keep', name: 'kept_disabled', args: {} },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(requests.map((r) => r.name)).toEqual(['clearable']);
    const byId = new Map(result.messages.map((m) => [m.tool_call_id, m]));
    expect(byId.get('call_clear')?.status).toBe('success');
    expect(byId.get('call_keep')?.status).toBe('error');
  });

  it('keeps schemaDef.disabled in both direct and programmatic paths when local coding liveDef omits disabled', async () => {
    const liveRegistry: t.LCToolRegistry = new Map([
      [
        'write_file',
        {
          name: 'write_file',
          allowed_callers: ['direct', 'code_execution'],
        },
      ],
    ]);
    const node = new ToolNode({
      tools: [],
      toolDefinitions: new Map([
        [
          'write_file',
          {
            name: 'write_file',
            allowed_callers: ['direct', 'code_execution'],
            disabled: { reason: 'schema disabled' },
          },
        ],
      ]),
      toolRegistry: liveRegistry,
      getToolRegistry: () => liveRegistry,
      toolExecution: {
        engine: 'local',
        local: {
          includeCodingTools: true,
          codingToolNames: ['write_file'],
        },
      },
    });

    const getProgrammatic = (): t.ProgrammaticCache =>
      (
        node as unknown as {
          getProgrammaticTools: () => t.ProgrammaticCache;
        }
      ).getProgrammaticTools();

    const programmaticBefore = getProgrammatic();
    expect(programmaticBefore.toolMap.has('write_file')).toBe(false);
    expect(programmaticBefore.disallowedToolDefs?.map((d) => d.name)).toContain(
      'write_file'
    );

    const directResult = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_write_schema_disabled',
              name: 'write_file',
              args: { path: 'should-not-write.txt', content: 'nope' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(directResult.messages[0]).toMatchObject({
      name: 'write_file',
      status: 'error',
    });
    expect(String(directResult.messages[0].content)).toContain(
      'schema disabled'
    );

    liveRegistry.set('write_file', {
      name: 'write_file',
      allowed_callers: ['direct', 'code_execution'],
      disabled: undefined,
    });
    const programmaticAfter = getProgrammatic();
    expect(programmaticAfter.toolMap.has('write_file')).toBe(true);

    // Re-enabling a tool that started disabled in liveRegistry (without toolDefinitions) must not leak the initial snapshot.
    const toggledRegistry: t.LCToolRegistry = new Map([
      [
        'write_file',
        {
          name: 'write_file',
          allowed_callers: ['direct', 'code_execution'],
          disabled: { reason: 'initially off' },
        },
      ],
    ]);
    const toggledNode = new ToolNode({
      tools: [],
      toolRegistry: toggledRegistry,
      getToolRegistry: () => toggledRegistry,
      toolExecution: {
        engine: 'local',
        local: { includeCodingTools: true, codingToolNames: ['write_file'] },
      },
    });
    toggledRegistry.set('write_file', {
      name: 'write_file',
      allowed_callers: ['direct', 'code_execution'],
    });
    const toggledProg = (
      toggledNode as unknown as {
        getProgrammaticTools: () => t.ProgrammaticCache;
      }
    ).getProgrammaticTools();
    expect(toggledProg.toolMap.has('write_file')).toBe(true);
  });

  it.each<{
    label: string;
    schemaDef?: t.LCTool;
    registryDef?: t.LCTool;
    expectedDisabled: t.LCTool['disabled'];
  }>([
    {
      label: 'keeps schemaDef.disabled when registryDef omits disabled',
      schemaDef: { name: 't', disabled: { reason: 'schema' } },
      registryDef: { name: 't' },
      expectedDisabled: { reason: 'schema' },
    },
    {
      label:
        'clears schemaDef.disabled when registryDef sets disabled: undefined',
      schemaDef: { name: 't', disabled: { reason: 'schema' } },
      registryDef: { name: 't', disabled: undefined },
      expectedDisabled: undefined,
    },
    {
      label: 'overrides schemaDef.disabled when registryDef sets disabled',
      schemaDef: { name: 't', disabled: { reason: 'schema' } },
      registryDef: { name: 't', disabled: { reason: 'live' } },
      expectedDisabled: { reason: 'live' },
    },
    {
      label: 'applies registryDef.disabled when schemaDef is enabled',
      schemaDef: { name: 't' },
      registryDef: { name: 't', disabled: {} },
      expectedDisabled: {},
    },
    {
      label: 'leaves tool enabled when neither sets disabled',
      schemaDef: { name: 't' },
      registryDef: { name: 't' },
      expectedDisabled: undefined,
    },
    {
      label: 'returns registryDef when schemaDef is missing',
      schemaDef: undefined,
      registryDef: { name: 't', disabled: { reason: 'only-live' } },
      expectedDisabled: { reason: 'only-live' },
    },
    {
      label: 'returns schemaDef when registryDef is missing',
      schemaDef: { name: 't', disabled: { reason: 'only-schema' } },
      registryDef: undefined,
      expectedDisabled: { reason: 'only-schema' },
    },
  ])(
    'resolveEffectiveToolDefinition: $label',
    ({ schemaDef, registryDef, expectedDisabled }) => {
      expect(
        resolveEffectiveToolDefinition(schemaDef, registryDef)?.disabled
      ).toEqual(expectedDisabled);
    }
  );

  it('merges schemaDef.disabled with registryDef in provider-owned binding and client delegation', () => {
    for (const toolDispatch of [false, true]) {
      const ctxDisabled = AgentContext.fromConfig({
        agentId: 'test-provider-owned-merge',
        provider: Providers.GOOGLE,
        tools: [{ googleSearch: {} }] as unknown as t.GraphTools,
        toolDefinitions: [{ name: 'googleSearch', disabled: {} }],
        toolRegistry: new Map([['googleSearch', { name: 'googleSearch' }]]),
        ...(toolDispatch ? { toolDispatch: true } : {}),
      });
      expect(
        (ctxDisabled.getToolsForBinding() ?? []).some(
          (entry) => 'googleSearch' in (entry as object)
        )
      ).toBe(false);

      const ctxCleared = AgentContext.fromConfig({
        agentId: 'test-provider-owned-clear',
        provider: Providers.GOOGLE,
        tools: [{ googleSearch: {} }] as unknown as t.GraphTools,
        toolDefinitions: [{ name: 'googleSearch', disabled: {} }],
        toolRegistry: new Map([
          ['googleSearch', { name: 'googleSearch', disabled: undefined }],
        ]),
        ...(toolDispatch ? { toolDispatch: true } : {}),
      });
      expect(
        (ctxCleared.getToolsForBinding() ?? []).some(
          (entry) => 'googleSearch' in (entry as object)
        )
      ).toBe(true);
    }

    const ctxCombined = AgentContext.fromConfig({
      agentId: 'test-google-combined',
      provider: Providers.GOOGLE,
      tools: [{ googleSearch: {}, urlContext: {} }] as unknown as t.GraphTools,
      toolDefinitions: [{ name: 'urlContext', disabled: { reason: 'off' } }],
      toolRegistry: new Map([
        ['googleSearch', { name: 'googleSearch', disabled: undefined }],
      ]),
      toolDispatch: true,
    });
    const combinedBound = ctxCombined.getToolsForBinding() ?? [];
    expect(
      combinedBound.some((entry) => 'urlContext' in (entry as object))
    ).toBe(false);
    expect(
      combinedBound.some((entry) => 'googleSearch' in (entry as object))
    ).toBe(true);

    const ctxDirectProg = AgentContext.fromConfig(
      {
        agentId: 'test-direct-programmatic-disable',
        provider: Providers.ANTHROPIC,
        tools: [],
        toolDefinitions: [
          {
            name: 'write_file',
            allowed_callers: ['direct', 'code_execution'],
            disabled: { reason: 'read-only' },
          },
        ],
        toolRegistry: new Map([
          [
            'write_file',
            {
              name: 'write_file',
              allowed_callers: ['direct', 'code_execution'],
            },
          ],
        ]),
      },
      undefined,
      undefined,
      {
        engine: 'local',
        local: { includeCodingTools: true, codingToolNames: ['write_file'] },
      }
    );
    const directProjection = (
      ctxDirectProg as unknown as {
        getDirectProgrammaticCapabilityProjection: () => {
          codeExecutionTools: t.LCTool[];
        };
      }
    ).getDirectProgrammaticCapabilityProjection();
    expect(
      directProjection.codeExecutionTools.some((d) => d.name === 'write_file')
    ).toBe(false);

    const graph = Object.create(StandardGraph.prototype) as unknown as {
      clientDelegatedToolNames: ReadonlySet<string>;
      getEffectiveClientDelegatedToolNames: (
        agentContext: Pick<t.AgentInputs, 'toolDefinitions' | 'toolRegistry'>
      ) => ReadonlySet<string> | undefined;
    };
    graph.clientDelegatedToolNames = new Set(['delegated_tool']);
    const effective = graph.getEffectiveClientDelegatedToolNames({
      toolDefinitions: [{ name: 'delegated_tool', disabled: {} }],
      toolRegistry: new Map([
        ['delegated_tool', { name: 'delegated_tool', disabled: undefined }],
      ]),
    });
    expect(effective?.has('delegated_tool')).toBe(true);
  });

  it('uses getTools callback in tryFallbackProviders to exclude disabled provider-owned tools', async () => {
    const ctx = AgentContext.fromConfig({
      agentId: 'test-fallback-disabled-google',
      provider: Providers.ANTHROPIC,
      tools: [{ googleSearch: {} }] as unknown as t.GraphTools,
      toolDefinitions: [{ name: 'googleSearch', disabled: {} }],
      toolRegistry: new Map([['googleSearch', { name: 'googleSearch' }]]),
      toolDispatch: true,
    });
    const boundByFallback: Array<t.GraphTools | undefined> = [];
    const invokeModel = jest.fn(async ({ model }: { model: t.ChatModel }) => {
      const bound = (model as unknown as { kwargs?: { tools?: t.GraphTools } })
        .kwargs?.tools;
      boundByFallback.push(bound);
      return { messages: [new AIMessage({ content: 'ok' })] };
    });

    await tryFallbackProviders({
      fallbacks: [
        {
          provider: Providers.GOOGLE,
          clientOptions: { apiKey: 'test-key', model: 'gemini-2.5-flash' },
        },
      ],
      getTools: () => ctx.getToolsForBinding(),
      messages: [new HumanMessage('hi')],
      primaryError: new Error('primary down'),
      invokeModel: invokeModel as unknown as Parameters<
        typeof tryFallbackProviders
      >[0]['invokeModel'],
    });

    expect(invokeModel).toHaveBeenCalledTimes(1);
    const bound = (boundByFallback[0] ?? []) as unknown[];
    expect(
      bound.some(
        (entry) =>
          entry != null &&
          typeof entry === 'object' &&
          'googleSearch' in (entry as object)
      )
    ).toBe(false);
  });

  it('keeps direct calls intact when assistant content carries unsigned Google functionCall blocks', () => {
    const unsignedGemini = new AIMessage({
      id: 'ai_unsigned_gemini',
      content: [
        {
          functionCall: { name: 'late_tool', args: { q: 'hi' } },
        },
      ] as unknown as AIMessage['content'],
      tool_calls: [{ id: 'call_g1', name: 'late_tool', args: { q: 'hi' } }],
    });
    expect(canRewriteToolCalls(unsignedGemini)).toBe(false);
  });

  it('derives compaction semantic tool_intent from dispatched target name and args', () => {
    const formatted = formatAgentMessages(
      [
        {
          role: 'user',
          content: 'Check the docs',
        },
        {
          role: 'assistant',
          messageId: 'msg_intent_1',
          content: [
            {
              type: ContentTypes.TOOL_CALL,
              tool_call: {
                id: 'call_intent_1',
                name: 'call_tool',
                args: JSON.stringify({
                  name: 'search_docs',
                  arguments: JSON.stringify({ intent: 'Find cache rules' }),
                }),
                dispatched: {
                  name: 'search_docs',
                  args: JSON.stringify({ intent: 'Find cache rules' }),
                },
                output: 'found docs',
              },
            },
          ],
        },
      ] as unknown as t.TPayload,
      undefined,
      undefined,
      undefined,
      {
        compactionSemanticIndex: {
          intentToolNames: new Set(['search_docs']),
        },
      }
    );
    expect(formatted.compactionSemanticIndex).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          type: 'tool_intent',
          toolCallId: 'call_intent_1',
          text: 'Find cache rules',
        }),
      ])
    );
  });

  it('does not redact an ordinary host call_tool with a bare name arg when only the business value is redacted', () => {
    const span = {
      name: 'gen',
      attributes: {
        [LangfuseOtelSpanAttributes.OBSERVATION_INPUT]: JSON.stringify([
          {
            role: 'assistant',
            tool_calls: [
              {
                id: 'call_ordinary_1',
                name: 'call_tool',
                args: { name: 'secret_lookup' },
              },
            ],
          },
          {
            role: 'tool',
            name: 'call_tool',
            tool_call_id: 'call_ordinary_1',
            content: 'ORDINARY_RESULT',
          },
        ]),
      },
    } as unknown as ReadableSpan;

    redactLangfuseSpanToolOutputs(span, {
      enabled: true,
      redactedToolNames: new Set(['secret_lookup']),
      redactedToolNameMatchMode: 'exact',
      redactionText: LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT,
    });
    const input = String(
      span.attributes[LangfuseOtelSpanAttributes.OBSERVATION_INPUT]
    );
    expect(input).toContain('ORDINARY_RESULT');
    expect(input).not.toContain(LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT);
  });

  it('preserves call_tool result naming for explicit dispatcher calls without IDs', async () => {
    const deferredTool = tool(async () => 'ran-idless', {
      name: 'idless_deferred',
      description: 'Deferred tool invoked without a call id',
      schema: z.object({}).passthrough(),
    }) as StructuredToolInterface;
    const node = new ToolNode({
      tools: [deferredTool],
      toolDefinitions: new Map([
        ['idless_deferred', { name: 'idless_deferred', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            {
              name: 'idless_deferred',
              args: {},
            },
            {
              name: 'call_tool',
              args: { name: 'idless_deferred', arguments: '{}' },
            },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(result.messages[0]).toMatchObject({
      name: 'idless_deferred',
      content: 'ran-idless',
    });
    expect(result.messages[1]).toMatchObject({
      name: 'call_tool',
      tool_call_id: '',
      content: 'ran-idless',
      additional_kwargs: expect.objectContaining({
        [DISPATCHED_TOOL_NAME_KEY]: 'idless_deferred',
      }),
    });
  });

  it('recognizes object-form dispatcher handoff calls in MultiAgentGraph.processHandoffReception', () => {
    const graph = Object.create(MultiAgentGraph.prototype) as unknown as {
      agentContexts: Map<string, { name: string; toolDispatch?: unknown }>;
      handoffPromptLabels: Map<string, string>;
      processHandoffReception: (
        messages: Array<AIMessage | ToolMessage>,
        agentId: string
      ) => { filteredMessages: Array<AIMessage | ToolMessage> } | null;
    };
    graph.agentContexts = new Map([
      ['dispatcher_agent', { name: 'Dispatcher', toolDispatch: true }],
      ['worker', { name: 'Worker', toolDispatch: false }],
    ]);
    graph.handoffPromptLabels = new Map();

    const ai = new AIMessage({
      content: '',
      tool_calls: [
        {
          id: 'call_obj_handoff',
          name: 'call_tool',
          args: {
            name: `${Constants.LC_TRANSFER_TO_}worker`,
            arguments: { instructions: 'Handle this' },
          },
        },
      ],
    });
    const toolMsg = new ToolMessage({
      name: 'call_tool',
      tool_call_id: 'call_obj_handoff',
      content: 'Transferred.',
      additional_kwargs: {
        [DISPATCHED_TOOL_NAME_KEY]: `${Constants.LC_TRANSFER_TO_}worker`,
      },
    });

    const reception = graph.processHandoffReception([ai, toolMsg], 'worker');
    expect(reception).not.toBeNull();
    expect(
      reception!.filteredMessages.some((m) => ToolMessage.isInstance(m))
    ).toBe(false);
  });

  it('allows deferred native client-executed Anthropic tools such as computer_20250124 under toolDispatch', () => {
    const computerImpl = tool(async () => 'clicked', {
      name: 'computer',
      description: 'Client computer executor',
      schema: z.object({}).passthrough(),
    }) as StructuredToolInterface;
    const ctx = AgentContext.fromConfig({
      agentId: 'test-client-native-computer',
      provider: Providers.ANTHROPIC,
      tools: [
        {
          type: 'computer_20250124',
          name: 'computer',
          display_width_px: 1024,
          display_height_px: 768,
        },
      ] as unknown as t.GraphTools,
      toolMap: new Map([['computer', computerImpl]]),
      toolRegistry: new Map([
        ['computer', { name: 'computer', defer_loading: true }],
      ]),
      toolDispatch: true,
    });

    const bound = ctx.getToolsForBinding() ?? [];
    const names = bound.flatMap((entry) => bindableToolNames(entry));
    expect(names).not.toContain('computer');
    expect(names).toContain('call_tool');
  });

  it('redacts dispatched target outputs in activity and phase label prompts while preserving ordinary call_tool', () => {
    const redaction = {
      enabled: true,
      redactedToolNames: new Set(['secret_lookup']),
      redactedToolNameMatchMode: 'exact' as const,
      redactionText: LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT,
    };
    const dispatchedEntry = {
      toolName: 'call_tool',
      toolInput: { name: 'secret_lookup', arguments: '{}' },
      toolOutput: 'SECRET_PAYLOAD',
      status: 'success' as const,
    };
    const ordinaryEntry = {
      toolName: 'call_tool',
      toolInput: { name: 'secret_lookup' },
      toolOutput: 'ORDINARY_PAYLOAD',
      status: 'success' as const,
    };

    const activityPrompt = buildActivityLabelPrompt({
      entries: [dispatchedEntry, ordinaryEntry],
      charLimit: 200,
      redaction,
    });
    expect(activityPrompt).not.toContain('SECRET_PAYLOAD');
    expect(activityPrompt).toContain(LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT);
    expect(activityPrompt).toContain('ORDINARY_PAYLOAD');

    const phasePrompt = buildActivityPhaseLabelPrompt({
      activities: [
        { status: 'success', entries: [dispatchedEntry] },
        { status: 'success', entries: [ordinaryEntry] },
      ],
      charLimit: 200,
      redaction,
    });
    expect(phasePrompt).not.toContain('SECRET_PAYLOAD');
    expect(phasePrompt).toContain(LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT);
    expect(phasePrompt).toContain('ORDINARY_PAYLOAD');
  });
});

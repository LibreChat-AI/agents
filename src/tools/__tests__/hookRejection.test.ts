import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { AIMessage } from '@langchain/core/messages';
import { describe, it, expect, jest, afterEach } from '@jest/globals';
import {
  START,
  Command,
  StateGraph,
  MemorySaver,
  isInterrupted,
  MessagesAnnotation,
} from '@langchain/langgraph';
import type { PreToolUseHookOutput } from '@/hooks';
import type * as t from '@/types';
import * as events from '@/utils/events';
import { HookRegistry } from '@/hooks';
import { ToolNode } from '../ToolNode';

const call = { id: 'call_1', name: 'write_file', args: { command: 'write' } };

function createGraph(
  hooks: HookRegistry,
  execute: () => Promise<string>,
  eventDrivenMode: boolean
) {
  const writeTool = tool(execute, {
    name: 'write_file',
    description: 'Writes files',
    schema: z.object({ command: z.string() }),
  });
  const node = new ToolNode({
    tools: [writeTool],
    eventDrivenMode,
    agentId: 'agent-x',
    toolCallStepIds: new Map([['call_1', 'step_1']]),
    hookRegistry: hooks,
    humanInTheLoop: { enabled: true },
  });
  return new StateGraph(MessagesAnnotation)
    .addNode('agent', () => ({
      messages: [new AIMessage({ content: '', tool_calls: [call] })],
    }))
    .addNode('tools', node)
    .addEdge(START, 'agent')
    .addEdge('agent', 'tools')
    .compile({ checkpointer: new MemorySaver() });
}

/** Counts tool runs: the body of a direct tool, or the host dispatch of an event tool. */
function createExecution(eventDrivenMode: boolean): {
  execute: () => Promise<string>;
  count: () => number;
} {
  const execute = jest.fn(async () => 'written');
  let dispatched = 0;
  jest
    .spyOn(events, 'safeDispatchCustomEvent')
    .mockImplementation(async (event, data) => {
      if (event !== 'on_tool_execute') {
        return;
      }
      dispatched += 1;
      (data as t.ToolExecuteBatchRequest).resolve([
        { toolCallId: 'call_1', content: 'written', status: 'success' },
      ]);
    });
  return {
    execute,
    count: () => (eventDrivenMode ? dispatched : execute.mock.calls.length),
  };
}

describe('ToolNode HITL — a foreground hook that gives no answer', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it.each([
    ['direct', false],
    ['event', true],
  ])(
    'asks before a %s tool when hook evaluation rejects, then runs it once approved',
    async (mode, eventDrivenMode) => {
      const hooks = new HookRegistry();
      /** `AbortSignal.timeout` refuses a fractional delay, so `executeHooks` itself rejects. */
      hooks.register('PreToolUse', {
        timeout: 150.5,
        hooks: [async () => ({ decision: 'deny', reason: 'never reached' })],
      });
      const { execute, count } = createExecution(eventDrivenMode);
      const graph = createGraph(hooks, execute, eventDrivenMode);
      const config = { configurable: { thread_id: `rejection-${mode}` } };

      const result = await graph.invoke({ messages: [] }, config);
      expect(isInterrupted<t.HumanInterruptPayload>(result)).toBe(true);
      expect(count()).toBe(0);

      await graph.invoke(
        new Command({ resume: [{ type: 'approve' }] }),
        config
      );
      expect(count()).toBe(1);
    }
  );

  it('asks before a direct tool when a hook times out', async () => {
    const hooks = new HookRegistry();
    hooks.register('PreToolUse', {
      internal: true,
      timeout: 20,
      hooks: [
        (): Promise<PreToolUseHookOutput> => new Promise(() => undefined),
      ],
    });
    const { execute, count } = createExecution(false);
    const graph = createGraph(hooks, execute, false);

    const result = await graph.invoke(
      { messages: [] },
      { configurable: { thread_id: 'timeout' } }
    );
    expect(isInterrupted<t.HumanInterruptPayload>(result)).toBe(true);
    expect(count()).toBe(0);
  });
});

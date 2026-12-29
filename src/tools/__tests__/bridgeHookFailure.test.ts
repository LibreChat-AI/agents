import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { AIMessage } from '@langchain/core/messages';
import { describe, it, expect } from '@jest/globals';
import type { RunnableConfig } from '@langchain/core/runnables';
import type { HookCallback } from '@/hooks';
import type * as t from '@/types';
import { applyPreToolUseHooksForBridge } from '../ProgrammaticToolApproval';
import { executeTools } from '../ProgrammaticToolCalling';
import { HookRegistry } from '@/hooks';
import { ToolNode } from '../ToolNode';
import { Constants } from '@/common';

/** Gates one inner `write_file` call with the hook context ToolNode hands a programmatic tool. */
async function gateInnerCall(
  matcher: { hook: HookCallback<'PreToolUse'>; timeout?: number },
  humanInTheLoop?: t.HumanInTheLoopConfig
): Promise<{ denyReason?: string }> {
  const hooks = new HookRegistry();
  hooks.register('PreToolUse', {
    pattern: '^write_file$',
    timeout: matcher.timeout,
    internal: true,
    hooks: [matcher.hook],
  });
  let context: t.ProgrammaticHookContext | undefined;
  const programmatic = tool(
    async (_input, config: RunnableConfig) => {
      context = (
        config as { toolCall?: { hookContext?: t.ProgrammaticHookContext } }
      ).toolCall?.hookContext;
      return 'done';
    },
    {
      name: Constants.PROGRAMMATIC_TOOL_CALLING,
      description: 'Runs code that calls tools',
      schema: z.object({}),
    }
  );
  const node = new ToolNode({
    tools: [programmatic],
    hookRegistry: hooks,
    humanInTheLoop,
  });
  await node.invoke({
    messages: [
      new AIMessage({
        content: '',
        tool_calls: [
          { id: 'call_1', name: Constants.PROGRAMMATIC_TOOL_CALLING, args: {} },
        ],
      }),
    ],
  });
  if (context == null) {
    throw new Error('expected ToolNode to pass a hook context');
  }
  return applyPreToolUseHooksForBridge(context, 'write_file', 'inner_1', {});
}

const throwing: HookCallback<'PreToolUse'> = async () => {
  throw new Error('classifier down');
};

describe('programmatic inner tool calls — foreground hook failure', () => {
  it.each([
    ['throws', { hook: throwing }],
    [
      'times out',
      { hook: () => new Promise<never>(() => undefined), timeout: 20 },
    ],
    ['cannot be evaluated', { hook: async () => ({}), timeout: 150.5 }],
  ] as const)(
    'denies the inner call when a hook %s',
    async (_name, matcher) => {
      const gate = await gateInnerCall(matcher, { enabled: true });
      expect(gate.denyReason).toContain(
        'Approval policy could not be evaluated'
      );
      expect(gate.denyReason).toContain('write_file');
      expect(gate.denyReason).not.toContain('classifier down');
      expect(gate.denyReason).not.toContain('background');
    }
  );

  it('still runs the inner call when the host has not turned approval on', async () => {
    const gate = await gateInnerCall({ hook: throwing });
    expect(gate.denyReason).toBeUndefined();
  });
});

describe('programmatic inner tool calls — refusals reported to the host', () => {
  const run = async (
    hook: HookCallback<'PreToolUse'>,
    onDenied: t.ProgrammaticHookContext['onDenied']
  ): Promise<t.PTCToolResult[]> => {
    const registry = new HookRegistry();
    registry.register('PreToolUse', { hooks: [hook] });
    const write = tool(async () => 'written', {
      name: 'write_file',
      description: 'Writes a file',
      schema: z.object({ path: z.string() }),
    });
    return executeTools(
      [{ id: 'inner_1', name: 'write_file', input: { path: 'a.txt' } }],
      new Map([['write_file', write]]),
      Constants.PROGRAMMATIC_TOOL_CALLING,
      { registry, runId: 'run', onDenied }
    );
  };

  it.each(['deny', 'ask'] as const)(
    'reports a call that a hook answers with %s, once',
    async (decision) => {
      const denied: t.DeniedProgrammaticCall[] = [];
      const [result] = await run(
        async () => ({ decision, reason: 'Not on this server' }),
        (call) => void denied.push(call)
      );
      expect(result).toMatchObject({
        is_error: true,
        error_message: 'Not on this server',
      });
      expect(denied).toEqual([
        {
          id: 'inner_1',
          name: 'write_file',
          input: { path: 'a.txt' },
          reason: 'Not on this server',
        },
      ]);
    }
  );

  it('does not report a call that runs', async () => {
    const denied: t.DeniedProgrammaticCall[] = [];
    const [result] = await run(
      async () => ({ decision: 'allow' }),
      (call) => void denied.push(call)
    );
    expect(result.result).toBe('written');
    expect(denied).toEqual([]);
  });

  it.each([
    [
      'throws',
      (): void => {
        throw new Error('stream closed');
      },
    ],
    [
      'rejects',
      (): Promise<void> => Promise.reject(new Error('stream closed')),
    ],
  ])(
    'keeps the call refused when the host %s while it is told',
    async (_how, onDenied) => {
      const [result] = await run(
        async () => ({ decision: 'deny', reason: 'Not on this server' }),
        onDenied
      );
      expect(result.error_message).toBe('Not on this server');
    }
  );
});

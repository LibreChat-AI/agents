import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { AIMessage } from '@langchain/core/messages';
import { describe, it, expect } from '@jest/globals';
import type { RunnableConfig } from '@langchain/core/runnables';
import type { HookCallback } from '@/hooks';
import type * as t from '@/types';
import { applyPreToolUseHooksForBridge } from '../ProgrammaticToolApproval';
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

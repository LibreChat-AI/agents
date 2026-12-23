import { z } from 'zod';
import { Send } from '@langchain/langgraph';
import { tool } from '@langchain/core/tools';
import { AIMessage, ToolMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import {
  formatDisabledToolError,
  resolveEffectiveToolDefinition,
} from '@/tools/CallerCapabilities';
import { AgentContext } from '@/agents/AgentContext';
import { ToolNode } from '@/tools/ToolNode';
import { Providers } from '@/common';

describe('resolveEffectiveToolDefinition', () => {
  it.each([
    {
      label: 'keeps schema disabled when registry omits disabled key',
      schemaDef: { name: 'weather', disabled: { reason: 'switched off' } },
      registryDef: { name: 'weather', defer_loading: true },
      expectedDisabled: { reason: 'switched off' },
    },
    {
      label:
        'clears schema disabled when registry sets own disabled: undefined',
      schemaDef: { name: 'weather', disabled: { reason: 'switched off' } },
      registryDef: { name: 'weather', disabled: undefined },
      expectedDisabled: undefined,
    },
    {
      label: 'overrides schema disabled when registry sets disabled object',
      schemaDef: { name: 'weather' },
      registryDef: { name: 'weather', disabled: { reason: 'revoked' } },
      expectedDisabled: { reason: 'revoked' },
    },
    {
      label: 'returns registryDef when schemaDef is undefined',
      schemaDef: undefined,
      registryDef: { name: 'weather', disabled: { reason: 'off' } },
      expectedDisabled: { reason: 'off' },
    },
    {
      label: 'returns schemaDef when registryDef is undefined',
      schemaDef: { name: 'weather', disabled: { reason: 'off' } },
      registryDef: undefined,
      expectedDisabled: { reason: 'off' },
    },
  ])('$label', ({ schemaDef, registryDef, expectedDisabled }) => {
    const resolved = resolveEffectiveToolDefinition(schemaDef, registryDef);
    expect(resolved?.disabled).toEqual(expectedDisabled);
  });

  it('formats disabled tool error with and without a reason', () => {
    expect(
      formatDisabledToolError('weather', { name: 'weather' })
    ).toBeUndefined();
    expect(
      formatDisabledToolError('weather', { name: 'weather', disabled: {} })
    ).toBe('Tool "weather" is disabled in this conversation.');
    expect(
      formatDisabledToolError('weather', {
        name: 'weather',
        disabled: { reason: 'switched off' },
      })
    ).toBe('Tool "weather" is disabled in this conversation: switched off');
  });
});

describe('LCTool.disabled enforcement', () => {
  it('refuses disabled tools in message-state and Send calls before hooks or execution', async () => {
    const executed = jest.fn(async () => 'ran');
    const hookFn = jest.fn(async () => ({ continue: true }));
    const weatherTool = tool(executed, {
      name: 'weather',
      description: 'Get weather',
      schema: z.object({ city: z.string() }),
    });

    const node = new ToolNode({
      tools: [weatherTool],
      toolDefinitions: new Map([
        ['weather', { name: 'weather', disabled: { reason: 'switched off' } }],
      ]),
      hookRegistry: {
        hasHookFor: () => true,
        hasBlockingHooks: () => true,
        hasResultAlteringHooks: () => false,
        getHooksFor: () => [{ matcher: '*', hooks: [hookFn] }],
      } as unknown as t.ToolNodeOptions['hookRegistry'],
    });

    const msgResult = (await node.invoke({
      messages: [
        new AIMessage({
          id: 'ai_1',
          content: '',
          tool_calls: [
            { id: 'call_1', name: 'weather', args: { city: 'Paris' } },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(executed).not.toHaveBeenCalled();
    expect(hookFn).not.toHaveBeenCalled();
    expect(msgResult.messages).toHaveLength(1);
    expect(msgResult.messages[0].status).toBe('error');
    expect(String(msgResult.messages[0].content)).toContain(
      'Tool "weather" is disabled in this conversation: switched off'
    );

    const sendResult = (await node.invoke(
      new Send('tools', {
        lg_tool_call: {
          id: 'call_send',
          name: 'weather',
          args: { city: 'Rome' },
        },
      }).args
    )) as { messages: ToolMessage[] };

    expect(executed).not.toHaveBeenCalled();
    expect(sendResult.messages).toHaveLength(1);
    expect(sendResult.messages[0].status).toBe('error');
    expect(String(sendResult.messages[0].content)).toContain(
      'Tool "weather" is disabled in this conversation: switched off'
    );
  });

  it('keeps programmatic and direct calls aligned when live registry omits or clears disabled', async () => {
    const executed = jest.fn(async () => 'ok');
    const calcTool = tool(executed, {
      name: 'calc',
      description: 'Calculator',
      schema: z.object({ expr: z.string() }),
    });
    let liveRegistry: t.LCToolRegistry = new Map([
      ['calc', { name: 'calc', allowed_callers: ['direct', 'code_execution'] }],
    ]);

    const node = new ToolNode({
      tools: [calcTool],
      toolDefinitions: new Map([
        [
          'calc',
          {
            name: 'calc',
            allowed_callers: ['direct', 'code_execution'],
            disabled: { reason: 'off' },
          },
        ],
      ]),
      toolRegistry: liveRegistry,
      getToolRegistry: () => liveRegistry,
    });

    // Omitted disabled key in live registry preserves schemaDef.disabled
    const progDisabled = (
      node as unknown as {
        getProgrammaticTools: () => {
          toolDefs: t.LCTool[];
          disallowedToolDefs: t.LCTool[];
        };
      }
    ).getProgrammaticTools();
    expect(progDisabled.toolDefs.map((d) => d.name)).not.toContain('calc');
    expect(progDisabled.disallowedToolDefs.map((d) => d.name)).toContain(
      'calc'
    );

    const blockedRes = (await node.invoke({
      messages: [
        new AIMessage({
          id: 'ai_blocked',
          content: '',
          tool_calls: [{ id: 'c1', name: 'calc', args: { expr: '1+1' } }],
        }),
      ],
    })) as { messages: ToolMessage[] };
    expect(executed).not.toHaveBeenCalled();
    expect(blockedRes.messages[0].status).toBe('error');

    // Own `disabled: undefined` in replaced live registry clears schemaDef.disabled
    liveRegistry = new Map([
      [
        'calc',
        {
          name: 'calc',
          allowed_callers: ['direct', 'code_execution'],
          disabled: undefined,
        },
      ],
    ]);
    const progEnabled = (
      node as unknown as {
        getProgrammaticTools: () => {
          toolDefs: t.LCTool[];
          disallowedToolDefs: t.LCTool[];
        };
      }
    ).getProgrammaticTools();
    expect(progEnabled.toolDefs.map((d) => d.name)).toContain('calc');
    expect(progEnabled.disallowedToolDefs.map((d) => d.name)).not.toContain(
      'calc'
    );

    const okRes = (await node.invoke({
      messages: [
        new AIMessage({
          id: 'ai_ok',
          content: '',
          tool_calls: [{ id: 'c2', name: 'calc', args: { expr: '1+1' } }],
        }),
      ],
    })) as { messages: ToolMessage[] };
    expect(executed).toHaveBeenCalledTimes(1);
    expect(okRes.messages[0].status).not.toBe('error');
  });

  it('strips disabled provider-owned server tools while keeping non-provider custom tools', () => {
    const customTool = {
      type: 'custom_widget',
      name: 'widget',
      description: 'Custom non-provider tool',
    };
    const webSearch = { type: 'web_search_20250305', name: 'web_search' };
    const googleNative = { googleSearch: {}, urlContext: {} };

    const ctx = AgentContext.fromConfig({
      agentId: 'agent_1',
      provider: Providers.ANTHROPIC,
      tools: [webSearch, customTool, googleNative] as unknown as t.GraphTools,
      toolDefinitions: [
        { name: 'web_search', disabled: { reason: 'off' } },
        { name: 'widget', disabled: { reason: 'off' } },
        { name: 'googleSearch', disabled: { reason: 'off' } },
      ],
    });

    const bound = ctx.getToolsForBinding() ?? [];
    expect(bound).not.toContainEqual(webSearch);
    expect(bound).toContainEqual(customTool);
    expect(bound).toContainEqual({ urlContext: {} });
  });
});

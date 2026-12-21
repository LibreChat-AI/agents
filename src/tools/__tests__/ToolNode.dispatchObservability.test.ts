import { AIMessage, ToolMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import {
  DISPATCHED_TOOL_NAME_KEY,
  TOOL_DISPATCHER_NAME,
} from '@/tools/toolDispatch';
import { formatAgentMessages, labelContentByAgent } from '@/messages/format';
import { MultiAgentGraph } from '@/graphs/MultiAgentGraph';
import { Constants, ContentTypes } from '@/common';

describe('dispatched tool replay and handoff resolution', () => {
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

    const transferName = `${Constants.LC_TRANSFER_TO_}worker`;
    const ai = new AIMessage({
      content: '',
      tool_calls: [
        {
          id: 'call_obj_handoff',
          name: TOOL_DISPATCHER_NAME,
          args: {
            name: transferName,
            arguments: { instructions: 'Handle this' },
          },
        },
      ],
    });
    const toolMsg = new ToolMessage({
      name: TOOL_DISPATCHER_NAME,
      tool_call_id: 'call_obj_handoff',
      content: 'Transferred.',
      additional_kwargs: {
        [DISPATCHED_TOOL_NAME_KEY]: transferName,
      },
    });

    const reception = graph.processHandoffReception([ai, toolMsg], 'worker');
    expect(reception).not.toBeNull();
    expect(
      reception!.filteredMessages.some((m) => ToolMessage.isInstance(m))
    ).toBe(false);
  });

  it('derives compaction semantic tool_intent from dispatched target name and args', () => {
    const formatted = formatAgentMessages(
      [
        { role: 'user', content: 'Check the docs' },
        {
          role: 'assistant',
          messageId: 'msg_intent_1',
          content: [
            {
              type: ContentTypes.TOOL_CALL,
              tool_call: {
                id: 'call_intent_1',
                name: TOOL_DISPATCHER_NAME,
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

  it('stamps dispatched_tool_name on replayed ToolMessages only when dispatched provenance is present', () => {
    const transferName = `${Constants.LC_TRANSFER_TO_}worker`;
    const formatted = formatAgentMessages([
      { role: 'user', content: 'Delegate task' },
      {
        role: 'assistant',
        content: [
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'call_ordinary',
              name: TOOL_DISPATCHER_NAME,
              args: JSON.stringify({
                name: transferName,
                arguments: '{}',
              }),
              output: 'ordinary result',
            },
          },
          {
            type: ContentTypes.TOOL_CALL,
            tool_call: {
              id: 'call_dispatched',
              name: TOOL_DISPATCHER_NAME,
              args: JSON.stringify({
                name: transferName,
                arguments: '{}',
              }),
              dispatched: { name: transferName, args: '{}' },
              output: 'dispatched result',
            },
          },
        ],
      },
    ] as unknown as t.TPayload);

    const toolMsgs = formatted.messages.filter((m) =>
      ToolMessage.isInstance(m)
    ) as unknown as ToolMessage[];
    const ordinary = toolMsgs.find((m) => m.tool_call_id === 'call_ordinary');
    const dispatched = toolMsgs.find(
      (m) => m.tool_call_id === 'call_dispatched'
    );
    expect(
      ordinary?.additional_kwargs[DISPATCHED_TOOL_NAME_KEY]
    ).toBeUndefined();
    expect(dispatched?.additional_kwargs[DISPATCHED_TOOL_NAME_KEY]).toBe(
      transferName
    );
  });

  it('does not treat ordinary call_tool without dispatched provenance as transfer content in labelContentByAgent', () => {
    const transferName = `${Constants.LC_TRANSFER_TO_}worker`;
    const labeled = labelContentByAgent(
      [
        {
          type: ContentTypes.TOOL_CALL,
          agentId: 'supervisor',
          tool_call: {
            id: 'call_ordinary_transfer_arg',
            name: TOOL_DISPATCHER_NAME,
            args: JSON.stringify({ name: transferName, arguments: '{}' }),
            output: 'ordinary result',
          },
        },
        {
          type: ContentTypes.TEXT,
          agentId: 'supervisor',
          text: 'Kept standalone text',
        },
      ] as unknown as t.MessageContentComplex[],
      { 0: 'supervisor', 1: 'supervisor' }
    );
    expect(JSON.stringify(labeled)).toContain('Kept standalone text');
    expect(JSON.stringify(labeled)).toContain('ordinary result');
  });

  it('does not fold issuing agent text into a refused dispatched transfer in labelContentByAgent', () => {
    const transferName = `${Constants.LC_TRANSFER_TO_}worker`;
    const refused = labelContentByAgent(
      [
        {
          type: ContentTypes.TOOL_CALL,
          tool_call: {
            id: 'call_refused_transfer',
            name: TOOL_DISPATCHER_NAME,
            args: JSON.stringify({ name: transferName, arguments: '{}' }),
            dispatched: { name: transferName, args: '{}' },
            output: 'Tool "lc_transfer_to_worker" is disabled.',
          },
        },
        {
          type: ContentTypes.TEXT,
          text: 'Transfer was refused, handling directly.',
        },
      ] as unknown as t.MessageContentComplex[],
      { 0: 'supervisor', 1: 'supervisor' }
    );
    expect(refused).toHaveLength(2);
    expect(
      (refused[0] as { tool_call?: { output?: string } }).tool_call?.output
    ).toBe('Tool "lc_transfer_to_worker" is disabled.');
    expect((refused[1] as { text?: string }).text).toBe(
      'Transfer was refused, handling directly.'
    );

    const transitioned = labelContentByAgent(
      [
        {
          type: ContentTypes.TOOL_CALL,
          tool_call: {
            id: 'call_ok_transfer',
            name: TOOL_DISPATCHER_NAME,
            args: JSON.stringify({ name: transferName, arguments: '{}' }),
            dispatched: { name: transferName, args: '{}' },
            output: 'Transferred.',
          },
        },
        {
          type: ContentTypes.TEXT,
          text: 'Worker completed the task.',
        },
      ] as unknown as t.MessageContentComplex[],
      { 0: 'supervisor', 1: 'worker' },
      { supervisor: 'Supervisor', worker: 'Worker' }
    );
    expect(transitioned).toHaveLength(1);
    expect(
      (transitioned[0] as { tool_call?: { output?: string } }).tool_call?.output
    ).toContain('Worker completed the task.');
  });

  it('exits in O(1) without scanning earlier history when no handoff is pending', () => {
    const graph = Object.create(MultiAgentGraph.prototype) as unknown as {
      agentContexts: Map<string, { name: string; toolDispatch?: unknown }>;
      handoffPromptLabels: Map<string, string>;
      processHandoffReception: (
        messages: Array<AIMessage | ToolMessage>,
        agentId: string
      ) => unknown;
    };
    graph.agentContexts = new Map([
      ['supervisor', { name: 'Supervisor', toolDispatch: false }],
    ]);
    graph.handoffPromptLabels = new Map();

    let earlierReads = 0;
    const oldMsg = new AIMessage({ content: 'old' });
    jest.spyOn(oldMsg, 'getType').mockImplementation(() => {
      earlierReads += 1;
      return 'ai';
    });
    const tailMsg = new AIMessage({ content: 'final answer' });

    expect(
      graph.processHandoffReception([oldMsg, tailMsg], 'worker')
    ).toBeNull();
    expect(earlierReads).toBe(0);
  });
});

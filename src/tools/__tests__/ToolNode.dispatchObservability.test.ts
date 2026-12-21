import { LangfuseOtelSpanAttributes } from '@langfuse/core';
import { AIMessage, ToolMessage } from '@langchain/core/messages';
import type { ReadableSpan } from '@opentelemetry/sdk-trace-base';
import type * as t from '@/types';
import {
  LANGFUSE_TOOL_OUTPUT_REDACTION_TEXT,
  redactLangfuseSpanToolOutputs,
} from '@/langfuseToolOutputTracing';
import {
  DISPATCHED_TOOL_NAME_KEY,
  TOOL_DISPATCHER_NAME,
} from '@/tools/toolDispatch';
import { MultiAgentGraph } from '@/graphs/MultiAgentGraph';
import { formatAgentMessages } from '@/messages/format';
import { Constants, ContentTypes } from '@/common';

describe('dispatched tool observability and redaction', () => {
  it('redacts Langfuse generation inputs for dispatched calls while preserving ordinary call_tool', () => {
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
});

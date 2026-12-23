import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { AIMessage, ToolMessage } from '@langchain/core/messages';
import { describe, it, expect, jest, afterEach } from '@jest/globals';
import type { StructuredToolInterface } from '@langchain/core/tools';
import type * as t from '@/types';
import * as events from '@/utils/events';
import { GraphEvents } from '@/common';
import { ToolNode } from '../ToolNode';

type CompletionEvent = {
  result: {
    id: string;
    tool_call: { id: string; output: string; args?: string };
  };
};

function createDummyTool(name: string): StructuredToolInterface {
  return tool(async () => 'direct should not run', {
    name,
    description: 'dummy',
    schema: z.object({}).passthrough(),
  }) as unknown as StructuredToolInterface;
}

/** A direct tool whose invoke runs `fn` and nothing else. */
function createSignalBlindTool(
  name: string,
  fn: () => Promise<string>
): StructuredToolInterface {
  return {
    name,
    description: `signal-blind ${name}`,
    invoke: fn,
  } as unknown as StructuredToolInterface;
}

function createAIMessageWithToolCalls(
  toolCalls: Array<{ id: string; name: string; args: Record<string, unknown> }>
): AIMessage {
  return new AIMessage({ content: '', tool_calls: toolCalls });
}

function flushAsync(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

describe('ToolNode environment error results', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it.each([true, false])(
    'shows an environment failure without blaming the call (early completion: %s)',
    async (early) => {
      const completions: CompletionEvent[] = [];
      const busy =
        'Workspace capacity was unavailable before the queue deadline. The operation was not started.';
      const results: t.ToolExecuteResult[] = [
        {
          toolCallId: 'call_bash',
          status: 'error',
          content: '',
          errorMessage: busy,
          errorKind: 'environment',
        },
        {
          toolCallId: 'call_read',
          status: 'error',
          content: '',
          errorMessage: 'path is required',
        },
      ];

      jest
        .spyOn(events, 'safeDispatchCustomEvent')
        .mockImplementation(async (event, data): Promise<void> => {
          if (event === GraphEvents.ON_RUN_STEP_COMPLETED) {
            completions.push(data as CompletionEvent);
            return;
          }
          if (event !== GraphEvents.ON_TOOL_EXECUTE) {
            return;
          }
          const batch = data as t.ToolExecuteBatchRequest;
          if (early) {
            for (const result of results) batch.onResult?.(result);
            await flushAsync();
          }
          batch.resolve(results);
        });

      const toolNode = new ToolNode({
        tools: [createDummyTool('bash_tool'), createDummyTool('read_file')],
        eventDrivenMode: true,
        toolCallStepIds: new Map([
          ['call_bash', 'step_bash'],
          ['call_read', 'step_read'],
        ]),
      });

      const output = (await toolNode.invoke({
        messages: [
          createAIMessageWithToolCalls([
            { id: 'call_bash', name: 'bash_tool', args: {} },
            { id: 'call_read', name: 'read_file', args: {} },
          ]),
        ],
      })) as { messages: ToolMessage[] };

      const expected = {
        call_bash: `Error: ${busy}`,
        call_read: 'Error: path is required\n Please fix your mistakes.',
      };
      expect(
        Object.fromEntries(
          output.messages.map((message) => [
            message.tool_call_id,
            message.content,
          ])
        )
      ).toEqual(expected);
      expect(
        Object.fromEntries(
          completions.map((completion) => [
            completion.result.tool_call.id,
            completion.result.tool_call.output,
          ])
        )
      ).toEqual(expected);
    }
  );

  it('does not blame the call when a direct tool reports an environment failure', async () => {
    const offline = createSignalBlindTool('bash_tool', async () => {
      throw Object.assign(new Error('The worker is offline.'), {
        errorKind: 'environment',
      });
    });
    const failing = createSignalBlindTool('read_file', async () => {
      throw new Error('Path is required.');
    });
    const node = new ToolNode({ tools: [offline, failing] });

    const result = (await node.invoke({
      messages: [
        new AIMessage({
          content: '',
          tool_calls: [
            { id: 'call_bash', name: 'bash_tool', args: {} },
            { id: 'call_read', name: 'read_file', args: {} },
          ],
        }),
      ],
    })) as { messages: ToolMessage[] };

    expect(result.messages.map((message) => message.content)).toEqual([
      'Error: The worker is offline.',
      'Error: Path is required.\n Please fix your mistakes.',
    ]);
  });
});

import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { Runnable } from '@langchain/core/runnables';
import { describe, expect, it } from '@jest/globals';
import {
  AIMessageChunk,
  HumanMessage,
  AIMessage,
  ToolMessage,
} from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { GraphEvents, Providers } from '@/common';
import { Run } from '@/run';

class RecordingModel extends Runnable<BaseMessage[], AIMessageChunk> {
  lc_namespace = ['tests'];
  readonly calls: BaseMessage[][] = [];

  async invoke(messages: BaseMessage[]): Promise<AIMessageChunk> {
    this.calls.push(messages);
    return new AIMessageChunk({ content: 'recovered' });
  }
}

const tokenCounter: t.TokenCounter = (message) => {
  const content =
    typeof message.content === 'string'
      ? message.content
      : JSON.stringify(message.content);
  return Math.max(1, Math.ceil(content.length / 4));
};

const bash = tool(async () => 'unused', {
  name: 'bash',
  description: 'Runs a command',
  schema: z.object({ command: z.string() }),
});

/**
 * Tool results carry `_refKey`, so provider formatting prefixes each one with
 * a `[ref: …]` marker after pruning. The pruner never sees those tokens.
 */
function buildHistory(rounds: number): BaseMessage[] {
  const messages: BaseMessage[] = [];
  for (let i = 0; i < rounds; i++) {
    const id = `call_${i}`;
    messages.push(
      new HumanMessage(`question ${i} ${'q'.repeat(200)}`),
      new AIMessage({
        content: '',
        tool_calls: [
          {
            id,
            name: 'bash',
            args: { command: `echo ${i}` },
            type: 'tool_call',
          },
        ],
      }),
      new ToolMessage({
        content: `output ${i} ${'o'.repeat(600)}`,
        tool_call_id: id,
        name: 'bash',
        additional_kwargs: { _refKey: `tool${i}turn0` },
      }),
      new AIMessage(`answer ${i} ${'a'.repeat(200)}`)
    );
  }
  messages.push(new HumanMessage('latest question'));
  return messages;
}

function indexTokens(messages: BaseMessage[]): Record<string, number> {
  const map: Record<string, number> = {};
  for (let i = 0; i < messages.length; i++) {
    map[i] = tokenCounter(messages[i]);
  }
  return map;
}

async function createRun(
  runId: string,
  messages: BaseMessage[],
  maxContextTokens: number
): Promise<{ run: Run<t.IState>; recoveries: t.AgentLogEvent[] }> {
  const recoveries: t.AgentLogEvent[] = [];
  const run = await Run.create<t.IState>({
    runId,
    graphConfig: {
      type: 'standard',
      llmConfig: {
        provider: Providers.OPENAI,
        disableStreaming: true,
        streamUsage: false,
      },
      maxContextTokens,
      tools: [bash],
    },
    returnContent: true,
    skipCleanup: true,
    tokenCounter,
    indexTokenCountMap: indexTokens(messages),
    toolOutputReferences: { enabled: true },
    customHandlers: {
      [GraphEvents.ON_AGENT_LOG]: {
        handle: (_event: string, data: t.StreamEventData): void => {
          const log = data as t.AgentLogEvent;
          if (log.message.startsWith('Provider rejected the prompt')) {
            recoveries.push(log);
          }
        },
      },
    },
  });
  return { run, recoveries };
}

const streamConfig = {
  configurable: { thread_id: 'formatting-overflow' },
  streamMode: 'values' as const,
  version: 'v2' as const,
};

describe('provider-formatting overflow', () => {
  it('re-prunes with formatting headroom instead of shrinking the budget', async () => {
    const messages = buildHistory(300);
    const { run, recoveries } = await createRun(
      'formatting-overflow-recovers',
      messages,
      20_000
    );
    if (!run.Graph) {
      throw new Error('Expected graph');
    }
    const model = new RecordingModel();
    run.Graph.overrideModel = model;

    const content = await run.processStream({ messages }, streamConfig);

    expect(content).toEqual([{ type: 'text', text: 'recovered' }]);
    expect(model.calls).toHaveLength(1);
    expect(recoveries).toHaveLength(1);
    expect(recoveries[0].data?.formattingReserveTokens).toBeGreaterThan(0);

    const context = run.Graph.agentContexts.get('default');
    expect(context?.maxContextTokens).toBe(20_000);
    expect(context?.overflowRecoveryAttempts).toBe(1);

    const sent = model.calls[0];
    expect(JSON.stringify(sent.map((m) => m.content))).toContain('[ref: ');
    const sentTokens = sent.reduce((sum, m) => sum + tokenCounter(m), 0);
    expect(sentTokens + (context?.instructionTokens ?? 0)).toBeLessThanOrEqual(
      20_000
    );
    const callIds = new Set(
      sent.flatMap((m) =>
        m instanceof AIMessage ? (m.tool_calls ?? []).map((c) => c.id) : []
      )
    );
    const results = sent.filter((m) => m instanceof ToolMessage);
    expect(results.length).toBeGreaterThan(0);
    for (const result of results) {
      expect(callIds.has(result.tool_call_id)).toBe(true);
    }

    run.Graph.resetValues();
    expect(context?.formattingReserveTokens).toBe(0);
  });

  it('fails with the measured overshoot when formatting alone cannot fit', async () => {
    const unresolved = Array.from(
      { length: 4_000 },
      (_, i) => `missing_tool_${i}_turn_${i}`
    );
    const messages: BaseMessage[] = [
      new HumanMessage('run it'),
      new AIMessage({
        content: '',
        tool_calls: [
          {
            id: 'call_last',
            name: 'bash',
            args: { command: 'x' },
            type: 'tool_call',
          },
        ],
      }),
      new ToolMessage({
        content: 'done',
        tool_call_id: 'call_last',
        name: 'bash',
        additional_kwargs: { _unresolvedRefs: unresolved },
      }),
    ];
    const { run, recoveries } = await createRun(
      'formatting-overflow-unfixable',
      messages,
      20_000
    );
    if (!run.Graph) {
      throw new Error('Expected graph');
    }
    const model = new RecordingModel();
    run.Graph.overrideModel = model;

    await expect(run.processStream({ messages }, streamConfig)).rejects.toThrow(
      /final_context_overflow/
    );

    expect(model.calls).toHaveLength(0);
    expect(recoveries.length).toBeLessThanOrEqual(2);
  });
});

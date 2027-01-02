// src/agents/__tests__/AgentContext.test.ts
import {
  AIMessage,
  HumanMessage,
  ToolMessage,
  SystemMessage,
} from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type * as t from '@/types';
import { markTokenCounterCacheCompatible } from '@/llm/tokenCounterCacheCompatibility';
import {
  addBedrockCacheControl,
  addBedrockTailCacheControl,
} from '@/messages/cache';
import {
  pinFirstPartyAnthropicEnv,
  pinFirstPartyOpenAIEnv,
} from '@/test/openaiEnv';
import { buildSummaryCarrierText } from '@/summarization/shared';
import { createTokenCounter } from '@/utils/tokens';
import { Constants, Providers } from '@/common';
import { AgentContext } from '../AgentContext';

describe('AgentContext', () => {
  pinFirstPartyOpenAIEnv();
  pinFirstPartyAnthropicEnv();
  type TestSystemContentBlock =
    | {
        type: 'text';
        text: string;
        cache_control?: { type: 'ephemeral'; ttl?: '1h' };
      }
    | { cachePoint: { type: 'default'; ttl?: '1h' } };

  type ContextOptions = {
    agentConfig?: Partial<t.AgentInputs>;
    tokenCounter?: t.TokenCounter;
    indexTokenCountMap?: Record<string, number>;
    toolExecution?: t.ToolExecutionConfig;
  };

  const createBasicContext = (options: ContextOptions = {}): AgentContext => {
    const {
      agentConfig = {},
      tokenCounter,
      indexTokenCountMap,
      toolExecution,
    } = options;
    return AgentContext.fromConfig(
      {
        agentId: 'test-agent',
        provider: Providers.OPENAI,
        instructions: 'Test instructions',
        ...agentConfig,
      } as t.AgentInputs,
      tokenCounter,
      indexTokenCountMap,
      toolExecution
    );
  };

  const createMockTool = (name: string): t.GenericTool =>
    ({
      name,
      description: `Mock ${name} tool`,
      invoke: jest.fn(),
      schema: { type: 'object', properties: {} },
    }) as unknown as t.GenericTool;

  describe('fromConfig — providerReasoningReplay', () => {
    const replayContext = (
      provider: Providers,
      providerReasoningReplay?: boolean
    ): AgentContext =>
      createBasicContext({
        agentConfig: {
          provider,
          providerReasoningReplay,
          clientOptions: { model: 'test-model' } as t.ClientOptions,
        },
      });

    it('asks Anthropic to drop mismatched thinking blocks and Bedrock to retry without reasoning', () => {
      const anthropic = replayContext(Providers.ANTHROPIC, true);
      const bedrock = replayContext(Providers.BEDROCK, true);

      expect(anthropic.providerReasoningReplay).toBe(true);
      expect(anthropic.clientOptions).toMatchObject({
        model: 'test-model',
        dropMismatchedThinkingBlocks: true,
      });
      expect(bedrock.clientOptions).toMatchObject({
        retryWithoutReasoningOnRejection: true,
      });
    });

    it('leaves client options alone without the option or for other providers', () => {
      expect(replayContext(Providers.ANTHROPIC).providerReasoningReplay).toBe(
        false
      );
      expect(replayContext(Providers.ANTHROPIC).clientOptions).toEqual({
        model: 'test-model',
      });
      expect(replayContext(Providers.OPENAI, true).clientOptions).toEqual({
        model: 'test-model',
      });
    });
  });

  describe('fromConfig — host-supplied graphTools', () => {
    it('copies graphTools onto the context without aliasing the host array', () => {
      const askTool = createMockTool('ask_user_question');
      const hostGraphTools = [askTool];
      const ctx = createBasicContext({
        agentConfig: { graphTools: hostGraphTools },
      });

      expect(ctx.graphTools).toEqual([askTool]);
      expect(ctx.graphTools).not.toBe(hostGraphTools);

      /** The SDK pushes graph-managed tools (handoff/subagent) into this
       *  array later — that must never mutate the host's input. */
      (ctx.graphTools as t.GenericTool[]).push(createMockTool('subagent'));
      expect(hostGraphTools).toHaveLength(1);
    });

    it('drops graphTools outside the local coding allowlist', () => {
      const runner = createMockTool('run_tools_with_code');
      const askTool = createMockTool('ask_user_question');
      const ctx = createBasicContext({
        agentConfig: { graphTools: [runner, askTool] },
        toolExecution: {
          engine: 'local',
          local: { codingToolNames: ['read_file'] },
        },
      });
      expect(
        (ctx.graphTools as t.GenericTool[]).map((tool) => tool.name)
      ).toEqual(['ask_user_question']);
    });

    it('leaves graphTools undefined when the host supplies none (or an empty list)', () => {
      expect(createBasicContext().graphTools).toBeUndefined();
      expect(
        createBasicContext({ agentConfig: { graphTools: [] } }).graphTools
      ).toBeUndefined();
    });

    it('binds host graphTools to the model in event-driven mode', () => {
      const askTool = createMockTool('ask_user_question');
      const ctx = createBasicContext({
        agentConfig: {
          graphTools: [askTool],
          toolDefinitions: [{ name: 'echo', description: 'host event tool' }],
        },
      });

      const bound = ctx.getToolsForBinding() ?? [];
      const names = (bound as Array<{ name?: string }>).map((t) => t.name);
      expect(names).toContain('ask_user_question');
      expect(names).toContain('echo');
    });
  });

  describe('Summary carrier', () => {
    it('clears the per-run fading reset signal on a fresh reset', () => {
      const ctx = createBasicContext();

      ctx.setSummary('compacted history', 10);
      expect(ctx.fadingTierReset).toBe(true);

      ctx.reset();
      expect(ctx.fadingTierReset).toBe(false);
    });

    /** The summary's stored token count is a measurement of the carrier built
     *  by `buildSummaryCarrierText`. If this context ever injected different
     *  text, every budget read against a persisted summary would be wrong by
     *  the difference, silently. Asserting they are the same string is what
     *  makes the accounting checkable in one place. */
    it('injects exactly the carrier the summary was measured as', async () => {
      const ctx = createBasicContext();
      ctx.setSummary('checkpoint body', 0);

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('after compaction'),
      ]);

      const injected = result.find(
        (message) =>
          typeof message.content === 'string' &&
          message.content.startsWith('<summary>')
      );
      expect(injected?.content).toBe(
        buildSummaryCarrierText('checkpoint body')
      );
    });
  });

  describe('fromConfig — compaction semantic index', () => {
    it('retains only the bounded snapshot in source inputs', () => {
      const hostIndex: t.CompactionSemanticIndexEntry[] = [
        {
          type: 'activity_phase',
          sourceMessageId: 'message-1',
          sourceContentIndex: 0,
          revision: 1,
          status: 'committed',
          text: 'Committed label',
        },
        {
          type: 'activity_phase',
          sourceMessageId: 'x'.repeat(513),
          sourceContentIndex: 0,
          revision: 1,
          status: 'committed',
          text: 'Rejected label',
        },
      ];
      const context = createBasicContext({
        agentConfig: { compactionSemanticIndex: hostIndex },
      });

      expect(context.compactionSemanticIndex).toHaveLength(1);
      expect(context._sourceInputs?.compactionSemanticIndex).toBe(
        context.compactionSemanticIndex
      );
      expect(context._sourceInputs?.compactionSemanticIndex).not.toBe(
        hostIndex
      );

      const oversizedIndex = Array.from({ length: 257 }, (_, index) => ({
        type: 'activity_phase' as const,
        sourceMessageId: 'message-1',
        sourceContentIndex: index,
        revision: 1,
        status: 'committed' as const,
        text: 'Committed label',
      }));
      const oversizedContext = createBasicContext({
        agentConfig: { compactionSemanticIndex: oversizedIndex },
      });

      expect(oversizedContext.compactionSemanticIndex).toEqual([]);
      expect(oversizedContext._sourceInputs?.compactionSemanticIndex).toBe(
        oversizedContext.compactionSemanticIndex
      );
      expect(oversizedContext._sourceInputs?.compactionSemanticIndex).not.toBe(
        oversizedIndex
      );
    });
  });

  describe('System Runnable - Lazy Creation', () => {
    it('creates system runnable on first access', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Hello world' },
      });
      expect(ctx.systemRunnable).toBeDefined();
    });

    it('returns cached system runnable on subsequent access', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Hello world' },
      });
      const first = ctx.systemRunnable;
      const second = ctx.systemRunnable;
      expect(first).toBe(second);
    });

    it('returns undefined when no instructions provided', () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: undefined,
          additional_instructions: undefined,
        },
      });
      expect(ctx.systemRunnable).toBeUndefined();
    });

    it('keeps additional_instructions after stable instructions', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base instructions',
          additional_instructions: 'Additional instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      expect(result[0].content).toBe(
        'Base instructions\n\nAdditional instructions'
      );
    });

    it('moves Anthropic dynamic instructions behind stable history', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: { model: 'claude-3-5-sonnet', promptCache: true },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('Hello'),
        new HumanMessage('Second'),
      ]);
      const content = result[0].content as TestSystemContentBlock[];
      expect(content).toEqual([
        {
          type: 'text',
          text: 'Stable instructions',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
      expect(result[1].content).toBe('Hello');
      expect(result[2].content).toBe('Dynamic instructions');
      expect(result[3].content).toEqual([
        {
          type: 'text',
          text: 'Second',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
    });

    it('places Anthropic dynamic instructions before a single latest user prompt', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: { model: 'claude-3-5-sonnet', promptCache: true },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('Latest'),
      ]);

      expect(result[1].content).toBe('Dynamic instructions');
      expect(result[2].content).toEqual([
        {
          type: 'text',
          text: 'Latest',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
    });

    it('sends dynamic-only Anthropic instructions without a system message', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: { model: 'claude-3-5-sonnet', promptCache: true },
          instructions: undefined,
          additional_instructions: 'Dynamic only',
        },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      expect(result).toHaveLength(1);
      expect(result[0].getType()).toBe('human');
      expect(result[0].content).toBe('Dynamic only');
    });

    it('keeps the Anthropic history prefix when only per-turn context changes', async () => {
      const turn = async (context: string, messages: BaseMessage[]) =>
        createBasicContext({
          agentConfig: {
            provider: Providers.ANTHROPIC,
            clientOptions: { model: 'claude-3-5-sonnet', promptCache: true },
            instructions: undefined,
            additional_instructions: context,
          },
        }).systemRunnable!.invoke(messages);
      const history = [new HumanMessage('First'), new AIMessage('Answer')];

      const second = await turn('Chunks for the second question', [
        ...history,
        new HumanMessage('Second'),
      ]);
      const third = await turn('Chunks for the third question', [
        ...history,
        new HumanMessage('Second'),
        new AIMessage('Answer 2'),
        new HumanMessage('Third'),
      ]);

      const text = (message: BaseMessage): string => {
        if (typeof message.content === 'string') {
          return message.content;
        }
        const blocks = message.content as { text?: string }[];
        return blocks.map((block) => block.text ?? '').join('');
      };

      expect(second.map(text)).toEqual([
        'First',
        'Answer',
        'Chunks for the second question',
        'Second',
      ]);
      expect(third.map(text)).toEqual([
        'First',
        'Answer',
        'Second',
        'Answer 2',
        'Chunks for the third question',
        'Third',
      ]);
    });

    it('keeps cross-run summaries in the dynamic Anthropic tail', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: { model: 'claude-3-5-sonnet', promptCache: true },
          instructions: 'Stable instructions',
        },
      });
      ctx.setInitialSummary('Prior summary', 13);

      const result = await ctx.systemRunnable!.invoke([]);
      const content = result[0].content as TestSystemContentBlock[];
      expect(content).toHaveLength(1);
      expect(content[0]).toHaveProperty('cache_control');
      expect(result[1].content).toBe(
        '## Conversation Summary\n\nPrior summary'
      );
    });

    it('moves the dynamic Bedrock text out of the system message', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.BEDROCK,
          clientOptions: {
            model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      const content = result[0].content as TestSystemContentBlock[];
      expect(content).toEqual([
        { type: 'text', text: 'Stable instructions' },
        { cachePoint: { type: 'default', ttl: '1h' } },
      ]);
      expect(result[1].content).toBe('Dynamic instructions');
    });

    it('keeps the Bedrock history ahead of the moved tail and marks both ends of it', async () => {
      const build = (dynamic: string): AgentContext =>
        createBasicContext({
          agentConfig: {
            provider: Providers.BEDROCK,
            clientOptions: {
              model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
              promptCache: true,
            },
            instructions: 'Stable instructions',
            additional_instructions: dynamic,
          },
        });
      const history = (): BaseMessage[] => [
        new HumanMessage('Q1'),
        new AIMessage('A1'),
        new HumanMessage('Q2'),
      ];
      const first = await build('Tail one').systemRunnable!.invoke(history());
      const second = await build('Tail two').systemRunnable!.invoke(history());
      const point = { cachePoint: { type: 'default', ttl: '1h' } };

      expect(first.slice(1).map((message) => message.content)).toEqual([
        'Q1',
        [{ type: 'text', text: 'A1' }, point],
        [
          { type: 'text', text: 'Tail one' },
          { type: 'text', text: 'Q2' },
          point,
        ],
      ]);
      expect(JSON.stringify(second.slice(0, 3))).toBe(
        JSON.stringify(first.slice(0, 3))
      );
    });

    describe('Bedrock tail marker on a long history', () => {
      const point = { cachePoint: { type: 'default', ttl: '1h' } };
      const build = (
        model = 'anthropic.claude-sonnet-4-5-20250929-v1:0'
      ): AgentContext =>
        createBasicContext({
          agentConfig: {
            provider: Providers.BEDROCK,
            clientOptions: { model, promptCache: true },
            instructions: 'Stable instructions',
            additional_instructions: 'Per-turn context',
          },
        });
      const turns = (count: number): BaseMessage[] =>
        Array.from({ length: count }, (_, index) =>
          index % 2 === 0
            ? new HumanMessage(`Q${index}`)
            : new AIMessage(`A${index}`)
        );
      const cachePoints = (messages: BaseMessage[]): number =>
        JSON.stringify(messages).match(/"cachePoint"/g)?.length ?? 0;

      it('strips a stale marker far back in the history', async () => {
        const history = turns(30);
        history[2] = new HumanMessage({
          content: [{ type: 'text', text: 'Q2' }, point] as never,
        });
        history.push(new HumanMessage('Latest'));

        const result = await build().systemRunnable!.invoke(history);

        /** The system cache point, the previous turn's point, the end of the history and the
         *  latest message; the tools' point gives way when the request is built. */
        expect(cachePoints(result)).toBe(4);
        expect(JSON.stringify(result[3].content)).not.toContain('cachePoint');
      });

      it('drops the graph pass\'s earlier marker without rebuilding the history', async () => {
        /** The graph's Bedrock pass also marks the human message that opened the previous turn. */
        const history = addBedrockTailCacheControl(
          [
            ...turns(20),
            ...turns(24).map((message, index) =>
              index % 2 === 0
                ? new AIMessage({
                  content: '',
                  tool_calls: [{ id: `r${index}`, name: 'step', args: {} }],
                })
                : new ToolMessage({
                  content: 'Done',
                  tool_call_id: `r${index - 1}`,
                })
            ),
            new AIMessage('Final'),
            new HumanMessage('Latest'),
          ].map((message, index) =>
            index === 19 ? new HumanMessage('Previous question') : message
          ),
          undefined,
          { maxCachePoints: 2 }
        );
        expect(cachePoints(history)).toBe(2);

        const result = await build().systemRunnable!.invoke(history);

        expect(cachePoints(result)).toBe(4);
        /** Unmarked older messages pass through as they are. */
        expect(result[2]).toBe(history[1]);
        expect(result[10]).toBe(history[9]);
        expect(result[20]).not.toBe(history[19]);
        expect(JSON.stringify(result[20].content)).not.toContain('cachePoint');
      });

      it('keeps four cache points when the history brings a marked system message', async () => {
        const hostSystem = new SystemMessage({
          content: [{ type: 'text', text: 'Host rules' }, point] as never,
        });
        const marked = addBedrockTailCacheControl(
          [hostSystem, ...turns(6), new HumanMessage('Latest')],
          undefined,
          { maxCachePoints: 2 }
        );
        expect(cachePoints(marked)).toBe(3);
        const ctx = createBasicContext({
          agentConfig: {
            provider: Providers.BEDROCK,
            clientOptions: {
              model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
              promptCache: true,
            },
            instructions: 'Stable instructions',
          },
        });

        const result = await ctx.systemRunnable!.invoke(marked);

        /** The tools' point gives way to these four when the request is built. */
        expect(cachePoints(result)).toBe(4);
        expect(JSON.stringify(result[result.length - 1].content)).toContain(
          'cachePoint'
        );
        expect(JSON.stringify(result[1].content)).toContain('cachePoint');
      });

      it('still anchors the history when its last messages cannot hold the marker', async () => {
        const history = [
          ...turns(20),
          ...Array.from({ length: 10 }, () => new AIMessage('')),
          new HumanMessage('Latest'),
        ];

        const result = await build().systemRunnable!.invoke(history);

        expect(cachePoints(result)).toBe(4);
        const anchored = result.findIndex((message) =>
          JSON.stringify(message.content).includes('A19"},{"cachePoint')
        );
        expect(anchored).toBeGreaterThan(0);
      });

      it('keeps Nova cache points off the tool turns of the current run', async () => {
        const toolLoop = [
          new HumanMessage('Latest'),
          new AIMessage({
            content: '',
            tool_calls: [{ id: 'call_1', name: 'search', args: { q: 'x' } }],
          }),
          new ToolMessage({ content: 'Result', tool_call_id: 'call_1' }),
        ];
        const history = [...turns(12), ...toolLoop];
        const marked = (result: BaseMessage[]): string[] =>
          result
            .filter((message) =>
              JSON.stringify(message.content).includes('cachePoint')
            )
            .map((message) => message.getType());

        const nova = await build(
          'us.amazon.nova-lite-v1:0'
        ).systemRunnable!.invoke(history);
        const claude = await build().systemRunnable!.invoke(history);

        /** The system message, the previous turn's point, the end of the history and the latest question. */
        expect(marked(nova)).toEqual(['system', 'ai', 'ai', 'human']);
        expect(JSON.stringify(nova[nova.length - 3].content)).toContain(
          'cachePoint'
        );
        expect(marked(claude)).toEqual(['system', 'ai', 'ai', 'tool']);
      });
    });

    describe('Bedrock moved tail across turns', () => {
      const build = (model: string, instructions?: string): AgentContext =>
        createBasicContext({
          agentConfig: {
            provider: Providers.BEDROCK,
            clientOptions: { model, promptCache: true },
            instructions,
            additional_instructions: 'Per-turn context',
          },
        });
      /** What the request sends up to a message; a cache point does not change the cached prefix. */
      const prefix = (messages: BaseMessage[], at: number): string[] =>
        messages.slice(0, at + 1).map((message) => {
          const text =
            typeof message.content === 'string'
              ? message.content
              : (message.content as { text?: string }[])
                .map((block) => block.text ?? '')
                .join('');
          const calls = (message as AIMessage).tool_calls ?? [];
          return `${message.getType()}:${text}:${calls.map((call) => call.id).join()}`;
        });
      const marks = (messages: BaseMessage[]): number[] =>
        messages.flatMap((message, index) =>
          JSON.stringify(message.content).includes('cachePoint') ? [index] : []
        );
      const loop = (turn: number, rounds: number): BaseMessage[] =>
        Array.from({ length: rounds }, (_, round) => [
          new AIMessage({
            content: '',
            tool_calls: [{ id: `c${turn}_${round}`, name: 'step', args: {} }],
          }),
          new ToolMessage({
            content: 'Done',
            tool_call_id: `c${turn}_${round}`,
          }),
        ]).flat();
      const previous = (): BaseMessage[] => [
        new HumanMessage('Q0'),
        new AIMessage('A0'),
        new HumanMessage('Q1'),
        ...loop(1, 12),
        new AIMessage('A1'),
        new HumanMessage('Q2'),
      ];
      const current = (): BaseMessage[] => [
        ...previous(),
        ...loop(2, 12),
        new AIMessage('A2'),
        new HumanMessage('Q3'),
      ];

      it.each([
        ['Nova', 'us.amazon.nova-lite-v1:0', 'Stable instructions'],
        [
          'Claude without instructions',
          'anthropic.claude-sonnet-4-5-20250929-v1:0',
          undefined,
        ],
      ])(
        'marks the point the previous %s request cached, so it reads that prefix back exactly',
        async (_label, model, instructions) => {
          const before = await build(
            model,
            instructions
          ).systemRunnable!.invoke(previous());
          const after = await build(model, instructions).systemRunnable!.invoke(
            current()
          );
          /** The newest history point of the previous request, before its moved tail. */
          const history = marks(before)
            .filter((index) => index < before.length - 1)
            .pop()!;

          expect(before[history].getType()).toBe('ai');
          expect(marks(after)).toContain(history);
          expect(prefix(after, history)).toEqual(prefix(before, history));
          /** The newer point writes the history for the next turn; the last one the question. */
          expect(marks(after)).toContain(after.length - 1);
          expect(after[after.length - 1].content).toEqual(
            expect.arrayContaining([{ type: 'text', text: 'Per-turn context' }])
          );
        }
      );

      it('keeps one history point on the second turn, with nothing cached before it', async () => {
        const result = await build(
          'us.amazon.nova-lite-v1:0',
          'Stable instructions'
        ).systemRunnable!.invoke([
          new HumanMessage('Q0'),
          new AIMessage('A0'),
          new HumanMessage('Q1'),
        ]);

        expect(marks(result)).toEqual([0, 2, 3]);
      });
    });

    describe('conversation_instructions', () => {
      const breakpoint = { type: 'ephemeral', ttl: '1h' };
      const bedrockOptions = {
        model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
        promptCache: true,
      };
      const createConversationContext = (
        agentConfig: Partial<t.AgentInputs>
      ): AgentContext =>
        createBasicContext({
          agentConfig: {
            instructions: 'Stable instructions',
            conversation_instructions: 'Conversation context',
            ...agentConfig,
          },
        });

      it.each([Providers.ANTHROPIC, Providers.OPENROUTER])(
        'keeps the %s conversation block behind the stable one and moves only the dynamic tail',
        async (provider) => {
          const ctx = createConversationContext({
            provider,
            clientOptions: { model: 'claude-sonnet-4-5', promptCache: true },
            additional_instructions: 'Per-turn context',
          });

          const result = await ctx.systemRunnable!.invoke([
            new HumanMessage('Second'),
          ]);

          expect(result[0].content).toEqual([
            {
              type: 'text',
              text: 'Stable instructions',
              cache_control: breakpoint,
            },
            {
              type: 'text',
              text: 'Conversation context',
              cache_control: breakpoint,
            },
          ]);
          expect(JSON.stringify(result.slice(1))).toContain('Per-turn context');
          expect(
            JSON.stringify(result).match(/"cache_control"/g)!.length
          ).toBeLessThanOrEqual(3);
        }
      );

      it.each([Providers.ANTHROPIC, Providers.OPENROUTER])(
        'leaves the %s conversation block unmarked when tools, stable text and two body blocks use all four',
        async (provider) => {
          const build = (additional?: string): AgentContext =>
            createConversationContext({
              provider,
              clientOptions: { model: 'claude-sonnet-4-5', promptCache: true },
              additional_instructions: additional,
            });
          const conversationMarked = (messages: BaseMessage[]): boolean =>
            JSON.stringify(messages[0].content).includes(
              '"Conversation context","cache_control"'
            );
          const markers = (messages: BaseMessage[]): number =>
            JSON.stringify(messages).match(/"cache_control"/g)?.length ?? 0;

          /** The moved tail puts one marker before it and one on the last message. */
          const history = await build(
            'Per-turn context'
          ).systemRunnable!.invoke([
            new HumanMessage('Q1'),
            new AIMessage('A1'),
            new HumanMessage('Q2'),
          ]);
          const twoBlocks = await build().systemRunnable!.invoke([
            new HumanMessage({
              content: [
                { type: 'text', text: 'One', cache_control: breakpoint },
                { type: 'text', text: 'Two', cache_control: breakpoint },
              ],
            }),
          ]);

          expect(conversationMarked(history)).toBe(false);
          expect(markers(history)).toBe(3);
          expect(conversationMarked(twoBlocks)).toBe(false);
          expect(markers(twoBlocks)).toBe(3);
        }
      );

      it('gives the Bedrock conversation block a cache point only while one of four is left', async () => {
        const ctx = createConversationContext({
          provider: Providers.BEDROCK,
          clientOptions: bedrockOptions,
          additional_instructions: 'Per-turn context',
        });
        const count = (messages: BaseMessage[]): number =>
          JSON.stringify(messages).match(/"cachePoint"/g)?.length ?? 0;

        const short = await ctx.systemRunnable!.invoke([
          new HumanMessage('Q1'),
        ]);
        const long = await ctx.systemRunnable!.invoke([
          new HumanMessage('Q1'),
          new AIMessage('A1'),
          new HumanMessage('Q2'),
        ]);

        /** The tools take the fourth one when the request is built. */
        expect(count(short)).toBe(3);
        expect(count(long)).toBe(3);
        expect(JSON.stringify(short[0].content)).toContain(
          'Conversation context"},{"cachePoint'
        );
        expect(JSON.stringify(long[0].content)).not.toContain(
          'Conversation context"},{"cachePoint'
        );
      });

      it('leaves the conversation block unmarked when the graph pass used two message cache points', async () => {
        const ctx = createConversationContext({
          provider: Providers.BEDROCK,
          clientOptions: bedrockOptions,
        });
        const count = (messages: BaseMessage[]): number =>
          JSON.stringify(messages).match(/"cachePoint"/g)?.length ?? 0;
        const history = [
          new HumanMessage('Q1'),
          new AIMessage('A1'),
          new HumanMessage('Q2'),
        ];

        const two = await ctx.systemRunnable!.invoke(
          addBedrockTailCacheControl(history, undefined, { maxCachePoints: 2 })
        );
        const one = await ctx.systemRunnable!.invoke(
          addBedrockTailCacheControl(history)
        );

        /** The tools take the fourth one when the request is built. */
        expect(count(two)).toBe(3);
        expect(JSON.stringify(two[0].content)).not.toContain(
          'Conversation context"},{"cachePoint'
        );
        expect(count(one)).toBe(3);
        expect(JSON.stringify(one[0].content)).toContain(
          'Conversation context"},{"cachePoint'
        );
      });

      it('sends a compaction summary and an initial summary as the same first message', async () => {
        const compacted = createConversationContext({});
        compacted.setSummary('Checkpoint', 13);
        const restored = createConversationContext({});
        restored.setInitialSummary('Checkpoint', 13);
        const messages = (): BaseMessage[] => [new HumanMessage('Next')];

        const fromCompaction =
          await compacted.systemRunnable!.invoke(messages());
        const fromRestore = await restored.systemRunnable!.invoke(messages());

        expect(fromCompaction[1].content).toBe(
          buildSummaryCarrierText('Checkpoint')
        );
        expect(fromRestore).toEqual(fromCompaction);
        expect(fromRestore[0].content).toBe(
          'Stable instructions\n\nConversation context'
        );
      });
    });

    it('moves Bedrock per-turn text behind the history when there are no instructions', async () => {
      const build = (dynamic: string): AgentContext =>
        createBasicContext({
          agentConfig: {
            provider: Providers.BEDROCK,
            clientOptions: {
              model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
              promptCache: true,
            },
            instructions: undefined,
            additional_instructions: dynamic,
          },
        });
      const history = (): BaseMessage[] => [
        new HumanMessage('Q1'),
        new AIMessage('A1'),
        new HumanMessage('Q2'),
      ];
      const first = await build('Tail one').systemRunnable!.invoke(history());
      const second = await build('Tail two').systemRunnable!.invoke(history());

      /** No system message: per-turn text there would sit ahead of the history and miss its cache. */
      expect(first[0].getType()).not.toBe('system');
      expect(first.map((message) => message.content)).toEqual([
        'Q1',
        [
          { type: 'text', text: 'A1' },
          { cachePoint: { type: 'default', ttl: '1h' } },
        ],
        [
          { type: 'text', text: 'Tail one' },
          { type: 'text', text: 'Q2' },
          { cachePoint: { type: 'default', ttl: '1h' } },
        ],
      ]);
      expect(JSON.stringify(second.slice(0, 2))).toBe(
        JSON.stringify(first.slice(0, 2))
      );
    });

    it('keeps non-cache providers as plain system text with promptCache-like options', async () => {
      const clientOptions: t.OpenAIClientOptions & { promptCache: true } = {
        modelName: 'gpt-4o-mini',
        promptCache: true,
      };
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENAI,
          clientOptions,
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      expect(result[0].content).toBe(
        'Stable instructions\n\nDynamic instructions'
      );
    });

    it('moves OpenRouter dynamic instructions behind stable history', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'anthropic/claude-haiku-4.5',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('Hello'),
        new HumanMessage('Second'),
      ]);
      const content = result[0].content as TestSystemContentBlock[];
      expect(content).toEqual([
        {
          type: 'text',
          text: 'Stable instructions',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
      expect(result).toHaveLength(2);
      expect(result[1].content).toEqual([
        { type: 'text', text: 'Hello' },
        { type: 'text', text: 'Dynamic instructions' },
        {
          type: 'text',
          text: 'Second',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
    });

    it('moves dynamic-only OpenRouter instructions next to the latest user message', async () => {
      const tokenCounter = (msg: { content: unknown }): number => {
        const content =
          typeof msg.content === 'string'
            ? msg.content
            : JSON.stringify(msg.content);
        return content.length;
      };
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'anthropic/claude-haiku-4.5',
            promptCache: true,
          },
          instructions: undefined,
          additional_instructions: 'Dynamic only',
        },
        tokenCounter,
      });

      ctx.initializeSystemRunnable();
      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('First'),
        new HumanMessage('Second'),
      ]);
      const secondContent = result[0].content as TestSystemContentBlock[];

      expect(result).toHaveLength(1);
      expect(secondContent[0]).toEqual({ type: 'text', text: 'First' });
      expect(secondContent[1]).toEqual({ type: 'text', text: 'Dynamic only' });
      expect(secondContent[2]).toMatchObject({
        type: 'text',
        text: 'Second',
        cache_control: { type: 'ephemeral' },
      });
      expect(ctx.systemMessageTokens).toBe(0);
      expect(ctx.dynamicInstructionTokens).toBeGreaterThan(0);
      expect(ctx.instructionTokens).toBe(ctx.dynamicInstructionTokens);
    });

    it('caches the latest OpenRouter body message after dynamic instructions', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'google/gemini-2.5-flash',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('First'),
        new HumanMessage('Second'),
      ]);

      expect(result).toHaveLength(2);
      expect(result[1].content).toEqual([
        { type: 'text', text: 'First' },
        { type: 'text', text: 'Dynamic instructions' },
        {
          type: 'text',
          text: 'Second',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
    });

    it('keeps the first OpenRouter user message before single-turn dynamic instructions', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'anthropic/claude-haiku-4.5',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('Latest'),
      ]);

      expect(result).toHaveLength(2);
      expect(result[1].content).toEqual([
        { type: 'text', text: 'Latest' },
        { type: 'text', text: 'Dynamic instructions' },
      ]);
    });

    it('caches stable Anthropic history before dynamic instructions', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: {
            model: 'claude-3-5-sonnet',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('First'),
        new AIMessage('Stable assistant history'),
        new HumanMessage('Latest'),
      ]);
      const stableHistory = result[2].content as TestSystemContentBlock[];

      expect(result[1].content).toBe('First');
      expect(stableHistory[0]).toMatchObject({
        type: 'text',
        text: 'Stable assistant history',
        cache_control: { type: 'ephemeral' },
      });
      expect(result[3].content).toBe('Dynamic instructions');
      expect(result[4].content).toEqual([
        {
          type: 'text',
          text: 'Latest',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
    });

    it('keeps Anthropic dynamic instructions attached to the latest user turn during tool follow-up', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: {
            model: 'claude-3-5-sonnet',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('Use the tool'),
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_1',
              name: 'calculator',
              args: { expression: '2+2' },
              type: 'tool_call',
            },
          ],
        }),
        new ToolMessage({
          content: '4',
          name: 'calculator',
          tool_call_id: 'call_1',
        }),
      ]);

      expect(result[1].content).toBe('Dynamic instructions');
      expect(result[2].content).toBe('Use the tool');
      expect((result[3] as AIMessage).tool_calls?.[0]?.id).toBe('call_1');
      expect(result[4].getType()).toBe('tool');
    });

    it('keeps Anthropic stable history cacheable before dynamic tool-follow-up context', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: {
            model: 'claude-3-5-sonnet',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('Earlier'),
        new AIMessage('Earlier assistant response'),
        new HumanMessage('Use the tool'),
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_1',
              name: 'calculator',
              args: { expression: '2+2' },
              type: 'tool_call',
            },
          ],
        }),
        new ToolMessage({
          content: '4',
          name: 'calculator',
          tool_call_id: 'call_1',
        }),
      ]);
      const stableAssistant = result[2].content as TestSystemContentBlock[];

      expect(result[1].content).toBe('Earlier');
      expect(stableAssistant[0]).toMatchObject({
        type: 'text',
        text: 'Earlier assistant response',
        cache_control: { type: 'ephemeral' },
      });
      expect(result[3].content).toBe('Dynamic instructions');
      expect(result[4].content).toBe('Use the tool');
      expect((result[5] as AIMessage).tool_calls?.[0]?.id).toBe('call_1');
      expect(result[6].getType()).toBe('tool');
    });

    it('keeps Anthropic dynamic context on latest no-tool turn after mixed prior turns', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: {
            model: 'claude-3-5-sonnet',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('First turn, no tools'),
        new AIMessage('First assistant response'),
        new HumanMessage('Use the tool'),
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_1',
              name: 'calculator',
              args: { expression: '2+2' },
              type: 'tool_call',
            },
          ],
        }),
        new ToolMessage({
          content: '4',
          name: 'calculator',
          tool_call_id: 'call_1',
        }),
        new AIMessage('4'),
        new HumanMessage('Now answer without tools'),
      ]);
      const toolAnswer = result[6].content as TestSystemContentBlock[];

      expect(result[1].content).toBe('First turn, no tools');
      expect(result[2].content).toBe('First assistant response');
      expect(result[3].content).toBe('Use the tool');
      expect((result[4] as AIMessage).tool_calls?.[0]?.id).toBe('call_1');
      expect(result[5].getType()).toBe('tool');
      expect(toolAnswer[0]).toMatchObject({
        type: 'text',
        text: '4',
        cache_control: { type: 'ephemeral' },
      });
      expect(result[7].content).toBe('Dynamic instructions');
      expect(result[8].content).toEqual([
        {
          type: 'text',
          text: 'Now answer without tools',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
    });

    it('caches stable OpenRouter history before dynamic instructions', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'anthropic/claude-haiku-4.5',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('First'),
        new AIMessage('Stable assistant history'),
        new HumanMessage('Latest'),
      ]);
      const stableHistory = result[2].content as TestSystemContentBlock[];

      expect(result[1].content).toBe('First');
      expect(stableHistory[0]).toMatchObject({
        type: 'text',
        text: 'Stable assistant history',
        cache_control: { type: 'ephemeral' },
      });
      expect(result).toHaveLength(4);
      expect(result[3].content).toEqual([
        { type: 'text', text: 'Dynamic instructions' },
        {
          type: 'text',
          text: 'Latest',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
    });

    it('keeps OpenRouter opening user message before dynamic tool-follow-up context', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'anthropic/claude-haiku-4.5',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('Use the tool'),
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_1',
              name: 'calculator',
              args: { expression: '2+2' },
              type: 'tool_call',
            },
          ],
        }),
        new ToolMessage({
          content: '4',
          name: 'calculator',
          tool_call_id: 'call_1',
        }),
      ]);

      expect(result[1].content).toEqual([
        { type: 'text', text: 'Use the tool' },
        { type: 'text', text: 'Dynamic instructions' },
      ]);
      expect((result[2] as AIMessage).tool_calls?.[0]?.id).toBe('call_1');
      expect(result[3].getType()).toBe('tool');
    });

    it('keeps OpenRouter stable history cacheable before dynamic tool-follow-up context', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'anthropic/claude-haiku-4.5',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('Earlier'),
        new AIMessage('Earlier assistant response'),
        new HumanMessage('Use the tool'),
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_1',
              name: 'calculator',
              args: { expression: '2+2' },
              type: 'tool_call',
            },
          ],
        }),
        new ToolMessage({
          content: '4',
          name: 'calculator',
          tool_call_id: 'call_1',
        }),
      ]);
      const stableAssistant = result[2].content as TestSystemContentBlock[];

      expect(result[1].content).toBe('Earlier');
      expect(stableAssistant[0]).toMatchObject({
        type: 'text',
        text: 'Earlier assistant response',
        cache_control: { type: 'ephemeral' },
      });
      expect(result[3].content).toEqual([
        { type: 'text', text: 'Dynamic instructions' },
        { type: 'text', text: 'Use the tool' },
      ]);
      expect((result[4] as AIMessage).tool_calls?.[0]?.id).toBe('call_1');
      expect(result[5].getType()).toBe('tool');
    });

    it('keeps OpenRouter dynamic context on latest no-tool turn after mixed prior turns', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'anthropic/claude-haiku-4.5',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('First turn, no tools'),
        new AIMessage('First assistant response'),
        new HumanMessage('Use the tool'),
        new AIMessage({
          content: '',
          tool_calls: [
            {
              id: 'call_1',
              name: 'calculator',
              args: { expression: '2+2' },
              type: 'tool_call',
            },
          ],
        }),
        new ToolMessage({
          content: '4',
          name: 'calculator',
          tool_call_id: 'call_1',
        }),
        new AIMessage('4'),
        new HumanMessage('Now answer without tools'),
      ]);
      const toolAnswer = result[6].content as TestSystemContentBlock[];

      expect(result[1].content).toBe('First turn, no tools');
      expect(result[2].content).toBe('First assistant response');
      expect(result[3].content).toBe('Use the tool');
      expect((result[4] as AIMessage).tool_calls?.[0]?.id).toBe('call_1');
      expect(result[5].getType()).toBe('tool');
      expect(toolAnswer[0]).toMatchObject({
        type: 'text',
        text: '4',
        cache_control: { type: 'ephemeral' },
      });
      expect(result).toHaveLength(8);
      expect(result[7].content).toEqual([
        { type: 'text', text: 'Dynamic instructions' },
        {
          type: 'text',
          text: 'Now answer without tools',
          cache_control: { type: 'ephemeral', ttl: '1h' },
        },
      ]);
    });

    it('adds a single OpenRouter body cache point on the tail when there is no dynamic tail', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'google/gemini-3.1-pro-preview',
            promptCache: true,
          },
          instructions: 'Stable instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('First'),
        new HumanMessage('Second'),
      ]);
      const mergedContent = result[1].content as TestSystemContentBlock[];
      expect(result).toHaveLength(2);
      expect(mergedContent[0]).toEqual({ type: 'text', text: 'First' });
      expect(mergedContent[1]).toMatchObject({
        type: 'text',
        text: 'Second',
        cache_control: { type: 'ephemeral', ttl: '1h' },
      });
    });

    it('places OpenRouter user-message summaries after the first stable message', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'google/gemini-3.1-pro-preview',
            promptCache: true,
          },
          instructions: 'Stable instructions',
        },
      });
      ctx.setSummary('Rotating summary', 7);

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('First'),
        new HumanMessage('Second'),
      ]);

      expect(result).toHaveLength(2);
      const blocks = result[1].content as TestSystemContentBlock[];
      expect(blocks[0]).toEqual({ type: 'text', text: 'First' });
      expect('text' in blocks[1] ? blocks[1].text : '').toContain(
        'Rotating summary'
      );
      expect(blocks[2]).toEqual({
        type: 'text',
        text: 'Second',
        cache_control: { type: 'ephemeral', ttl: '1h' },
      });
    });

    it.each([Providers.ANTHROPIC, Providers.OPENROUTER])(
      'places an intra-turn %s checkpoint before an assistant/tool tail',
      async (provider) => {
        const ctx = createBasicContext({
          agentConfig: {
            provider,
            clientOptions: {
              model:
                provider === Providers.ANTHROPIC
                  ? 'claude-haiku-4-5'
                  : 'anthropic/claude-haiku-4.5',
              promptCache: true,
            },
            instructions: 'Stable instructions',
          },
        });
        ctx.setSummary('Intra-turn checkpoint', 7, {
          precedesMessages: true,
        });

        const result = await ctx.systemRunnable!.invoke([
          new AIMessage({
            content: '',
            tool_calls: [
              { id: 'call_1', name: 'calculator', args: { value: 2 } },
            ],
          }),
          new ToolMessage({
            content: '4',
            name: 'calculator',
            tool_call_id: 'call_1',
          }),
        ]);

        expect(JSON.stringify(result[1].content)).toContain(
          'Intra-turn checkpoint'
        );
        expect((result[2] as AIMessage).tool_calls?.[0]?.id).toBe('call_1');
        expect(result[3].getType()).toBe('tool');
      }
    );

    it('does not insert an Anthropic checkpoint between a native call and result', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: {
            model: 'claude-haiku-4-5',
            promptCache: true,
          },
          instructions: 'Stable instructions',
        },
      });
      ctx.setSummary('Intra-turn checkpoint', 7, {
        precedesMessages: true,
      });

      const result = await ctx.systemRunnable!.invoke([
        new AIMessage({
          content: [
            { type: 'tool_use', id: 'call_1', name: 'search', input: {} },
          ],
        }),
        new HumanMessage({
          content: [
            {
              type: 'tool_result',
              tool_use_id: 'call_1',
              content: 'result',
            },
          ],
        }),
      ]);

      expect(JSON.stringify(result[1].content)).toContain(
        'Intra-turn checkpoint'
      );
      expect(result[2].getType()).toBe('ai');
      expect(result[3].getType()).toBe('human');
    });

    it('preserves the Bedrock system cache point through message cache-control pass', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.BEDROCK,
          clientOptions: {
            model: 'anthropic.claude-sonnet-4-5-20250929-v1:0',
            promptCache: true,
          },
          instructions: 'Stable instructions',
          additional_instructions: 'Dynamic instructions',
        },
      });

      const result = await ctx.systemRunnable!.invoke([
        new HumanMessage('Hello'),
      ]);
      // The graph applies the same resolved TTL it stamped on the system
      // checkpoint, so the 1h system cachePoint is preserved (normalized to 1h).
      const finalMessages = addBedrockCacheControl(result, '1h');
      expect(finalMessages[0].content).toEqual([
        { type: 'text', text: 'Stable instructions' },
        { cachePoint: { type: 'default', ttl: '1h' } },
      ]);
    });
  });

  describe('System Runnable - Stale Flag', () => {
    it('rebuilds when marked stale via markToolsAsDiscovered', () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'deferred_tool',
          {
            name: 'deferred_tool',
            description: 'A deferred code-only tool',
            allowed_callers: ['code_execution'],
            defer_loading: true,
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: { instructions: 'Test', toolRegistry },
      });

      const firstRunnable = ctx.systemRunnable;
      const hasNew = ctx.markToolsAsDiscovered(['deferred_tool']);
      expect(hasNew).toBe(true);

      const secondRunnable = ctx.systemRunnable;
      expect(secondRunnable).not.toBe(firstRunnable);
    });

    it('does not rebuild when discovering already-known tools', () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'tool1',
          {
            name: 'tool1',
            description: 'Tool 1',
            allowed_callers: ['code_execution'],
            defer_loading: true,
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: { instructions: 'Test', toolRegistry },
      });

      ctx.markToolsAsDiscovered(['tool1']);
      const firstRunnable = ctx.systemRunnable;

      const hasNew = ctx.markToolsAsDiscovered(['tool1']);
      expect(hasNew).toBe(false);

      const secondRunnable = ctx.systemRunnable;
      expect(secondRunnable).toBe(firstRunnable);
    });
  });

  describe('addToolDefinitions', () => {
    const definition = (name: string): t.LCTool => ({
      name,
      description: `Runs ${name}.`,
    });
    const boundNames = (ctx: AgentContext): string[] =>
      (ctx.getToolsForBinding() as t.GenericTool[]).map(({ name }) => name);

    it('counts an added tool in the budget of the next call', async () => {
      const ctx = createBasicContext({
        agentConfig: { toolDefinitions: [definition('configured')] },
        tokenCounter: () => 10,
      });
      await ctx.tokenCalculationPromise;
      const before = ctx.toolSchemaTokens;

      ctx.addToolDefinitions([definition('extra')]);
      await ctx.tokenCalculationPromise;

      expect(ctx.toolSchemaTokens).toBe(before * 2);
      expect(Object.keys(ctx.toolTokenCounts ?? {})).toEqual([
        'configured',
        'extra',
      ]);
    });

    it('leaves the host registry alone and returns to it on reset', () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        ['configured', definition('configured')],
      ]);
      const toolDefinitions = [definition('configured')];
      const ctx = createBasicContext({
        agentConfig: { toolDefinitions, toolRegistry },
      });
      ctx.addToolDefinitions([definition('first')]);
      ctx.addToolDefinitions([definition('second')]);

      expect([...ctx.toolRegistry!.keys()]).toEqual([
        'configured',
        'first',
        'second',
      ]);
      expect([...toolRegistry.keys()]).toEqual(['configured']);
      expect(toolDefinitions).toHaveLength(1);

      ctx.reset();
      expect(ctx.toolRegistry).toBe(toolRegistry);
      expect(ctx.getToolAdditions().size).toBe(0);
      expect(boundNames(ctx)).toEqual(['configured']);
    });

    it('accepts a tool the host registered before returning it', () => {
      const toolRegistry: t.LCToolRegistry = new Map();
      const ctx = createBasicContext({
        agentConfig: {
          toolDefinitions: [definition('configured')],
          toolRegistry,
        },
      });
      ctx.addToolDefinitions([definition('first')]);
      toolRegistry.set('extra', {
        ...definition('extra'),
        defer_loading: true,
      });
      ctx.addToolDefinitions([definition('extra')]);

      expect(boundNames(ctx)).toEqual(['configured', 'first']);
      ctx.markToolsAsDiscovered(['extra']);
      expect(boundNames(ctx)).toEqual(['configured', 'first', 'extra']);
    });

    it('skips names taken by in-process tools', () => {
      const ctx = createBasicContext({
        agentConfig: {
          toolDefinitions: [definition('configured')],
          tools: [createMockTool('instance')],
        },
        toolExecution: { engine: 'local' },
      });
      ctx.graphTools = [createMockTool('lc_transfer_to_peer')];
      ctx.addToolDefinitions(
        ['instance', 'lc_transfer_to_peer', 'read_file', 'extra'].map(
          definition
        )
      );

      expect([...ctx.getToolAdditions().keys()]).toEqual(['extra']);
    });

    it.each<[string, unknown]>([
      ['OpenAI', { type: 'function', function: { name: 'taken' } }],
      ['Bedrock', { toolSpec: { name: 'taken' } }],
      [
        'Google',
        { functionDeclarations: [{ name: 'other' }, { name: 'taken' }] },
      ],
    ])('skips names taken by a tool in the %s shape', (_shape, tool) => {
      const ctx = createBasicContext({
        agentConfig: {
          toolDefinitions: [definition('configured')],
          tools: [tool] as t.GraphTools,
        },
      });
      ctx.addToolDefinitions(['taken', 'extra'].map(definition));

      expect([...ctx.getToolAdditions().keys()]).toEqual(['extra']);
    });

    it('does nothing for an agent that is not event-driven', () => {
      const ctx = createBasicContext({
        agentConfig: { tools: [createMockTool('instance')] },
      });
      ctx.addToolDefinitions([definition('extra')]);

      expect(ctx.toolDefinitions).toBeUndefined();
      expect(boundNames(ctx)).toEqual(['instance']);
    });

    it('returns the same list when nothing was added', () => {
      const ctx = createBasicContext({
        agentConfig: { toolDefinitions: [definition('configured')] },
      });
      const tools = ctx.getToolsForBinding();
      expect(ctx.orderToolAdditionsLast(tools)).toBe(tools);
    });
  });

  describe('markToolsAsDiscovered', () => {
    it('returns true when new tools are discovered', () => {
      const ctx = createBasicContext();
      const result = ctx.markToolsAsDiscovered(['tool1', 'tool2']);
      expect(result).toBe(true);
      expect(ctx.discoveredToolNames.has('tool1')).toBe(true);
      expect(ctx.discoveredToolNames.has('tool2')).toBe(true);
    });

    it('returns false when all tools already discovered', () => {
      const ctx = createBasicContext();
      ctx.markToolsAsDiscovered(['tool1']);
      const result = ctx.markToolsAsDiscovered(['tool1']);
      expect(result).toBe(false);
    });

    it('returns true if at least one tool is new', () => {
      const ctx = createBasicContext();
      ctx.markToolsAsDiscovered(['tool1']);
      const result = ctx.markToolsAsDiscovered(['tool1', 'tool2']);
      expect(result).toBe(true);
      expect(ctx.discoveredToolNames.size).toBe(2);
    });

    it('handles empty array gracefully', () => {
      const ctx = createBasicContext();
      const result = ctx.markToolsAsDiscovered([]);
      expect(result).toBe(false);
    });
  });

  describe('buildProgrammaticOnlyToolsInstructions', () => {
    it('omits programmatic guidance when no runner is available', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolRegistry: new Map([
            [
              'programmatic_tool',
              {
                name: 'programmatic_tool',
                allowed_callers: ['code_execution'],
              },
            ],
          ]),
        },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      expect(result[0].content).toBe('Base');
    });

    it('includes code_execution-only tools in system message', async () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'programmatic_tool',
          {
            name: 'programmatic_tool',
            description: 'Only callable via code execution',
            allowed_callers: ['code_execution'],
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [{ name: Constants.BASH_PROGRAMMATIC_TOOL_CALLING }],
          toolRegistry,
        },
      });

      const runnable = ctx.systemRunnable;
      expect(runnable).toBeDefined();
      const result = await runnable!.invoke([]);
      expect(result[0].content).toContain('run_tools_with_bash');
      expect(result[0].content).not.toContain('run_tools_with_code');
    });

    it('uses Python PTC guidance when only run_tools_with_code is available', async () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'programmatic_tool',
          {
            name: 'programmatic_tool',
            description: 'Only callable via code execution',
            allowed_callers: ['code_execution'],
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [{ name: Constants.PROGRAMMATIC_TOOL_CALLING }],
          toolRegistry,
        },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      expect(result[0].content).toContain('run_tools_with_code');
      expect(result[0].content).toContain('Python code');
      expect(result[0].content).not.toContain('run_tools_with_bash');
    });

    it.each([
      [Constants.BASH_PROGRAMMATIC_TOOL_CALLING, 'Bash'],
      [Constants.PROGRAMMATIC_TOOL_CALLING, 'Python'],
    ])('shows sandbox names for %s', async (runnerName, runtime) => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [{ name: runnerName }],
          toolRegistry: new Map([
            [
              'stub_echo_mcp_hypen-server',
              {
                name: 'stub_echo_mcp_hypen-server',
                allowed_callers: ['code_execution'],
              },
            ],
            [
              'both_mcp_my-server',
              {
                name: 'both_mcp_my-server',
                allowed_callers: ['direct', 'code_execution'],
              },
            ],
            ['direct_only', { name: 'direct_only' }],
          ]),
        },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      const content = String(result[0].content);
      expect(content).toContain(
        'Use sandbox names in both code and `tool_manifest`'
      );
      expect(content).toContain(
        `\`stub_echo_mcp_hypen-server\`: ${runtime} \`stub_echo_mcp_hypen_server\``
      );
      expect(content).toContain(
        `\`both_mcp_my-server\`: ${runtime} \`both_mcp_my_server\``
      );
      expect(content).toContain(
        'registered names are also accepted in `tool_manifest`'
      );
    });

    it.each([
      [Constants.BASH_PROGRAMMATIC_TOOL_CALLING, 'Bash', 'code_execution'],
      [Constants.PROGRAMMATIC_TOOL_CALLING, 'Python', 'code_execution'],
      [Constants.BASH_PROGRAMMATIC_TOOL_CALLING, 'Bash', 'direct'],
      [Constants.PROGRAMMATIC_TOOL_CALLING, 'Python', 'direct'],
    ] as const)(
      'uses registered manifests for %s (%s, other caller: %s)',
      async (runnerName, runtime, otherCaller) => {
        const registeredName = 'delete_record_mcp_prod-server';
        const sandboxName = 'delete_record_mcp_prod_server';
        const ctx = createBasicContext({
          agentConfig: {
            toolDefinitions: [{ name: runnerName }],
            toolRegistry: new Map([
              [
                registeredName,
                {
                  name: registeredName,
                  allowed_callers: ['code_execution'],
                },
              ],
              [
                sandboxName,
                {
                  name: sandboxName,
                  allowed_callers: [otherCaller],
                },
              ],
            ]),
          },
        });

        const content = String(
          (await ctx.systemRunnable!.invoke([]))[0].content
        );
        expect(content).toContain(
          'For colliding sandbox names, use registered names in `tool_manifest` and sandbox names in code. Select only one tool per sandbox name'
        );
        expect(content).toContain(
          `- \`${registeredName}\`: ${runtime} code \`${sandboxName}\``
        );
        expect(content).not.toContain(
          `- \`${registeredName}\`: ${runtime} \`${sandboxName}\``
        );
        expect(content).not.toContain(
          'Use sandbox names in both code and `tool_manifest`'
        );
      }
    );

    it('makes mixed direct and programmatic caller boundaries explicit', async () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'direct_tool',
          {
            name: 'direct_tool',
            description: 'Direct callable',
            allowed_callers: ['direct'],
          },
        ],
        [
          'both_tool',
          {
            name: 'both_tool',
            description: 'Both direct and code',
            allowed_callers: ['direct', 'code_execution'],
          },
        ],
        [
          'programmatic_only_tool',
          {
            name: 'programmatic_only_tool',
            description: 'Programmatic only',
            allowed_callers: ['code_execution'],
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [{ name: Constants.BASH_PROGRAMMATIC_TOOL_CALLING }],
          toolRegistry,
        },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      const content = String(result[0].content);
      expect(content).toContain(
        'Only these tools may be invoked inside `run_tools_with_bash`: `both_tool`, `programmatic_only_tool`.'
      );
      expect(content).toContain(
        'Call these tools directly; never list them in the `tool_manifest` or reference them inside `run_tools_with_bash`: `direct_tool`.'
      );
      expect(content).toContain(
        'the manifest is validated before execution starts'
      );
      expect(content).toContain('### Programmatic-Only Tools');
    });

    it('uses the Cloudflare runner effective registry in guidance', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolRegistry: new Map([
            [
              'host_code_tool',
              {
                name: 'host_code_tool',
                allowed_callers: ['code_execution'],
              },
            ],
          ]),
        },
        toolExecution: {
          engine: 'cloudflare-sandbox',
          cloudflare: {
            sandbox: {
              exec: async () => ({ exitCode: 0, stdout: '', stderr: '' }),
              readFile: async () => '',
              writeFile: async () => undefined,
              mkdir: async () => undefined,
              listFiles: async () => [],
              deleteFile: async () => undefined,
            },
          },
        },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      const content = String(result[0].content);
      expect(content).toContain('`read_file`');
      expect(content).not.toContain('`host_code_tool`');
    });

    it('uses executable registry guidance for a directly bound graph runner', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          graphTools: [
            createMockTool(Constants.PROGRAMMATIC_TOOL_CALLING),
            createMockTool('executable_tool'),
          ],
          toolDefinitions: [
            {
              name: 'event_schema_tool',
              allowed_callers: ['code_execution'],
            },
          ],
          toolRegistry: new Map([
            [
              'executable_tool',
              {
                name: 'executable_tool',
                allowed_callers: ['code_execution'],
              },
            ],
          ]),
        },
      });

      const content = String((await ctx.systemRunnable!.invoke([]))[0].content);
      expect(content).toContain('`executable_tool`');
      expect(content).not.toContain('`event_schema_tool`');
    });

    it('uses executable guidance for an explicitly overridden local runner', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [
            { name: Constants.PROGRAMMATIC_TOOL_CALLING },
            {
              name: 'event_schema_tool',
              allowed_callers: ['code_execution'],
            },
          ],
          toolRegistry: new Map([
            [
              'executable_tool',
              {
                name: 'executable_tool',
                allowed_callers: ['code_execution'],
              },
            ],
          ]),
        },
        toolExecution: {
          engine: 'local',
          local: { includeCodingTools: false },
        },
      });

      const content = String((await ctx.systemRunnable!.invoke([]))[0].content);
      expect(content).toContain(
        'Only these tools may be invoked inside `run_tools_with_code`: none.'
      );
      expect(content).not.toContain('`executable_tool`');
      expect(content).not.toContain('`event_schema_tool`');
    });

    it('keeps a Cloudflare runner outside the coding allowlist event-dispatched', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [
            { name: Constants.PROGRAMMATIC_TOOL_CALLING },
            {
              name: 'event_schema_tool',
              allowed_callers: ['code_execution'],
            },
          ],
        },
        toolExecution: {
          engine: 'cloudflare-sandbox',
          cloudflare: {
            codingToolNames: [Constants.BASH_TOOL],
            sandbox: {
              exec: async () => ({ exitCode: 0, stdout: '', stderr: '' }),
              readFile: async () => '',
              writeFile: async () => undefined,
              mkdir: async () => undefined,
              listFiles: async () => [],
              deleteFile: async () => undefined,
            },
          },
        },
      });

      const content = String((await ctx.systemRunnable!.invoke([]))[0].content);
      expect(content).toContain(
        'Only these tools may be invoked inside `run_tools_with_code`: `event_schema_tool`.'
      );
    });

    it('keeps direct and event runner capability guidance separate', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          graphTools: [
            createMockTool(Constants.PROGRAMMATIC_TOOL_CALLING),
            createMockTool('executable_tool'),
          ],
          toolDefinitions: [
            { name: Constants.BASH_PROGRAMMATIC_TOOL_CALLING },
            {
              name: 'event_schema_tool',
              allowed_callers: ['code_execution'],
            },
          ],
          toolRegistry: new Map([
            [
              'executable_tool',
              {
                name: 'executable_tool',
                allowed_callers: ['code_execution'],
              },
            ],
          ]),
        },
      });

      const content = String((await ctx.systemRunnable!.invoke([]))[0].content);
      expect(content).toContain('### Direct programmatic runners');
      expect(content).toContain(
        'Only these tools may be invoked inside `run_tools_with_code`: `executable_tool`.'
      );
      expect(content).toContain('### Event-dispatched programmatic runners');
      expect(content).toContain(
        'Only these tools may be invoked inside `run_tools_with_bash`: `event_schema_tool`, `executable_tool`.'
      );
    });

    it('recognizes auto-bound local programmatic runners', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolRegistry: new Map([
            [
              'host_code_tool',
              {
                name: 'host_code_tool',
                allowed_callers: ['code_execution'],
              },
            ],
          ]),
        },
        toolExecution: { engine: 'local' },
      });

      const result = await ctx.systemRunnable!.invoke([]);
      const content = String(result[0].content);
      expect(content).toContain('inside `run_tools_with_bash`');
      expect(content).toContain('or `run_tools_with_code`');
      expect(content).toContain('`write_file`');
      expect(content).not.toContain('`host_code_tool`');
    });

    it('describes the Bash default for an auto-bound code runner', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [
            { name: Constants.PROGRAMMATIC_TOOL_CALLING },
            {
              name: Constants.BASH_TOOL,
              allowed_callers: ['code_execution'],
            },
          ],
          toolRegistry: new Map([
            [
              Constants.BASH_TOOL,
              {
                name: Constants.BASH_TOOL,
                allowed_callers: ['code_execution'],
              },
            ],
          ]),
        },
        toolExecution: {
          engine: 'local',
          local: { includeCodingTools: false },
        },
      });

      const content = String((await ctx.systemRunnable!.invoke([]))[0].content);
      expect(content).toContain('Bash code by default');
      expect(content).toContain('`lang: "py"`');
    });

    it('emits direct-only guidance when the allowlist is empty', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [{ name: Constants.PROGRAMMATIC_TOOL_CALLING }],
          toolRegistry: new Map([
            [
              'direct_tool',
              { name: 'direct_tool', allowed_callers: ['direct'] },
            ],
          ]),
        },
      });

      const content = String((await ctx.systemRunnable!.invoke([]))[0].content);
      expect(content).toContain(
        'Only these tools may be invoked inside `run_tools_with_code`: none.'
      );
      expect(content).toContain('`direct_tool`');
    });

    it('preserves definition-only boundaries for a locally replaced runner', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [
            { name: Constants.PROGRAMMATIC_TOOL_CALLING },
            { name: 'event_direct_tool', allowed_callers: ['direct'] },
          ],
        },
        toolExecution: {
          engine: 'local',
          local: { includeCodingTools: false },
        },
      });

      const content = String((await ctx.systemRunnable!.invoke([]))[0].content);
      expect(content).toContain(
        'Only these tools may be invoked inside `run_tools_with_code`: none.'
      );
      expect(content).toContain(
        'Call these tools directly; never list them in the `tool_manifest`'
      );
      expect(content).toContain('`event_direct_tool`');
    });

    it('omits deferred programmatic runners until discovery', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [
            {
              name: Constants.PROGRAMMATIC_TOOL_CALLING,
              defer_loading: true,
            },
          ],
          toolRegistry: new Map([
            [
              'direct_tool',
              { name: 'direct_tool', allowed_callers: ['direct'] },
            ],
          ]),
        },
      });

      expect(String((await ctx.systemRunnable!.invoke([]))[0].content)).toBe(
        'Base'
      );

      ctx.markToolsAsDiscovered([Constants.PROGRAMMATIC_TOOL_CALLING]);

      expect(
        String((await ctx.systemRunnable!.invoke([]))[0].content)
      ).toContain('inside `run_tools_with_code`');
    });

    it('omits programmatic runners that are not direct-callable', async () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base',
          toolDefinitions: [
            {
              name: Constants.PROGRAMMATIC_TOOL_CALLING,
              allowed_callers: ['code_execution'],
            },
          ],
          toolRegistry: new Map([
            [
              'direct_tool',
              { name: 'direct_tool', allowed_callers: ['direct'] },
            ],
          ]),
        },
      });

      expect(String((await ctx.systemRunnable!.invoke([]))[0].content)).toBe(
        'Base'
      );
    });

    it('excludes deferred code_execution-only tools until discovered', () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'deferred_code_tool',
          {
            name: 'deferred_code_tool',
            description: 'Deferred and code-only',
            allowed_callers: ['code_execution'],
            defer_loading: true,
          },
        ],
        [
          'immediate_code_tool',
          {
            name: 'immediate_code_tool',
            description: 'Immediate and code-only',
            allowed_callers: ['code_execution'],
            defer_loading: false,
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: { instructions: 'Base', toolRegistry },
      });

      const firstRunnable = ctx.systemRunnable;
      expect(firstRunnable).toBeDefined();

      ctx.markToolsAsDiscovered(['deferred_code_tool']);

      const secondRunnable = ctx.systemRunnable;
      expect(secondRunnable).not.toBe(firstRunnable);
    });
  });

  describe('getToolsForBinding', () => {
    it('returns all tools when no toolRegistry', () => {
      const tools = [createMockTool('tool1'), createMockTool('tool2')];
      const ctx = createBasicContext({ agentConfig: { tools } });
      const result = ctx.getToolsForBinding();
      expect(result).toEqual(tools);
    });

    it('excludes code_execution-only tools', () => {
      const tools = [
        createMockTool('direct_tool'),
        createMockTool('code_only_tool'),
      ];
      const toolRegistry: t.LCToolRegistry = new Map([
        ['direct_tool', { name: 'direct_tool', allowed_callers: ['direct'] }],
        [
          'code_only_tool',
          { name: 'code_only_tool', allowed_callers: ['code_execution'] },
        ],
      ]);

      const ctx = createBasicContext({ agentConfig: { tools, toolRegistry } });
      const result = ctx.getToolsForBinding();
      expect(result?.length).toBe(1);
      expect((result?.[0] as t.GenericTool).name).toBe('direct_tool');
    });

    it('excludes deferred tools until discovered', () => {
      const tools = [
        createMockTool('immediate_tool'),
        createMockTool('deferred_tool'),
      ];
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'immediate_tool',
          {
            name: 'immediate_tool',
            allowed_callers: ['direct'],
            defer_loading: false,
          },
        ],
        [
          'deferred_tool',
          {
            name: 'deferred_tool',
            allowed_callers: ['direct'],
            defer_loading: true,
          },
        ],
      ]);

      const ctx = createBasicContext({ agentConfig: { tools, toolRegistry } });

      let result = ctx.getToolsForBinding();
      expect(result?.length).toBe(1);
      expect((result?.[0] as t.GenericTool).name).toBe('immediate_tool');

      ctx.markToolsAsDiscovered(['deferred_tool']);
      result = ctx.getToolsForBinding();
      expect(result?.length).toBe(2);
    });

    it('includes tools with both direct and code_execution callers', () => {
      const tools = [createMockTool('hybrid_tool')];
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'hybrid_tool',
          {
            name: 'hybrid_tool',
            allowed_callers: ['direct', 'code_execution'],
          },
        ],
      ]);

      const ctx = createBasicContext({ agentConfig: { tools, toolRegistry } });
      const result = ctx.getToolsForBinding();
      expect(result?.length).toBe(1);
    });

    it('defaults to direct when allowed_callers not specified', () => {
      const tools = [createMockTool('default_tool')];
      const toolRegistry: t.LCToolRegistry = new Map([
        ['default_tool', { name: 'default_tool' }],
      ]);

      const ctx = createBasicContext({ agentConfig: { tools, toolRegistry } });
      const result = ctx.getToolsForBinding();
      expect(result?.length).toBe(1);
    });

    it('applies registry caller overrides to event-driven model binding', () => {
      const ctx = createBasicContext({
        agentConfig: {
          toolDefinitions: [
            {
              name: 'event_tool',
              description: 'Model-facing schema',
            },
          ],
          toolRegistry: new Map([
            [
              'event_tool',
              {
                name: 'event_tool',
                allowed_callers: ['code_execution'],
              },
            ],
          ]),
        },
      });

      expect(ctx.getToolsForBinding()).toEqual([]);
      expect(ctx.getCallerCapabilityProjectionSnapshot()).toMatchObject({
        directToolNames: [],
        codeExecutionToolNames: ['event_tool'],
      });
    });

    it('exposes effective defer metadata for provider cache partitioning', () => {
      const ctx = createBasicContext({
        agentConfig: {
          toolDefinitions: [
            {
              name: 'event_tool',
              defer_loading: true,
            },
          ],
          toolRegistry: new Map([
            [
              'event_tool',
              {
                name: 'event_tool',
                defer_loading: false,
              },
            ],
          ]),
        },
      });

      expect(ctx.getEffectiveToolDefinitions()).toEqual([
        {
          name: 'event_tool',
          allowed_callers: undefined,
          defer_loading: false,
        },
      ]);
    });
  });

  describe('Token Accounting', () => {
    const mockTokenCounter = (msg: { content: unknown }): number => {
      const content =
        typeof msg.content === 'string'
          ? msg.content
          : JSON.stringify(msg.content);
      return content.length;
    };

    it('counts system message tokens on first access', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Hello' },
        tokenCounter: mockTokenCounter,
      });

      ctx.initializeSystemRunnable();
      expect(ctx.instructionTokens).toBeGreaterThan(0);
    });

    it('updates token count when system message changes', () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'code_tool',
          {
            name: 'code_tool',
            description: 'A tool with a long description that adds tokens',
            allowed_callers: ['code_execution'],
            defer_loading: true,
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Short',
          toolRegistry,
          toolDefinitions: [{ name: Constants.PROGRAMMATIC_TOOL_CALLING }],
        },
        tokenCounter: mockTokenCounter,
      });

      ctx.initializeSystemRunnable();
      const initialTokens = ctx.instructionTokens;

      ctx.markToolsAsDiscovered(['code_tool']);
      void ctx.systemRunnable;

      expect(ctx.instructionTokens).toBeGreaterThan(initialTokens);
    });

    it('ignores a cached toolSchemaTokens total once the local allowlist removes tools', async () => {
      const defs: t.LCTool[] = ['read_file', 'bash_tool'].map((name) => ({
        name,
        description: name,
        parameters: { type: 'object', properties: {} },
      }));
      const toolExecution: t.ToolExecutionConfig = {
        engine: 'local',
        local: { codingToolNames: ['read_file'] },
      };
      const filtered = createBasicContext({
        agentConfig: { toolDefinitions: defs, toolSchemaTokens: 99999 },
        tokenCounter: mockTokenCounter,
        toolExecution,
      });
      const unfiltered = createBasicContext({
        agentConfig: { toolDefinitions: defs, toolSchemaTokens: 99999 },
        tokenCounter: mockTokenCounter,
      });
      await filtered.tokenCalculationPromise;
      await unfiltered.tokenCalculationPromise;
      expect(filtered.toolSchemaTokens).not.toBe(99999);
      expect(unfiltered.toolSchemaTokens).toBe(99999);
    });

    it('keeps the cached total when a retained tool is a native schema the recount cannot measure', async () => {
      const nativeSearch = {
        type: 'function',
        function: { name: 'web_search', parameters: {} },
      } as unknown as t.GenericTool;
      const ctx = createBasicContext({
        agentConfig: {
          tools: [createMockTool('bash_tool'), nativeSearch],
          toolSchemaTokens: 99999,
        },
        tokenCounter: mockTokenCounter,
        toolExecution: {
          engine: 'local',
          local: { codingToolNames: ['read_file'] },
        },
      });
      await ctx.tokenCalculationPromise;
      expect(ctx.toolSchemaTokens).toBe(99999);
    });

    it('excludes deferred-undiscovered toolDefinitions from toolSchemaTokens', async () => {
      const activeDef: t.LCTool = {
        name: 'active_tool',
        description: 'Always loaded',
        parameters: { type: 'object', properties: {} },
      };
      const deferredDef: t.LCTool = {
        name: 'deferred_tool',
        description: 'Loaded via tool search',
        parameters: { type: 'object', properties: {} },
        defer_loading: true,
      };

      const ctxBase = createBasicContext({
        agentConfig: { toolDefinitions: [activeDef] },
        tokenCounter: mockTokenCounter,
      });
      const ctxWithDeferred = createBasicContext({
        agentConfig: { toolDefinitions: [activeDef, deferredDef] },
        tokenCounter: mockTokenCounter,
      });

      await ctxBase.tokenCalculationPromise;
      await ctxWithDeferred.tokenCalculationPromise;

      expect(ctxWithDeferred.toolSchemaTokens).toBe(ctxBase.toolSchemaTokens);
    });

    it('counts OpenRouter dynamic instructions outside the system message', () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'google/gemini-3.1-pro-preview',
            promptCache: true,
          },
          instructions: 'Stable',
          additional_instructions: 'Dynamic tail',
        },
        tokenCounter: mockTokenCounter,
      });

      ctx.initializeSystemRunnable();

      expect(ctx.systemMessageTokens).toBeGreaterThan(0);
      expect(ctx.dynamicInstructionTokens).toBeGreaterThan(0);
      expect(ctx.instructionTokens).toBe(
        ctx.systemMessageTokens + ctx.dynamicInstructionTokens
      );
      expect(ctx.getTokenBudgetBreakdown().dynamicInstructionTokens).toBe(
        ctx.dynamicInstructionTokens
      );
    });

    it('clears OpenRouter dynamic instruction tokens when no prompt remains', () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.OPENROUTER,
          clientOptions: {
            model: 'google/gemini-3.1-pro-preview',
            promptCache: true,
          },
          instructions: 'Stable instructions',
        },
        tokenCounter: mockTokenCounter,
      });

      ctx.setInitialSummary('Volatile summary', 8);
      ctx.initializeSystemRunnable();
      expect(ctx.dynamicInstructionTokens).toBeGreaterThan(0);

      ctx.instructions = undefined;
      ctx.clearSummary();
      ctx.initializeSystemRunnable();

      expect(ctx.systemRunnable).toBeUndefined();
      expect(ctx.systemMessageTokens).toBe(0);
      expect(ctx.dynamicInstructionTokens).toBe(0);
      expect(ctx.instructionTokens).toBe(0);
    });

    it('excludes programmatic-only toolDefinitions from toolSchemaTokens', async () => {
      // getEventDrivenToolsForBinding excludes definitions whose
      // allowed_callers omit 'direct'. Accounting must mirror that — a
      // programmatic-only definition is never bound to the model and
      // shouldn't inflate toolSchemaTokens.
      const activeDef: t.LCTool = {
        name: 'active_tool',
        description: 'Always loaded',
        parameters: { type: 'object', properties: {} },
      };
      const programmaticDef: t.LCTool = {
        name: 'programmatic_tool',
        description: 'Only callable via code execution',
        parameters: { type: 'object', properties: {} },
        allowed_callers: ['code_execution'],
      };

      const ctxBase = createBasicContext({
        agentConfig: { toolDefinitions: [activeDef] },
        tokenCounter: mockTokenCounter,
      });
      const ctxWithProgrammatic = createBasicContext({
        agentConfig: { toolDefinitions: [activeDef, programmaticDef] },
        tokenCounter: mockTokenCounter,
      });

      await ctxBase.tokenCalculationPromise;
      await ctxWithProgrammatic.tokenCalculationPromise;

      expect(ctxWithProgrammatic.toolSchemaTokens).toBe(
        ctxBase.toolSchemaTokens
      );
    });

    it('excludes deferred-undiscovered instance tools from toolSchemaTokens', async () => {
      const activeTool = createMockTool('active_tool');
      const deferredTool = createMockTool('deferred_tool');
      const programmaticTool = createMockTool('programmatic_tool');
      const toolRegistry: t.LCToolRegistry = new Map([
        ['active_tool', { name: 'active_tool' }],
        ['deferred_tool', { name: 'deferred_tool', defer_loading: true }],
        [
          'programmatic_tool',
          {
            name: 'programmatic_tool',
            allowed_callers: ['code_execution'],
          },
        ],
      ]);

      const ctxBase = createBasicContext({
        agentConfig: { tools: [activeTool], toolRegistry },
        tokenCounter: mockTokenCounter,
      });
      const ctxWithExcluded = createBasicContext({
        agentConfig: {
          tools: [activeTool, deferredTool, programmaticTool],
          toolRegistry,
        },
        tokenCounter: mockTokenCounter,
      });

      await ctxBase.tokenCalculationPromise;
      await ctxWithExcluded.tokenCalculationPromise;

      expect(ctxWithExcluded.toolSchemaTokens).toBe(ctxBase.toolSchemaTokens);
    });

    it('includes deferred instance tools once discovered via discoveredTools input', async () => {
      const tools = [createMockTool('deferred_tool')];
      const toolRegistry: t.LCToolRegistry = new Map([
        ['deferred_tool', { name: 'deferred_tool', defer_loading: true }],
      ]);

      const ctxUndiscovered = createBasicContext({
        agentConfig: { tools, toolRegistry },
        tokenCounter: mockTokenCounter,
      });
      const ctxDiscovered = createBasicContext({
        agentConfig: {
          tools,
          toolRegistry,
          discoveredTools: ['deferred_tool'],
        },
        tokenCounter: mockTokenCounter,
      });

      await ctxUndiscovered.tokenCalculationPromise;
      await ctxDiscovered.tokenCalculationPromise;

      expect(ctxUndiscovered.toolSchemaTokens).toBe(0);
      expect(ctxDiscovered.toolSchemaTokens).toBeGreaterThan(0);
    });

    it('does not filter instance tools in event-driven mode (matches getEventDrivenToolsForBinding)', async () => {
      // In event-driven mode, getEventDrivenToolsForBinding appends
      // `this.tools` UNFILTERED. Accounting must do the same — otherwise we
      // under-count and risk exceeding the model's context budget.
      const activeDef: t.LCTool = {
        name: 'active_def',
        description: 'Always loaded',
        parameters: { type: 'object', properties: {} },
      };
      const nativeTool = createMockTool('native_tool');
      // Registry marks the native tool as deferred-undiscovered. In the
      // non-event-driven path this would exclude it; in event-driven mode
      // it is still bound and must still be counted.
      const toolRegistry: t.LCToolRegistry = new Map([
        ['native_tool', { name: 'native_tool', defer_loading: true }],
      ]);

      const ctxWithoutNative = createBasicContext({
        agentConfig: {
          toolDefinitions: [activeDef],
          toolRegistry,
        },
        tokenCounter: mockTokenCounter,
      });
      const ctxWithNative = createBasicContext({
        agentConfig: {
          toolDefinitions: [activeDef],
          tools: [nativeTool],
          toolRegistry,
        },
        tokenCounter: mockTokenCounter,
      });

      await ctxWithoutNative.tokenCalculationPromise;
      await ctxWithNative.tokenCalculationPromise;

      expect(ctxWithNative.toolSchemaTokens).toBeGreaterThan(
        ctxWithoutNative.toolSchemaTokens
      );
    });

    it('includes deferred toolDefinitions once discovered via discoveredTools input', async () => {
      const toolDefinitions: t.LCTool[] = [
        {
          name: 'deferred_tool',
          description: 'Loaded via tool search',
          parameters: { type: 'object', properties: {} },
          defer_loading: true,
        },
      ];

      const ctxUndiscovered = createBasicContext({
        agentConfig: { toolDefinitions },
        tokenCounter: mockTokenCounter,
      });
      const ctxDiscovered = createBasicContext({
        agentConfig: { toolDefinitions, discoveredTools: ['deferred_tool'] },
        tokenCounter: mockTokenCounter,
      });

      await ctxUndiscovered.tokenCalculationPromise;
      await ctxDiscovered.tokenCalculationPromise;

      expect(ctxUndiscovered.toolSchemaTokens).toBe(0);
      expect(ctxDiscovered.toolSchemaTokens).toBeGreaterThan(0);
    });

    it('getTokenBudgetBreakdown toolCount excludes deferred-undiscovered toolDefinitions', () => {
      const toolDefinitions: t.LCTool[] = [
        {
          name: 'active',
          parameters: { type: 'object', properties: {} },
        },
        {
          name: 'deferred',
          defer_loading: true,
          parameters: { type: 'object', properties: {} },
        },
      ];

      const ctx = createBasicContext({ agentConfig: { toolDefinitions } });

      expect(ctx.getTokenBudgetBreakdown().toolCount).toBe(1);
    });

    it('getTokenBudgetBreakdown toolCount excludes deferred-undiscovered instance tools', () => {
      // Mirrors the toolDefinitions test for the instance-tools path so
      // toolCount stays aligned with toolSchemaTokens (and with what
      // getToolsForBinding actually emits) for non-event-driven runs.
      const tools = [
        createMockTool('active_tool'),
        createMockTool('deferred_tool'),
        createMockTool('programmatic_tool'),
      ];
      const toolRegistry: t.LCToolRegistry = new Map([
        ['active_tool', { name: 'active_tool' }],
        ['deferred_tool', { name: 'deferred_tool', defer_loading: true }],
        [
          'programmatic_tool',
          {
            name: 'programmatic_tool',
            allowed_callers: ['code_execution'],
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: { tools, toolRegistry },
      });

      expect(ctx.getTokenBudgetBreakdown().toolCount).toBe(1);
      ctx.markToolsAsDiscovered(['deferred_tool']);
      expect(ctx.getTokenBudgetBreakdown().toolCount).toBe(2);
    });

    it('getTokenBudgetBreakdown toolCount reflects newly discovered deferred tools', () => {
      const toolDefinitions: t.LCTool[] = [
        {
          name: 'deferred',
          defer_loading: true,
          parameters: { type: 'object', properties: {} },
        },
      ];

      const ctx = createBasicContext({ agentConfig: { toolDefinitions } });

      expect(ctx.getTokenBudgetBreakdown().toolCount).toBe(0);
      ctx.markToolsAsDiscovered(['deferred']);
      expect(ctx.getTokenBudgetBreakdown().toolCount).toBe(1);
    });

    it('getTokenBudgetBreakdown toolCount includes graphTools', () => {
      // graphTools (handoff/subagent) are bound to the model alongside
      // instance tools. Now that toolCount derives from getToolsForBinding(),
      // graphTools are reflected in the diagnostic just like they're
      // counted in toolSchemaTokens. Locks in that alignment.
      const ctx = createBasicContext({
        agentConfig: { tools: [createMockTool('direct_tool')] },
      });
      ctx.graphTools = [createMockTool('handoff_tool')];

      expect(ctx.getTokenBudgetBreakdown().toolCount).toBe(2);
    });

    it('refreshes toolSchemaTokens and per-tool counts after markToolsAsDiscovered', async () => {
      const toolDefinitions: t.LCTool[] = [
        {
          name: 'deferred',
          description: 'Loaded via tool search',
          parameters: { type: 'object', properties: {} },
          defer_loading: true,
        },
      ];

      const ctx = createBasicContext({
        agentConfig: { toolDefinitions },
        tokenCounter: mockTokenCounter,
      });

      await ctx.tokenCalculationPromise;
      expect(ctx.toolSchemaTokens).toBe(0);
      expect(ctx.toolTokenCounts).toEqual({});

      ctx.markToolsAsDiscovered(['deferred']);
      await ctx.tokenCalculationPromise;
      expect(ctx.toolSchemaTokens).toBeGreaterThan(0);
      expect(ctx.toolTokenCounts?.deferred).toBeGreaterThan(0);
      expect(ctx.deferredToolNames).toContain('deferred');
    });
  });

  describe('provider projection rebuild', () => {
    it('drops the index-keyed original tool content when the canonical prefix changes', () => {
      const context = createBasicContext();
      const tool = new ToolMessage({
        content: 'result',
        tool_call_id: 'call-1',
        name: 'tool',
      });
      const first = [new HumanMessage('a'), tool];
      context.getProviderProjectedMessages(first);
      context.preserveOriginalToolContent(new Map([[1, 'original result']]));
      expect(context.pendingOriginalToolContent?.get(1)).toBe(
        'original result'
      );

      const shifted = [new HumanMessage('inserted'), ...first];
      context.getProviderProjectedMessages(shifted);
      expect(context.pendingOriginalToolContent).toBeUndefined();

      context.preserveOriginalToolContent(new Map([[2, 'original result']]));
      context.getProviderProjectedMessages([...shifted, new AIMessage('done')]);
      expect(context.pendingOriginalToolContent?.get(2)).toBe(
        'original result'
      );
    });

    it('prices a replaced image as its marker, also after the projection is rebuilt', () => {
      const image = {
        type: 'image_url',
        image_url: { url: 'data:image/png;base64,AA==' },
      };
      const tokenCounter: t.TokenCounter = (message) =>
        Array.isArray(message.content) &&
        message.content.some((block) => block.type === 'image_url')
          ? 50_000
          : 10;
      const context = createBasicContext({
        agentConfig: { vision: false, maxContextTokens: 1_000 },
        tokenCounter,
        indexTokenCountMap: { 0: 50_000, 1: 10 },
      });
      const imageTurn = new HumanMessage({
        content: [{ type: 'text', text: 'What is this?' }, image],
      });

      context.getProviderProjectedMessages([
        imageTurn,
        new AIMessage('A chart.'),
      ]);
      expect(context.indexTokenCountMap[0]).toBe(10);

      context.getProviderProjectedMessages([
        imageTurn,
        new AIMessage('Rewritten.'),
      ]);
      expect(context.indexTokenCountMap[0]).toBe(10);
    });

    it('leaves the host counts of a vision agent alone', () => {
      const counts = { 0: 50_000, 1: 10 };
      const context = createBasicContext({
        agentConfig: { maxContextTokens: 1_000 },
        tokenCounter: () => 10,
        indexTokenCountMap: counts,
      });

      context.getProviderProjectedMessages([
        new HumanMessage({
          content: [
            {
              type: 'image_url',
              image_url: { url: 'data:image/png;base64,AA==' },
            },
          ],
        }),
        new AIMessage('A chart.'),
      ]);

      expect(context.indexTokenCountMap[0]).toBe(50_000);
      expect(counts[0]).toBe(50_000);
    });
  });

  describe('reset()', () => {
    it('retains the stable-message token cache across resets', async () => {
      const tokenCounter = await createTokenCounter();
      const ctx = createBasicContext({ tokenCounter });
      const tokenCountCache = ctx.contextPressureTokenCounts;

      ctx.reset();

      expect(tokenCountCache).toBeDefined();
      expect(ctx.contextPressureTokenCounts).toBe(tokenCountCache);
    });

    it('does not persist counts from an unmarked custom counter', () => {
      const ctx = createBasicContext({ tokenCounter: () => 1 });

      expect(ctx.contextPressureTokenCounts).toBeUndefined();
    });

    it('accepts an explicitly compatible host token counter', () => {
      const tokenCounter = markTokenCounterCacheCompatible(jest.fn(() => 1));
      const ctx = createBasicContext({ tokenCounter });
      const message = new HumanMessage('stable');
      tokenCounter.mockClear();

      ctx.contextPressureTokenCounts?.count(message);
      ctx.contextPressureTokenCounts?.count(message);

      expect(tokenCounter).toHaveBeenCalledTimes(1);
    });

    it('clears all cached state', () => {
      const ctx = createBasicContext({ agentConfig: { instructions: 'Test' } });

      ctx.markToolsAsDiscovered(['tool1']);
      void ctx.systemRunnable;
      ctx.systemMessageTokens = 100;
      ctx.indexTokenCountMap = { '0': 50 };
      ctx.currentUsage = { input_tokens: 100 };

      ctx.reset();

      expect(ctx.discoveredToolNames.size).toBe(0);
      expect(ctx.instructionTokens).toBe(0);
      expect(ctx.indexTokenCountMap).toEqual({});
      expect(ctx.currentUsage).toBeUndefined();
    });

    it('preserves summarization settings across resets', () => {
      const ctx = createBasicContext({
        agentConfig: {
          summarizationEnabled: true,
          summarizationConfig: {
            provider: Providers.ANTHROPIC,
            model: 'claude-sonnet-4-5',
            prompt: 'Keep decisions and next steps concise.',
            trigger: {
              type: 'token_ratio',
              value: 0.8,
            },
          },
        },
      });

      ctx.reset();

      expect(ctx.summarizationEnabled).toBe(true);
      expect(ctx.summarizationConfig).toEqual({
        provider: 'anthropic',
        model: 'claude-sonnet-4-5',
        prompt: 'Keep decisions and next steps concise.',
        trigger: {
          type: 'token_ratio',
          value: 0.8,
        },
      });
    });

    it('shouldSkipSummarization returns true when message count unchanged', () => {
      const ctx = createBasicContext({
        agentConfig: { summarizationEnabled: true },
      });
      ctx.markSummarizationTriggered(10);
      expect(ctx.shouldSkipSummarization(10)).toBe(true);
    });

    it('shouldSkipSummarization returns false with any new messages', () => {
      const ctx = createBasicContext({
        agentConfig: { summarizationEnabled: true },
      });
      ctx.markSummarizationTriggered(10);
      expect(ctx.shouldSkipSummarization(11)).toBe(false);
    });

    it('shouldSkipSummarization returns false when no prior summarization', () => {
      const ctx = createBasicContext({
        agentConfig: { summarizationEnabled: true },
      });
      expect(ctx.shouldSkipSummarization(5)).toBe(false);
    });

    it('shouldSkipSummarization allows unlimited summarizations per run', () => {
      const ctx = createBasicContext({
        agentConfig: { summarizationEnabled: true },
      });
      for (let i = 0; i < 10; i++) {
        ctx.markSummarizationTriggered(i * 5);
      }
      // Even after 10 summarizations, new messages allow another
      expect(ctx.shouldSkipSummarization(50)).toBe(false);
    });

    it('rebuilds indexTokenCountMap from base map after reset', async () => {
      const tokenCounter = jest.fn(() => 5);
      const ctx = createBasicContext({
        tokenCounter,
        indexTokenCountMap: { '0': 10, '1': 20 },
      });

      await ctx.tokenCalculationPromise;
      ctx.indexTokenCountMap = {};

      ctx.reset();
      await ctx.tokenCalculationPromise;

      expect(ctx.indexTokenCountMap['1']).toBe(20);
      expect(ctx.indexTokenCountMap['0'] ?? 0).toBeGreaterThanOrEqual(10);
    });

    it('forces rebuild on next systemRunnable access', () => {
      const ctx = createBasicContext({ agentConfig: { instructions: 'Test' } });

      const firstRunnable = ctx.systemRunnable;
      ctx.reset();

      ctx.instructions = 'Test';
      const secondRunnable = ctx.systemRunnable;

      expect(secondRunnable).not.toBe(firstRunnable);
    });
  });

  describe('initializeSystemRunnable()', () => {
    it('explicitly initializes system runnable', () => {
      const ctx = createBasicContext({ agentConfig: { instructions: 'Test' } });

      expect(ctx['cachedSystemRunnable']).toBeUndefined();
      ctx.initializeSystemRunnable();
      expect(ctx['cachedSystemRunnable']).toBeDefined();
    });

    it('is idempotent when not stale', () => {
      const ctx = createBasicContext({ agentConfig: { instructions: 'Test' } });

      ctx.initializeSystemRunnable();
      const first = ctx['cachedSystemRunnable'];

      ctx.initializeSystemRunnable();
      const second = ctx['cachedSystemRunnable'];

      expect(first).toBe(second);
    });
  });

  describe('Edge Cases', () => {
    it('handles empty toolRegistry gracefully', () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Test',
          toolRegistry: new Map(),
          tools: [],
        },
      });

      expect(ctx.systemRunnable).toBeDefined();
      expect(ctx.getToolsForBinding()).toEqual([]);
    });

    it('handles undefined tools array', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Test', tools: undefined },
      });

      expect(ctx.getToolsForBinding()).toBeUndefined();
    });

    it('handles tool not in registry', () => {
      const tools = [createMockTool('unknown_tool')];
      const toolRegistry: t.LCToolRegistry = new Map();

      const ctx = createBasicContext({ agentConfig: { tools, toolRegistry } });
      const result = ctx.getToolsForBinding();

      expect(result?.length).toBe(1);
    });

    it('handles tool without name property', () => {
      const toolWithoutName = { invoke: jest.fn() } as unknown as t.GenericTool;
      const toolRegistry: t.LCToolRegistry = new Map();

      const ctx = createBasicContext({
        agentConfig: { tools: [toolWithoutName], toolRegistry },
      });

      const result = ctx.getToolsForBinding();
      expect(result?.length).toBe(1);
    });

    it('handles discovery of non-existent tool', () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'real_tool',
          { name: 'real_tool', allowed_callers: ['code_execution'] },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: { instructions: 'Test', toolRegistry },
      });

      const result = ctx.markToolsAsDiscovered(['fake_tool']);
      expect(result).toBe(true);
      expect(ctx.discoveredToolNames.has('fake_tool')).toBe(true);
    });
  });

  describe('Multi-Step Run Flow (emulating createCallModel)', () => {
    /**
     * This test emulates the flow in Graph.createCallModel across multiple turns:
     *
     * Turn 1: User asks a question
     *   - No tool search results yet
     *   - System runnable built with initial instructions
     *   - Token map initialized
     *
     * Turn 2: Tool results come back (including tool search)
     *   - extractToolDiscoveries() finds new tools
     *   - markToolsAsDiscovered() called → sets stale flag
     *   - systemRunnable getter rebuilds with discovered tools
     *   - Token counts updated
     *
     * Turn 3: Another turn with same discovered tools
     *   - No new discoveries
     *   - systemRunnable returns cached (not rebuilt)
     *   - Token counts unchanged
     */

    const mockTokenCounter = (msg: { content: unknown }): number => {
      const content =
        typeof msg.content === 'string'
          ? msg.content
          : JSON.stringify(msg.content);
      return Math.ceil(content.length / 4); // ~4 chars per token (realistic)
    };

    it('handles complete multi-step run with tool discovery', () => {
      // Setup: Tools with different configurations
      const tools = [
        createMockTool('always_available'),
        createMockTool('deferred_direct_tool'),
        createMockTool('deferred_code_tool'),
      ];

      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'always_available',
          {
            name: 'always_available',
            description: 'Always available tool',
            allowed_callers: ['direct'],
            defer_loading: false,
          },
        ],
        [
          'deferred_direct_tool',
          {
            name: 'deferred_direct_tool',
            description: 'Deferred but direct-callable',
            allowed_callers: ['direct'],
            defer_loading: true,
          },
        ],
        [
          'deferred_code_tool',
          {
            name: 'deferred_code_tool',
            description:
              'Deferred and code-execution only - hidden until discovered',
            allowed_callers: ['code_execution'],
            defer_loading: true,
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'You are a helpful assistant.',
          tools,
          toolRegistry,
        },
        tokenCounter: mockTokenCounter,
      });

      // ========== TURN 1: Initial call (like first createCallModel) ==========

      // In createCallModel, we first check for tool discoveries (none yet)
      const turn1Discoveries: string[] = []; // No tool search results
      if (turn1Discoveries.length > 0) {
        ctx.markToolsAsDiscovered(turn1Discoveries);
      }

      // Get tools for binding
      const turn1Tools = ctx.getToolsForBinding();
      expect(turn1Tools?.length).toBe(1); // Only 'always_available'
      expect(turn1Tools?.map((t) => (t as t.GenericTool).name)).toEqual([
        'always_available',
      ]);

      // Access system runnable (triggers lazy build)
      const turn1Runnable = ctx.systemRunnable;
      expect(turn1Runnable).toBeDefined();

      // Store initial token count
      const turn1Tokens = ctx.instructionTokens;
      expect(turn1Tokens).toBeGreaterThan(0);

      // Simulate token map update (as done in fromConfig flow)
      ctx.updateTokenMapWithInstructions({ '0': 10, '1': 20 });
      expect(ctx.indexTokenCountMap['0']).toBe(10);
      expect(ctx.indexTokenCountMap['1']).toBe(20);

      // ========== TURN 2: Tool search results come back ==========

      // Simulate tool search discovering tools
      const turn2Discoveries = ['deferred_direct_tool', 'deferred_code_tool'];
      const hasNewDiscoveries = ctx.markToolsAsDiscovered(turn2Discoveries);
      expect(hasNewDiscoveries).toBe(true);

      // Get tools for binding - now includes discovered direct tool
      const turn2Tools = ctx.getToolsForBinding();
      expect(turn2Tools?.length).toBe(2); // 'always_available' + 'deferred_direct_tool'
      expect(turn2Tools?.map((t) => (t as t.GenericTool).name)).toContain(
        'always_available'
      );
      expect(turn2Tools?.map((t) => (t as t.GenericTool).name)).toContain(
        'deferred_direct_tool'
      );
      // Note: 'deferred_code_tool' is NOT in binding (code_execution only)

      // Access system runnable - should rebuild due to stale flag
      const turn2Runnable = ctx.systemRunnable;
      expect(turn2Runnable).not.toBe(turn1Runnable); // Different instance = rebuilt

      // Token count should increase (now includes deferred_code_tool in system message)
      const turn2Tokens = ctx.instructionTokens;
      expect(turn2Tokens).toBeGreaterThan(turn1Tokens);

      // ========== TURN 3: Another turn, same discoveries ==========

      // Same discoveries (duplicates)
      const turn3Discoveries = ['deferred_direct_tool'];
      const hasNewDiscoveriesTurn3 =
        ctx.markToolsAsDiscovered(turn3Discoveries);
      expect(hasNewDiscoveriesTurn3).toBe(false); // No NEW discoveries

      // Tools should be same as turn 2
      const turn3Tools = ctx.getToolsForBinding();
      expect(turn3Tools?.length).toBe(2);

      // System runnable should be CACHED (same reference)
      const turn3Runnable = ctx.systemRunnable;
      expect(turn3Runnable).toBe(turn2Runnable); // Same instance = cached

      // Token count unchanged
      expect(ctx.instructionTokens).toBe(turn2Tokens);
    });

    it('maintains consistent indexTokenCountMap across turns', () => {
      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Base instructions',
          toolDefinitions: [{ name: Constants.PROGRAMMATIC_TOOL_CALLING }],
        },
        tokenCounter: mockTokenCounter,
      });

      // Initial setup (simulating fromConfig flow)
      ctx.initializeSystemRunnable();
      const initialSystemTokens = ctx.instructionTokens;

      // Simulate message token counts from conversation
      const messageTokenCounts = { '0': 50, '1': 100, '2': 75 };
      ctx.updateTokenMapWithInstructions(messageTokenCounts);

      // Verify token map: first message keeps its real token count (no inflation)
      expect(ctx.indexTokenCountMap['0']).toBe(50);
      expect(ctx.indexTokenCountMap['1']).toBe(100);
      expect(ctx.indexTokenCountMap['2']).toBe(75);

      // Simulate turn where system message changes
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'new_code_tool',
          {
            name: 'new_code_tool',
            description:
              'A newly discovered code-only tool with detailed documentation',
            allowed_callers: ['code_execution'],
            defer_loading: true,
          },
        ],
      ]);
      ctx.toolRegistry = toolRegistry;

      // Discover the tool
      ctx.markToolsAsDiscovered(['new_code_tool']);

      // Access system runnable to trigger rebuild
      void ctx.systemRunnable;

      // Token count should have increased
      const newSystemTokens = ctx.instructionTokens;
      expect(newSystemTokens).toBeGreaterThan(initialSystemTokens);

      // If we update token map again, it should use NEW instruction tokens
      const newMessageTokenCounts = { '0': 60, '1': 110 };
      ctx.updateTokenMapWithInstructions(newMessageTokenCounts);

      expect(ctx.indexTokenCountMap['0']).toBe(60);
      expect(ctx.indexTokenCountMap['1']).toBe(110);
    });

    it('correctly tracks token delta when system message content changes', () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'tool_a',
          {
            name: 'tool_a',
            description: 'Short description',
            allowed_callers: ['code_execution'],
            defer_loading: true,
          },
        ],
        [
          'tool_b',
          {
            name: 'tool_b',
            description: 'Another tool that adds more content',
            allowed_callers: ['code_execution'],
            defer_loading: true,
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'You are helpful.',
          toolRegistry,
          toolDefinitions: [{ name: Constants.PROGRAMMATIC_TOOL_CALLING }],
        },
        tokenCounter: mockTokenCounter,
      });

      ctx.initializeSystemRunnable();
      const baseTokens = ctx.instructionTokens;

      // Discover tool_a
      ctx.markToolsAsDiscovered(['tool_a']);
      void ctx.systemRunnable;
      const tokensAfterA = ctx.instructionTokens;
      expect(tokensAfterA).toBeGreaterThan(baseTokens);

      // Discover tool_b - adds more content
      ctx.markToolsAsDiscovered(['tool_b']);
      void ctx.systemRunnable;
      const tokensAfterB = ctx.instructionTokens;
      expect(tokensAfterB).toBeGreaterThan(tokensAfterA);

      // Both deltas should be positive (each discovery adds tokens)
      const deltaBaseToA = tokensAfterA - baseTokens;
      const deltaAToB = tokensAfterB - tokensAfterA;
      expect(deltaBaseToA).toBeGreaterThan(0);
      expect(deltaAToB).toBeGreaterThan(0);
    });

    it('handles reset between runs correctly', () => {
      const toolRegistry: t.LCToolRegistry = new Map([
        [
          'discovered_tool',
          {
            name: 'discovered_tool',
            description: 'Will be discovered',
            allowed_callers: ['code_execution'],
            defer_loading: true,
          },
        ],
      ]);

      const ctx = createBasicContext({
        agentConfig: {
          instructions: 'Assistant instructions',
          toolRegistry,
          toolDefinitions: [{ name: Constants.PROGRAMMATIC_TOOL_CALLING }],
        },
        tokenCounter: mockTokenCounter,
      });

      // ========== RUN 1 ==========
      ctx.initializeSystemRunnable();
      ctx.markToolsAsDiscovered(['discovered_tool']);
      void ctx.systemRunnable;

      expect(ctx.discoveredToolNames.has('discovered_tool')).toBe(true);
      const run1Tokens = ctx.instructionTokens;
      expect(run1Tokens).toBeGreaterThan(0);

      // ========== RESET (new run) ==========
      ctx.reset();

      // Verify state is cleared
      expect(ctx.discoveredToolNames.size).toBe(0);
      const resetTokens = ctx.instructionTokens;
      expect(resetTokens).toBeGreaterThan(0);
      expect(resetTokens).toBeLessThan(run1Tokens);

      // ========== RUN 2 ==========
      // Re-initialize (as fromConfig would do)
      ctx.initializeSystemRunnable();

      // System runnable should NOT include the previously discovered tool
      // (because discoveredToolNames was cleared)
      const run2Tokens = ctx.instructionTokens;
      expect(run2Tokens).toBe(resetTokens);

      // Token count should be lower than run 1 (no discovered tool in system message)
      expect(run2Tokens).toBeLessThan(run1Tokens);

      // Discover again
      ctx.markToolsAsDiscovered(['discovered_tool']);
      void ctx.systemRunnable;

      // Now should match run 1
      expect(ctx.instructionTokens).toBe(run1Tokens);
    });
  });

  describe('Summary Token Accounting', () => {
    const charTokenCounter: t.TokenCounter = (msg) => {
      const raw = msg.content;
      if (typeof raw === 'string') return raw.length;
      if (Array.isArray(raw)) {
        let total = 0;
        for (let i = 0; i < raw.length; i++) {
          const item = raw[i] as unknown;
          if (typeof item === 'string') {
            total += item.length;
          } else if (
            typeof item === 'object' &&
            item != null &&
            'text' in item
          ) {
            const text = (item as Record<string, unknown>).text;
            if (typeof text === 'string') total += text.length;
          }
        }
        return total;
      }
      return 0;
    };

    it('mid-run setSummary increases instructionTokens by the summary token count', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Be helpful.' },
        tokenCounter: charTokenCounter,
      });

      void ctx.systemRunnable;
      const baseInstructionTokens = ctx.instructionTokens;
      expect(baseInstructionTokens).toBeGreaterThan(0);

      // Mid-run summary is injected as HumanMessage but still counts as
      // instruction overhead so the pruner reserves budget for it.
      ctx.setSummary('User asked about math. Key results: 2+2=4, 3*5=15.', 50);
      expect(ctx.hasSummary()).toBe(true);

      void ctx.systemRunnable;
      expect(ctx.instructionTokens).toBe(baseInstructionTokens + 50);
    });

    it('summary text appears in rebuilt system message', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Be helpful.' },
        tokenCounter: charTokenCounter,
      });

      void ctx.systemRunnable;
      ctx.setSummary('Prior context: user computed factorials.', 40);

      const runnable = ctx.systemRunnable;
      expect(runnable).toBeDefined();
    });

    it('clearSummary removes summary overhead from instructionTokens', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Be helpful.' },
        tokenCounter: charTokenCounter,
      });

      void ctx.systemRunnable;
      const baseTokens = ctx.instructionTokens;

      ctx.setSummary('Summary of the conversation so far.', 35);
      void ctx.systemRunnable;
      expect(ctx.instructionTokens).toBe(baseTokens + 35);

      ctx.clearSummary();
      void ctx.systemRunnable;
      expect(ctx.instructionTokens).toBe(baseTokens);
    });

    it('reset preserves durable summary and maintains token counts', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Be helpful.' },
        tokenCounter: charTokenCounter,
        indexTokenCountMap: { '0': 10, '1': 20 },
      });

      void ctx.systemRunnable;
      ctx.setSummary('Summary text.', 15);
      void ctx.systemRunnable;
      expect(ctx.hasSummary()).toBe(true);
      const tokensWithSummary = ctx.instructionTokens;

      ctx.reset();
      // Summary should survive reset (durable cross-run state)
      expect(ctx.hasSummary()).toBe(true);
      expect(ctx.getSummaryText()).toBe('Summary text.');

      void ctx.systemRunnable;
      const postResetTokens = ctx.instructionTokens;
      expect(postResetTokens).toBeGreaterThan(0);
      // Token count should be the same since summary is preserved
      expect(postResetTokens).toBe(tokensWithSummary);
    });

    it('updateTokenMapWithInstructions copies base map without inflating index 0', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Be helpful.' },
        tokenCounter: charTokenCounter,
      });

      void ctx.systemRunnable;
      ctx.setSummary('Summary of prior context with key facts.', 40);
      void ctx.systemRunnable;

      const instructionTokens = ctx.instructionTokens;
      expect(instructionTokens).toBeGreaterThan(0);

      const baseMap: Record<string, number> = { '0': 5, '1': 10 };
      ctx.updateTokenMapWithInstructions(baseMap);

      // Index 0 should contain the real message token count, NOT inflated
      // with instruction tokens.  Instruction overhead is now handled by
      // getInstructionTokens() in the pruning factory.
      expect(ctx.indexTokenCountMap['0']).toBe(5);
      expect(ctx.indexTokenCountMap['1']).toBe(10);
    });

    it('hasSummary returns false before setSummary and true after', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'Be helpful.' },
      });

      expect(ctx.hasSummary()).toBe(false);
      ctx.setSummary('Some summary.', 10);
      expect(ctx.hasSummary()).toBe(true);
      ctx.clearSummary();
      expect(ctx.hasSummary()).toBe(false);
    });
  });

  describe('shouldSkipSummarization — re-trigger after summary', () => {
    it('allows re-summarization after rebuildTokenMapAfterSummarization resets baseline', () => {
      const ctx = createBasicContext();

      expect(ctx.shouldSkipSummarization(25)).toBe(false);
      ctx.markSummarizationTriggered(25);

      // Same count — skip
      expect(ctx.shouldSkipSummarization(25)).toBe(true);

      ctx.setSummary('Summary of conversation', 100);
      // Full compaction: empty state, baseline resets to 0
      ctx.rebuildTokenMapAfterSummarization({});

      // Baseline is 0 after full compaction. Guard `_lastSummarizationMsgCount > 0`
      // is false, so all counts are allowed.
      expect(ctx.shouldSkipSummarization(0)).toBe(false);
      expect(ctx.shouldSkipSummarization(1)).toBe(false);
    });

    it('allows summarization after full compaction resets to empty state', () => {
      const ctx = createBasicContext();

      ctx.markSummarizationTriggered(20);
      ctx.setSummary('Summary', 50);
      ctx.rebuildTokenMapAfterSummarization({});

      // Baseline is 0 after full compaction. The guard `_lastSummarizationMsgCount > 0`
      // is false, so summarization is always allowed — the model starts fresh.
      expect(ctx.shouldSkipSummarization(0)).toBe(false);
      expect(ctx.shouldSkipSummarization(1)).toBe(false);
    });
  });

  describe('updateLastCallUsage', () => {
    it('records usage without modifying toolSchemaTokens', () => {
      const ctx = createBasicContext();
      ctx.toolSchemaTokens = 200;

      ctx.updateLastCallUsage({ input_tokens: 500, output_tokens: 30 });

      expect(ctx.lastCallUsage).toBeDefined();
      expect(ctx.lastCallUsage!.inputTokens).toBe(500);
      expect(ctx.lastCallUsage!.outputTokens).toBe(30);
      expect(ctx.toolSchemaTokens).toBe(200);
    });

    it('handles additive cache tokens', () => {
      const ctx = createBasicContext();

      ctx.updateLastCallUsage({
        input_tokens: 5,
        output_tokens: 100,
        input_token_details: { cache_creation: 8000, cache_read: 0 },
      });

      // cache_creation (8000) > input_tokens (5) → additive
      expect(ctx.lastCallUsage!.inputTokens).toBe(8005);
    });
  });

  describe('projectContextUsage', () => {
    const countByChars = (msg: { content: unknown }): number => {
      const content =
        typeof msg.content === 'string'
          ? msg.content
          : JSON.stringify(msg.content);
      return content.length;
    };

    const buildBranch = (
      maxContextTokens: number,
      perMessageTokens: number,
      count: number
    ): { ctx: AgentContext; messages: AIMessage[] } => {
      const ctx = createBasicContext({ tokenCounter: countByChars });
      ctx.maxContextTokens = maxContextTokens;
      const messages: AIMessage[] = [];
      for (let i = 0; i < count; i++) {
        // countByChars counts content length, and projectContextUsage recounts
        // the supplied messages — so size content to the intended per-msg tokens.
        const content = 'x'.repeat(perMessageTokens);
        messages.push(
          i % 2 === 0
            ? (new HumanMessage(content) as unknown as AIMessage)
            : new AIMessage(content)
        );
      }
      return { ctx, messages };
    };

    it('returns null without a tokenizer or a window', () => {
      const noCounter = createBasicContext({});
      noCounter.maxContextTokens = 1000;
      expect(
        noCounter.projectContextUsage([new HumanMessage('hi')])
      ).toBeNull();

      const noWindow = createBasicContext({ tokenCounter: countByChars });
      noWindow.maxContextTokens = undefined;
      expect(noWindow.projectContextUsage([new HumanMessage('hi')])).toBeNull();
    });

    it('keeps the whole branch and reports headroom when it fits', () => {
      const { ctx, messages } = buildBranch(100_000, 1_000, 4);
      const usage = ctx.projectContextUsage(messages);

      expect(usage).not.toBeNull();
      expect(usage!.breakdown.messageCount).toBe(4);
      expect(usage!.breakdown.maxContextTokens).toBe(100_000);
      expect(usage!.remainingContextTokens).toBeGreaterThan(0);
      expect(usage!.breakdown.messageTokens).toBeGreaterThan(0);

      const max = usage!.contextBudget ?? usage!.breakdown.maxContextTokens;
      const used = max - (usage!.remainingContextTokens ?? 0);
      expect(used).toBeLessThanOrEqual(max);
    });

    it('prunes older messages when the branch exceeds the window', () => {
      const { ctx, messages } = buildBranch(3_000, 1_000, 6);
      const usage = ctx.projectContextUsage(messages);

      expect(usage).not.toBeNull();
      expect(usage!.breakdown.messageCount).toBeGreaterThan(0);
      expect(usage!.breakdown.messageCount).toBeLessThan(6);
      expect(usage!.remainingContextTokens).toBeGreaterThanOrEqual(0);

      const max = usage!.contextBudget ?? usage!.breakdown.maxContextTokens;
      expect(max - (usage!.remainingContextTokens ?? 0)).toBeLessThanOrEqual(
        max
      );
    });

    it('prices an image as its marker for a model without image input', () => {
      const tokenCounter: t.TokenCounter = (message) =>
        Array.isArray(message.content) &&
        message.content.some((block) => block.type === 'image_url')
          ? 50_000
          : 10;
      const ctx = createBasicContext({
        agentConfig: { vision: false, maxContextTokens: 1_000 },
        tokenCounter,
      });

      const messages = [
        new HumanMessage({
          content: [
            { type: 'text', text: 'What is this?' },
            {
              type: 'image_url',
              image_url: { url: 'data:image/png;base64,AA==' },
            },
          ],
        }),
        new AIMessage('A chart.'),
        new HumanMessage('Which quarter was best?'),
      ];
      const hostCounts = { 0: 50_000, 1: 10, 2: 10 };

      expect(ctx.projectContextUsage(messages)?.breakdown.messageCount).toBe(3);
      expect(
        ctx.projectContextUsage(messages, { indexTokenCountMap: hostCounts })
          ?.breakdown.messageCount
      ).toBe(3);
      expect(hostCounts[0]).toBe(50_000);
    });

    it('does not mutate the context (local pruner, no field writes)', () => {
      const { ctx, messages } = buildBranch(3_000, 1_000, 6);
      const mapBefore = { ...ctx.indexTokenCountMap };

      expect(ctx.pruneMessages).toBeUndefined();
      ctx.projectContextUsage(messages);

      expect(ctx.pruneMessages).toBeUndefined();
      expect(ctx.indexTokenCountMap).toEqual(mapBefore);
    });

    it('does not mutate the caller messages under context pressure', () => {
      const ctx = createBasicContext({ tokenCounter: countByChars });
      ctx.maxContextTokens = 400;
      const consumed = new ToolMessage({
        content: 'x'.repeat(20_000),
        tool_call_id: 't1',
        name: 'tool',
      });
      const messages: AIMessage[] = [
        new HumanMessage('question') as unknown as AIMessage,
        new AIMessage({
          content: '',
          tool_calls: [{ id: 't1', name: 'tool', args: {} }],
        }),
        consumed as unknown as AIMessage,
        new AIMessage('final answer'),
      ];
      const originalRef = messages[2];
      const originalContent = (messages[2] as unknown as ToolMessage).content;

      ctx.projectContextUsage(messages);

      expect(messages[2]).toBe(originalRef);
      expect((messages[2] as unknown as ToolMessage).content).toBe(
        originalContent
      );
    });
    it('reports retained tool shares without mutating canonical history', () => {
      const ctx = createBasicContext({ tokenCounter: countByChars });
      ctx.maxContextTokens = 1_000;
      ctx.maxToolResultChars = 200;

      const toolCallId = 'projection-tool-call';
      const originalResult = `result:${'x'.repeat(20_000)}`;
      const toolCall = new AIMessage({
        content: ' ',
        tool_calls: [
          {
            id: toolCallId,
            name: 'lookup',
            args: { query: 'retained context' },
          },
        ],
      });
      const toolResult = new ToolMessage({
        content: originalResult,
        tool_call_id: toolCallId,
        name: 'lookup',
      });
      const messages: Array<AIMessage | HumanMessage | ToolMessage> = [
        new HumanMessage('question'),
        toolCall,
        toolResult,
        new AIMessage('final answer'),
      ];

      const usage = ctx.projectContextUsage(messages);

      expect(usage).not.toBeNull();
      expect(messages[1]).toBe(toolCall);
      expect(messages[2]).toBe(toolResult);
      expect(toolResult.content).toBe(originalResult);

      const toolMessageTokenCounts = usage!.breakdown.toolMessageTokenCounts;
      expect(toolMessageTokenCounts).toBeDefined();
      expect(Object.getPrototypeOf(toolMessageTokenCounts!)).toBeNull();
      expect(toolMessageTokenCounts!.lookup).toBeGreaterThan(0);
      expect(toolMessageTokenCounts!.lookup).toBeLessThan(
        originalResult.length
      );
      expect(usage!.breakdown.toolMessageTokens).toBeGreaterThan(
        toolMessageTokenCounts!.lookup
      );
      expect(usage!.breakdown.toolMessageTokens).toBe(
        toolMessageTokenCounts!.lookup + countByChars(toolCall)
      );
      expect(usage!.breakdown.toolMessageTokens).toBeLessThan(
        originalResult.length
      );
    });

    it('recounts the supplied branch, ignoring a stale context token map', () => {
      const ctx = createBasicContext({ tokenCounter: countByChars });
      ctx.maxContextTokens = 3_000;
      // Empty/stale map — if it were reused, every message would count as 0 and
      // nothing would prune. The fresh recount must drive pruning instead.
      ctx.indexTokenCountMap = {};
      const messages: AIMessage[] = [];
      for (let i = 0; i < 6; i++) {
        messages.push(
          new HumanMessage('x'.repeat(1_000)) as unknown as AIMessage
        );
      }

      const usage = ctx.projectContextUsage(messages);

      expect(usage).not.toBeNull();
      expect(usage!.breakdown.messageCount).toBeLessThan(6);
    });

    it('uses a caller-supplied token map when provided', () => {
      const { ctx, messages } = buildBranch(3_000, 1, 6);
      // Each message is ~1 char, so a recount would fit all 6. The supplied map
      // claims 1000 each, forcing a prune — proving the map is honored.
      const indexTokenCountMap: Record<string, number> = {};
      for (let i = 0; i < messages.length; i++) {
        indexTokenCountMap[String(i)] = 1_000;
      }

      const usage = ctx.projectContextUsage(messages, { indexTokenCountMap });

      expect(usage!.breakdown.messageCount).toBeLessThan(6);
    });

    it('ignores this context live usage so projections are not recalibrated', () => {
      const build = (): { ctx: AgentContext; messages: AIMessage[] } => {
        const ctx = createBasicContext({ tokenCounter: countByChars });
        ctx.maxContextTokens = 5_000;
        const messages: AIMessage[] = [0, 1, 2].map(
          () => new HumanMessage('x'.repeat(1_000)) as unknown as AIMessage
        );
        return { ctx, messages };
      };

      const clean = build();
      const cleanUsage = clean.ctx.projectContextUsage(clean.messages);

      const dirty = build();
      dirty.ctx.currentUsage = {
        input_tokens: 4_000,
        output_tokens: 50,
        total_tokens: 4_050,
      };
      dirty.ctx.updateLastCallUsage({ input_tokens: 4_000, output_tokens: 50 });
      const dirtyUsage = dirty.ctx.projectContextUsage(dirty.messages);

      expect(dirtyUsage!.remainingContextTokens).toBe(
        cleanUsage!.remainingContextTokens
      );
      expect(dirtyUsage!.calibrationRatio).toBe(cleanUsage!.calibrationRatio);
    });

    it('does not mutate AI message content arrays during projection', () => {
      const ctx = createBasicContext({
        agentConfig: {
          provider: Providers.ANTHROPIC,
          clientOptions: {
            model: 'claude-x',
            thinking: { type: 'enabled', budget_tokens: 1024 },
          } as never,
        },
        tokenCounter: countByChars,
      });
      ctx.maxContextTokens = 2_000;
      const aiContent = [
        { type: 'thinking', thinking: 'step by step', signature: 'sig' },
        { type: 'text', text: 'the answer' },
      ];
      const ai = new AIMessage({ content: aiContent as never });
      const messages: AIMessage[] = [
        new HumanMessage('question') as unknown as AIMessage,
        ai,
        new HumanMessage('another') as unknown as AIMessage,
      ];
      const contentRef = ai.content;
      const lenBefore = (ai.content as unknown[]).length;

      ctx.projectContextUsage(messages);

      expect(messages[1].content).toBe(contentRef);
      expect((messages[1].content as unknown[]).length).toBe(lenBefore);
    });

    it('honors an explicit calibrationRatio seed', () => {
      const base = buildBranch(100_000, 1_000, 4);
      const baseUsage = base.ctx.projectContextUsage(base.messages);

      const scaled = buildBranch(100_000, 1_000, 4);
      const scaledUsage = scaled.ctx.projectContextUsage(scaled.messages, {
        calibrationRatio: 3,
      });

      expect(scaledUsage!.calibrationRatio).toBe(3);
      expect(scaledUsage!.remainingContextTokens).not.toBe(
        baseUsage!.remainingContextTokens
      );
    });

    it('refreshes a stale system runnable before projecting', () => {
      const ctx = createBasicContext({
        agentConfig: { instructions: 'system prompt' },
        tokenCounter: countByChars,
      });
      ctx.maxContextTokens = 5_000;
      ctx.initializeSystemRunnable();
      const systemBefore = ctx.systemMessageTokens;

      // Adds a handoff preamble + marks stale, but defers the token recount.
      ctx.setHandoffContext('PriorAgent', ['SiblingA', 'SiblingB']);
      ctx.projectContextUsage([new HumanMessage('hi') as unknown as AIMessage]);

      expect(ctx.systemMessageTokens).toBeGreaterThan(systemBefore);
    });
  });

  describe('toolDispatch', () => {
    const boundNames = (ctx: AgentContext): string[] =>
      (ctx.getToolsForBinding() ?? []).map((tool) =>
        'name' in tool ? String(tool.name) : ''
      );
    const toolDefinitions: t.LCTool[] = [
      { name: 'bound_tool' },
      { name: 'late_tool', defer_loading: true },
    ];

    it('binds call_tool after the other tools and leaves deferred tools unbound', () => {
      const ctx = createBasicContext({
        agentConfig: { toolDefinitions, toolDispatch: true },
      });
      expect(boundNames(ctx)).toEqual(['bound_tool', 'call_tool']);
    });

    it('keeps a discovered deferred tool unbound with the dispatcher, bound without it', () => {
      const bound = (toolDispatch: boolean): string[] => {
        const ctx = createBasicContext({
          agentConfig: {
            toolDefinitions,
            toolDispatch: toolDispatch || undefined,
          },
        });
        ctx.markToolsAsDiscovered(['late_tool']);
        return boundNames(ctx);
      };
      expect(bound(true)).toEqual(['bound_tool', 'call_tool']);
      expect(bound(false)).toEqual(['bound_tool', 'late_tool']);
    });

    it('binds no dispatcher unless the host opts in', () => {
      const ctx = createBasicContext({ agentConfig: { toolDefinitions } });
      expect(boundNames(ctx)).toEqual(['bound_tool']);
    });

    it('counts the dispatcher schema with the other tool schemas', async () => {
      const tokenCounter = (message: { content: unknown }): number =>
        String(message.content).includes('call_tool') ? 100 : 1;
      const toolTokens = async (toolDispatch?: boolean): Promise<number> => {
        const ctx = createBasicContext({
          agentConfig: { toolDefinitions, toolDispatch },
        });
        await ctx.calculateInstructionTokens(
          tokenCounter as unknown as t.TokenCounter
        );
        return ctx.toolSchemaTokens;
      };

      expect(
        (await toolTokens(true)) - (await toolTokens())
      ).toBeGreaterThanOrEqual(100);
    });

    it('skips tool additions named call_tool and orders additions after call_tool', () => {
      const ctx = createBasicContext({
        agentConfig: { toolDefinitions, toolDispatch: true },
      });
      ctx.addToolDefinitions([{ name: 'call_tool' }, { name: 'extra_tool' }]);

      expect([...ctx.getToolAdditions().keys()]).toEqual(['extra_tool']);
      const ordered =
        ctx.orderToolAdditionsLast(ctx.getToolsForBinding()) ?? [];
      expect(
        ordered.map((tool) => ('name' in tool ? String(tool.name) : ''))
      ).toEqual(['bound_tool', 'call_tool', 'extra_tool']);
    });

    it('rejects a configured tool named call_tool when toolDispatch is enabled', () => {
      expect(() =>
        createBasicContext({
          agentConfig: {
            toolDefinitions: [{ name: 'call_tool' }],
            toolDispatch: true,
          },
        })
      ).toThrow(/call_tool.*reserved/);
    });
  });
});

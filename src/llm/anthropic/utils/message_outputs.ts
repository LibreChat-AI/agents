/** This util file contains functions for converting Anthropic messages to LangChain messages. */
import { AIMessage, AIMessageChunk } from '@langchain/core/messages';
import type { ToolCallChunk } from '@langchain/core/messages/tool';
import type { UsageMetadata } from '@langchain/core/messages';
import type { ChatGeneration } from '@langchain/core/outputs';
import type Anthropic from '@anthropic-ai/sdk';
import type { AnthropicMessageResponse } from '../types';
import type { MessageContentComplex } from '@/types';
import {
  DROPPED_THINKING_KEY,
  FINAL_DROPPED_THINKING_KEY,
  summarizeDroppedThinking,
} from '@/llm/droppedThinking';
import { isAnthropicServerToolResultType } from '@/messages/anthropicServerTools';
import { toLangChainContent } from '@/messages/langchain';
import { extractToolCalls } from './output_parsers';

export interface AnthropicUsageData {
  input_tokens?: number | null;
  output_tokens?: number | null;
  cache_creation_input_tokens?: number | null;
  cache_read_input_tokens?: number | null;
}

export function getAnthropicUsageMetadata(
  usage: AnthropicUsageData | null | undefined
): UsageMetadata | undefined {
  if (usage == null) {
    return undefined;
  }

  const cacheCreationInputTokens = usage.cache_creation_input_tokens ?? 0;
  const cacheReadInputTokens = usage.cache_read_input_tokens ?? 0;
  // Anthropic reports uncached input separately from cache creation/read tokens.
  const inputTokens =
    (usage.input_tokens ?? 0) + cacheCreationInputTokens + cacheReadInputTokens;
  const outputTokens = usage.output_tokens ?? 0;

  return {
    input_tokens: inputTokens,
    output_tokens: outputTokens,
    total_tokens: inputTokens + outputTokens,
    input_token_details: {
      cache_creation: cacheCreationInputTokens,
      cache_read: cacheReadInputTokens,
    },
  };
}

/** Fields the API returns under the thinking-binding beta; the installed SDK has no types for them. */
type WithInputTransformations = { input_transformations?: unknown };

function withDroppedThinking(
  kwargs: Record<string, unknown>,
  transformations: unknown
): Record<string, unknown> {
  const dropped = summarizeDroppedThinking(transformations);
  return dropped == null || dropped.count === 0
    ? kwargs
    : { ...kwargs, [DROPPED_THINKING_KEY]: dropped };
}

/** The list on `message_delta` belongs to the model that finished the response. */
function getFinalDroppedThinking(
  data: Anthropic.Beta.Messages.BetaRawMessageDeltaEvent
): Record<string, unknown> {
  const dropped = summarizeDroppedThinking(
    (data as WithInputTransformations).input_transformations
  );
  if (dropped == null) {
    return {};
  }
  const model = data.usage.iterations?.findLast(
    (iteration) => iteration.type === 'fallback_message'
  )?.model;
  return {
    [FINAL_DROPPED_THINKING_KEY]:
      model == null ? dropped : { ...dropped, model },
  };
}

function _isAnthropicCompactionBlock(
  block: unknown
): block is Anthropic.Beta.BetaCompactionBlockParam {
  return (
    typeof block === 'object' &&
    block !== null &&
    'type' in block &&
    block.type === 'compaction'
  );
}

const OTHER_REPLAYABLE_BLOCK_TYPES: ReadonlySet<string> = new Set([
  'tool_use',
  'document',
  'server_tool_use',
]);

export function _makeMessageChunkFromAnthropicEvent(
  data: Anthropic.Beta.Messages.BetaRawMessageStreamEvent,
  fields: {
    streamUsage: boolean;
    coerceContentToString: boolean;
  }
): {
  chunk: AIMessageChunk;
} | null {
  const responseMetadata = { model_provider: 'anthropic' };
  if (data.type === 'message_start') {
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    const { content, usage, input_transformations, ...additionalKwargs } =
      data.message as typeof data.message & WithInputTransformations;
    const {
      input_tokens: _inputTokens,
      output_tokens: _outputTokens,
      ...rest
    } = usage;
    const usageMetadata = getAnthropicUsageMetadata(usage);
    return {
      chunk: new AIMessageChunk({
        content: fields.coerceContentToString ? '' : [],
        additional_kwargs: withDroppedThinking(
          additionalKwargs,
          input_transformations
        ),
        usage_metadata: fields.streamUsage ? usageMetadata : undefined,
        response_metadata: {
          ...responseMetadata,
          usage: {
            ...rest,
          },
        },
        id: data.message.id,
      }),
    };
  } else if (data.type === 'message_delta') {
    const messageDeltaResponseMetadata = { ...responseMetadata };
    if ('context_management' in data.delta) {
      Object.assign(messageDeltaResponseMetadata, {
        context_management: data.delta.context_management,
      });
    }
    const deltaUsage: AnthropicUsageData = data.usage;
    const hasInputUsage =
      deltaUsage.input_tokens != null ||
      deltaUsage.cache_creation_input_tokens != null ||
      deltaUsage.cache_read_input_tokens != null;
    const cumulativeUsageMetadata = hasInputUsage
      ? getAnthropicUsageMetadata(deltaUsage)
      : undefined;
    const usageMetadata: UsageMetadata = cumulativeUsageMetadata ?? {
      input_tokens: 0,
      output_tokens: data.usage.output_tokens,
      total_tokens: data.usage.output_tokens,
    };
    return {
      chunk: new AIMessageChunk({
        content: fields.coerceContentToString ? '' : [],
        response_metadata: messageDeltaResponseMetadata,
        additional_kwargs: {
          ...data.delta,
          ...getFinalDroppedThinking(data),
        },
        usage_metadata: fields.streamUsage ? usageMetadata : undefined,
      }),
    };
  } else if (
    data.type === 'content_block_start' &&
    (OTHER_REPLAYABLE_BLOCK_TYPES.has(data.content_block.type) ||
      isAnthropicServerToolResultType(data.content_block.type))
  ) {
    const block = data.content_block;
    const isToolUse =
      block.type === 'tool_use' || block.type === 'server_tool_use';
    const toolCallChunks: ToolCallChunk[] = isToolUse
      ? [{ id: block.id, index: data.index, name: block.name, args: '' }]
      : [];
    const content = [
      { ...block, index: data.index, ...(isToolUse ? { input: '' } : {}) },
    ];
    return {
      chunk: new AIMessageChunk({
        content: fields.coerceContentToString ? '' : content,
        response_metadata: responseMetadata,
        additional_kwargs: {},
        tool_call_chunks: toolCallChunks,
      }),
    };
  } else if (
    data.type === 'content_block_delta' &&
    [
      'text_delta',
      'citations_delta',
      'thinking_delta',
      'signature_delta',
    ].includes(data.delta.type)
  ) {
    if (fields.coerceContentToString && 'text' in data.delta) {
      return {
        chunk: new AIMessageChunk({
          content: data.delta.text,
        }),
      };
    } else {
      const contentBlock: Record<string, unknown> = { ...data.delta };
      if ('citation' in contentBlock) {
        contentBlock.citations = [contentBlock.citation];
        delete contentBlock.citation;
      }
      if (
        contentBlock.type === 'thinking_delta' ||
        contentBlock.type === 'signature_delta'
      ) {
        return {
          chunk: new AIMessageChunk({
            content: [{ index: data.index, ...contentBlock, type: 'thinking' }],
            response_metadata: responseMetadata,
          }),
        };
      }

      return {
        chunk: new AIMessageChunk({
          content: [{ index: data.index, ...contentBlock, type: 'text' }],
          response_metadata: responseMetadata,
        }),
      };
    }
  } else if (
    data.type === 'content_block_delta' &&
    data.delta.type === 'input_json_delta'
  ) {
    const content = [
      {
        // No `type`: core's streaming aggregation merges this partial input into the
        // sibling tool_use/server_tool_use block at the same index, keeping its type.
        // A typed delta block won't merge under core >= 1.1.46 ("keep different block
        // types separate"), which would orphan the input and empty the tool_use input.
        index: data.index,
        input: data.delta.partial_json,
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
      } as any,
    ];
    return {
      chunk: new AIMessageChunk({
        content: fields.coerceContentToString ? '' : content,
        response_metadata: responseMetadata,
        additional_kwargs: {},
        tool_call_chunks: [
          {
            index: data.index,
            args: data.delta.partial_json,
          },
        ],
      }),
    };
  } else if (
    data.type === 'content_block_start' &&
    data.content_block.type === 'text'
  ) {
    const content = data.content_block.text;
    const contentBlock = [
      {
        index: data.index,
        ...data.content_block,
      },
    ];
    return {
      chunk: new AIMessageChunk({
        content: fields.coerceContentToString ? content : contentBlock,
        response_metadata: responseMetadata,
        additional_kwargs: {},
      }),
    };
  } else if (
    data.type === 'content_block_start' &&
    data.content_block.type === 'redacted_thinking'
  ) {
    return {
      chunk: new AIMessageChunk({
        content: fields.coerceContentToString
          ? ''
          : [{ index: data.index, ...data.content_block }],
        response_metadata: responseMetadata,
      }),
    };
  } else if (
    data.type === 'content_block_start' &&
    data.content_block.type === 'thinking'
  ) {
    const content = data.content_block.thinking;
    return {
      chunk: new AIMessageChunk({
        content: fields.coerceContentToString
          ? content
          : [{ index: data.index, ...data.content_block }],
        response_metadata: responseMetadata,
      }),
    };
  } else if (
    data.type === 'content_block_start' &&
    _isAnthropicCompactionBlock(data.content_block)
  ) {
    return {
      chunk: new AIMessageChunk({
        content: fields.coerceContentToString
          ? ''
          : [{ index: data.index, ...data.content_block }],
        response_metadata: responseMetadata,
      }),
    };
  } else if (
    data.type === 'content_block_delta' &&
    data.delta.type === 'compaction_delta'
  ) {
    const content = [
      {
        index: data.index,
        ...data.delta,
        type: 'compaction',
      },
    ];
    return {
      chunk: new AIMessageChunk({
        content: fields.coerceContentToString ? '' : content,
        response_metadata: responseMetadata,
      }),
    };
  }
  return null;
}

export function anthropicResponseToChatMessages(
  messages: AnthropicMessageResponse[],
  responseFields: Record<string, unknown>
): ChatGeneration[] {
  const { input_transformations, ...fields } = responseFields;
  const additionalKwargs = withDroppedThinking(fields, input_transformations);
  const responseMetadata = {
    ...fields,
    model_provider: 'anthropic',
  };
  const usage = additionalKwargs.usage as AnthropicUsageData | null | undefined;
  const usageMetadata = getAnthropicUsageMetadata(usage);
  const [only] = messages;
  /** A lone uncited text block collapses to a string; citations need the block kept. */
  if (
    messages.length === 1 &&
    only.type === 'text' &&
    (only.citations == null || only.citations.length === 0)
  ) {
    return [
      {
        text: only.text,
        message: new AIMessage({
          content: only.text,
          additional_kwargs: additionalKwargs,
          usage_metadata: usageMetadata,
          response_metadata: responseMetadata,
          id: additionalKwargs.id as string,
        }),
      },
    ];
  } else {
    const toolCalls = extractToolCalls(messages);
    const generations: ChatGeneration[] = [
      {
        text: '',
        message: new AIMessage({
          content: toLangChainContent(messages as MessageContentComplex[]),
          additional_kwargs: additionalKwargs,
          tool_calls: toolCalls,
          usage_metadata: usageMetadata,
          response_metadata: responseMetadata,
          id: additionalKwargs.id as string,
        }),
      },
    ];
    return generations;
  }
}

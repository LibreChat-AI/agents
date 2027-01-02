// src/messages/alternation.ts
import { AIMessage, HumanMessage } from '@langchain/core/messages';
import type { BaseMessage, MessageContent } from '@langchain/core/messages';
import type { ProviderMessageProvenancePart } from './provenance';
import type { StrictAlternationTarget } from '@/llm/endpointUrls';
import type { ProviderToolCallIndex } from './toolResultTypes';
import type { ProviderName } from '@/types';
import {
  appendProviderMessageToolCalls,
  appendProviderToolCallDescriptor,
  consumeProviderToolResultPair,
  getBoundedProviderPairingArrayProperty,
  getProviderToolCallPartDescriptor,
  getProviderToolResultPartDescriptor,
} from './toolResultTypes';
import {
  inspectProviderMessageProvenance,
  inspectProviderSourceMessageIds,
  setInvalidProviderMessageProvenance,
  setProviderMessageProvenance,
  stampSyntheticProviderMessage,
} from './provenance';
import { isSyntheticMetaMessage, markVolatileCacheBlock } from './cache';
import { usesReasoningContentReplay } from '@/llm/endpointUrls';
import { requiresStrictAlternation } from '@/llm/providers';
import { getProviderFamily } from '@/llm/providerRegistry';
import { Providers } from '@/common';

/**
 * Built-in providers whose APIs or routed backends specify strict
 * user/assistant alternation (Bedrock Converse, Mistral, OpenRouter, DeepSeek,
 * Moonshot, Google/Vertex AI). First-party OpenAI, Azure, Anthropic, and xAI
 * accept consecutive user turns natively, so they are omitted here and
 * normalized only when routed through a custom base URL or proxy.
 */
export const strictAlternationProviders: ReadonlySet<Providers> = new Set([
  Providers.BEDROCK,
  Providers.MISTRAL,
  Providers.MISTRALAI,
  Providers.OPENROUTER,
  Providers.DEEPSEEK,
  Providers.MOONSHOT,
  Providers.GOOGLE,
  Providers.VERTEXAI,
]);

/**
 * True when every block is a tool result. Both vendored converters already
 * merge adjacent runs of these, and folding one into a text turn would break
 * the tool pairing they depend on — so they are left alone here.
 */
function collectProviderToolCalls(message: BaseMessage): ProviderToolCallIndex {
  const calls: ProviderToolCallIndex = new Map();
  appendProviderMessageToolCalls(message, calls);
  const content = getBoundedProviderPairingArrayProperty(message, 'content');
  if (content != null) {
    for (let index = 0; index < content.length; index++) {
      const descriptor = getProviderToolCallPartDescriptor(content[index]);
      if (descriptor != null) {
        appendProviderToolCallDescriptor(calls, descriptor);
      }
    }
  }
  return calls;
}

function isToolResultMessage(
  message: BaseMessage,
  pairedToolCalls: ProviderToolCallIndex
): boolean {
  const content = getBoundedProviderPairingArrayProperty(message, 'content');
  if (content == null || content.length === 0) {
    return false;
  }
  for (let index = 0; index < content.length; index++) {
    const descriptor = getProviderToolResultPartDescriptor(content[index]);
    if (
      descriptor?.allowHumanMessagePairing !== true ||
      !consumeProviderToolResultPair(descriptor, pairedToolCalls)
    ) {
      return false;
    }
  }
  return true;
}

export interface CoalesceAdjacentUserTurnsOptions {
  /**
   * Keep each joined source turn as separate content blocks instead of
   * concatenating strings with `\n\n`. Used for block-capable prompt-caching
   * providers (Anthropic, OpenRouter, Bedrock) so cache breakpoints anchor on
   * real user blocks without merging trailing volatile meta/hook/dynamic text.
   */
  separateBlocks?: boolean;
  /**
   * Insert a synthetic assistant turn whenever a `tool` message is immediately
   * followed by a `human` message. Required by strict `tool`-role providers
   * (Mistral, Scaleway, Azure AI Foundry, OpenRouter, custom proxies) that
   * reject `role: 'user'` after `role: 'tool'`. Defaults to `false`.
   */
  bridgeToolToUser?: boolean;
}

const TOOL_TO_USER_BRIDGE_TEXT = 'Tool result received.';

function createToolToUserBridgeMessage(): AIMessage {
  return stampSyntheticProviderMessage(
    new AIMessage({
      content: TOOL_TO_USER_BRIDGE_TEXT,
      additional_kwargs: { isMeta: true },
    })
  );
}

/**
 * Whether a strict-alternation request should insert a synthetic assistant
 * turn between a `tool` message and an immediately following `human` message.
 *
 * Excluded:
 * - Anthropic, Bedrock Converse, and Google/Vertex AI: tool results are sent
 *   as `user`/`function` turns rather than a distinct `tool` wire role.
 * - DeepSeek and Moonshot: their thinking-mode APIs require `reasoning_content`
 *   on assistant turns during tool loops and accept `user` after `tool`.
 * - OpenRouter and custom OpenAI-compatible endpoints that replay
 *   `reasoning_content` (`includeReasoningContent: true`), keeping DeepSeek
 *   and Kimi deployments behind routers or proxies untouched.
 */
function shouldBridgeToolToUser(
  provider: ProviderName,
  target?: StrictAlternationTarget
): boolean {
  const family = getProviderFamily(provider);
  if (
    provider === Providers.MISTRAL ||
    provider === Providers.MISTRALAI ||
    family === 'mistral'
  ) {
    return true;
  }
  if (
    provider === Providers.ANTHROPIC ||
    family === 'anthropic' ||
    provider === Providers.BEDROCK ||
    family === 'bedrock' ||
    provider === Providers.GOOGLE ||
    provider === Providers.VERTEXAI ||
    family === 'google' ||
    provider === Providers.DEEPSEEK ||
    provider === Providers.MOONSHOT
  ) {
    return false;
  }
  return !usesReasoningContentReplay(target);
}

/**
 * Resolves strict-alternation coalescing options for one provider request, or
 * `undefined` when the endpoint accepts adjacent user turns as-is.
 */
export function resolveAlternationOptions(
  provider: ProviderName,
  target?: StrictAlternationTarget,
  useLegacyContent?: boolean
): CoalesceAdjacentUserTurnsOptions | undefined {
  if (!requiresStrictAlternation(provider, target)) {
    return undefined;
  }
  return {
    separateBlocks: shouldPreserveCoalescedBlocks(provider, useLegacyContent),
    bridgeToolToUser: shouldBridgeToolToUser(provider, target),
  };
}

/**
 * Whether coalescing for this provider should keep separate content blocks
 * rather than concatenating string turns. Disabled for legacy string-only
 * content mode.
 */
export function shouldPreserveCoalescedBlocks(
  provider: ProviderName,
  useLegacyContent?: boolean
): boolean {
  if (useLegacyContent === true) {
    return false;
  }
  return (
    provider === Providers.ANTHROPIC ||
    provider === Providers.OPENROUTER ||
    provider === Providers.BEDROCK
  );
}

function toBlocks(content: MessageContent): Exclude<MessageContent, string> {
  if (typeof content === 'string') {
    return content === '' ? [] : [{ type: 'text', text: content }];
  }
  return content;
}

function joinStringContents(
  messages: readonly BaseMessage[],
  endIndex = messages.length
): string {
  const contents: string[] = [];
  for (let index = 0; index < endIndex; index++) {
    const content = messages[index].content as string;
    if (content === '') {
      continue;
    }
    contents.push(content);
  }
  return contents.join('\n\n');
}

function joinContents(
  messages: readonly BaseMessage[],
  useBlocks: boolean,
  tagVolatileMetaBlocks: boolean
): MessageContent {
  if (!useBlocks) {
    return joinStringContents(messages);
  }

  const blocks: Exclude<MessageContent, string> = [];
  for (let index = 0; index < messages.length; index++) {
    const message = messages[index];
    const isVolatile = tagVolatileMetaBlocks && isSyntheticMetaMessage(message);
    const contentBlocks = toBlocks(message.content);
    for (let blockIndex = 0; blockIndex < contentBlocks.length; blockIndex++) {
      const block = contentBlocks[blockIndex];
      if (isVolatile && typeof block === 'object' && (block as unknown) != null) {
        blocks.push(markVolatileCacheBlock({ ...block }));
      } else {
        blocks.push(block);
      }
    }
  }
  return blocks;
}

function getHumanMessageProvenanceParts(
  message: BaseMessage
): ProviderMessageProvenancePart[] | null {
  const provenanceState = inspectProviderMessageProvenance(message);
  const sourceMessageIdsState = inspectProviderSourceMessageIds(message);
  if (
    provenanceState.status === 'invalid' ||
    sourceMessageIdsState.status === 'invalid'
  ) {
    return null;
  }
  const sourceMessageIds =
    sourceMessageIdsState.status === 'valid'
      ? sourceMessageIdsState.sourceMessageIds
      : [];
  if (provenanceState.status === 'valid') {
    const parts = [...provenanceState.provenance.parts];
    const representedSourceIds = new Set<string>();
    for (const part of parts) {
      if (part.sourceMessageId != null) {
        representedSourceIds.add(part.sourceMessageId);
      }
    }
    const missingSourceIds = sourceMessageIds.filter(
      (sourceMessageId) => !representedSourceIds.has(sourceMessageId)
    );
    if (
      parts.length === 1 &&
      parts[0].sourceMessageId == null &&
      missingSourceIds.length === 1
    ) {
      return missingSourceIds.map((sourceMessageId) => ({
        ...parts[0],
        sourceMessageId,
      }));
    }
    for (const sourceMessageId of missingSourceIds) {
      parts.push({ attribution: 'user', sourceMessageId });
    }
    return parts;
  }
  return sourceMessageIds.length > 0
    ? sourceMessageIds.map((sourceMessageId) => ({
      attribution: 'user' as const,
      sourceMessageId,
    }))
    : [{ attribution: 'user' }];
}

function hasProviderVisibleContent(message: BaseMessage): boolean {
  return typeof message.content === 'string'
    ? message.content.length > 0
    : message.content.length > 0;
}

/**
 * Merges runs of consecutive human turns into one, for providers that reject
 * them. Purely a wire-shaping pass: it returns a new array of new messages,
 * so graph state and the host's persisted messages keep the per-message
 * identity that steer rendering and the trailing-steer anchor rely on.
 *
 * Tool-result turns are excluded — the converters merge those themselves, and
 * combining one with a text turn would orphan the pairing.
 */
export function coalesceAdjacentUserTurns(
  messages: BaseMessage[],
  options?: CoalesceAdjacentUserTurnsOptions
): BaseMessage[] {
  let result: BaseMessage[] | null = null;
  let pairedToolCalls: ProviderToolCallIndex = new Map();
  let index = 0;
  while (index < messages.length) {
    const first = messages[index];
    if (first.getType() === 'ai') {
      pairedToolCalls = collectProviderToolCalls(first);
      result?.push(first);
      index++;
      continue;
    }
    if (first.getType() !== 'human') {
      result?.push(first);
      index++;
      continue;
    }
    if (isToolResultMessage(first, pairedToolCalls)) {
      result?.push(first);
      index++;
      continue;
    }

    let endIndex = index + 1;
    while (
      endIndex < messages.length &&
      messages[endIndex].getType() === 'human' &&
      !isToolResultMessage(messages[endIndex], pairedToolCalls)
    ) {
      endIndex++;
    }
    const needsBridge =
      options?.bridgeToolToUser === true &&
      index > 0 &&
      messages[index - 1].getType() === 'tool';
    if (endIndex === index + 1) {
      if (needsBridge) {
        result ??= messages.slice(0, index);
        result.push(createToolToUserBridgeMessage());
      }
      result?.push(first);
      pairedToolCalls = new Map();
      index = endIndex;
      continue;
    }
    result ??= messages.slice(0, index);
    if (needsBridge) {
      result.push(createToolToUserBridgeMessage());
    }
    const run = messages.slice(index, endIndex);
    const last = run[run.length - 1];
    let lastNonMeta: BaseMessage | undefined;
    for (let runIndex = run.length - 1; runIndex >= 0; runIndex--) {
      if (!isSyntheticMetaMessage(run[runIndex])) {
        lastNonMeta = run[runIndex];
        break;
      }
    }
    const useBlocks =
      options?.separateBlocks === true ||
      run.some((message) => Array.isArray(message.content));
    const provenanceParts: ProviderMessageProvenancePart[] = [];
    let hasInvalidProvenance = false;
    for (const message of run) {
      if (!hasProviderVisibleContent(message)) {
        continue;
      }
      const messageProvenanceParts = getHumanMessageProvenanceParts(message);
      if (messageProvenanceParts == null) {
        hasInvalidProvenance = true;
        continue;
      }
      for (const part of messageProvenanceParts) {
        provenanceParts.push(part);
      }
    }
    if (provenanceParts.length === 0) {
      provenanceParts.push({ attribution: 'user' });
    }

    const kwargsSource = useBlocks && lastNonMeta != null ? lastNonMeta : last;
    const preservedId = run.find((message) => message.id != null)?.id;
    const sharedName =
      first.name != null &&
      first.name !== '' &&
      run.every((message) => message.name === first.name)
        ? first.name
        : undefined;

    const mergedMessage = new HumanMessage({
      content: joinContents(run, useBlocks, useBlocks && lastNonMeta != null),
      /**
       * When joining into separate blocks with at least one non-meta source,
       * keep the last real user turn's kwargs so the merged message stays
       * cache-anchorable while trailing synthetic/meta blocks carry the
       * non-enumerable volatile flag and are skipped by cache placement.
       * When flattened to a string (legacy/string-only endpoints), keep the
       * last source's kwargs so a trailing volatile turn cannot be pinned.
       */
      additional_kwargs: { ...kwargsSource.additional_kwargs },
      ...(preservedId != null && { id: preservedId }),
      ...(sharedName != null && { name: sharedName }),
    });
    if (hasInvalidProvenance) {
      setInvalidProviderMessageProvenance(mergedMessage);
    } else {
      setProviderMessageProvenance(mergedMessage, provenanceParts);
    }
    result.push(mergedMessage);
    pairedToolCalls = new Map();
    index = endIndex;
  }
  /**
   * Identity on the no-merge path. The pass runs twice for a primary
   * Bedrock/Mistral call — once in `createCallModel` (must precede the cache
   * breakpoint) and once in the `attemptInvoke` funnel (must cover fallback
   * and summarization sends) — so the already-normalized second pass returns
   * the SAME array rather than reallocating a context-sized copy, and
   * callers can cheaply detect "nothing changed" by identity.
   */
  return result ?? messages;
}

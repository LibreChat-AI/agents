import { createHash } from 'node:crypto';
import { AIMessage, isAIMessage } from '@langchain/core/messages';
import type { BaseMessage } from '@langchain/core/messages';
import type { OpenAI as OpenAIClient } from 'openai';
import type * as t from '@/types';

/**
 * OpenAI Responses tool rounds replay their raw output items (ids, status,
 * reasoning) so a restored turn serializes as the live request did. The items
 * travel from the finished model response onto the stored tool call parts and
 * back onto the restored assistant message.
 */

type OutputItem = OpenAIClient.Responses.ResponseOutputItem;

/** `response_metadata` key: digest of the model and endpoint that produced `output`. */
export const OPENAI_RESPONSES_ORIGIN_KEY = '__openai_responses_origin__';

/**
 * Stored responses are kept 30 days. A reasoning item without
 * `encrypted_content` only references that stored copy and is rejected once
 * it expires, so older ones are left out of the replay.
 */
const REASONING_REFERENCE_MAX_AGE_SECONDS = 29 * 24 * 60 * 60;

/**
 * Item types a stored round may replay. Provider tool calls (web search,
 * computer use, MCP) belong to the run that made them and are never replayed
 * from storage.
 */
const REPLAYABLE_ITEM_TYPES: ReadonlySet<string> = new Set([
  'reasoning',
  'function_call',
  'message',
]);

/** Largest serialized size of the items stored for one tool call. */
const MAX_PROVIDER_ITEMS_CHARS = 512_000;

function isReplayableItem(item: OutputItem | null | undefined): boolean {
  return REPLAYABLE_ITEM_TYPES.has(item?.type ?? '');
}

/**
 * Adds a value's serialized length to `total` without building the string:
 * string lengths plus quotes, keys and separators, a fixed width per scalar.
 * Stops counting once past the cap, so an oversized item costs no full walk.
 */
function addSerializedChars(value: unknown, total: number): number {
  if (total > MAX_PROVIDER_ITEMS_CHARS) {
    return total;
  }
  if (typeof value === 'string') {
    return total + value.length + 2;
  }
  if (value == null || typeof value !== 'object') {
    return total + 24;
  }
  let next = total + 2;
  if (Array.isArray(value)) {
    for (const element of value) {
      next = addSerializedChars(element, next + 1);
      if (next > MAX_PROVIDER_ITEMS_CHARS) {
        return next;
      }
    }
    return next;
  }
  const record = value as { [key: string]: unknown };
  for (const key in record) {
    next = addSerializedChars(record[key], next + key.length + 4);
    if (next > MAX_PROVIDER_ITEMS_CHARS) {
      return next;
    }
  }
  return next;
}

export function getResponsesReplayOrigin(
  model: string,
  endpoint: string
): string {
  return createHash('sha256')
    .update(`${model}\n${endpoint}`)
    .digest('hex')
    .slice(0, 16);
}

/**
 * Splits a finished tool round's output after every `function_call`, so each
 * stored call part carries the items that precede it. Items after the last
 * call are left out: text the model wrote after its calls is stored as a text
 * part, which restores as its own message, and replaying it here as well would
 * send it twice.
 */
export function sliceResponsesToolRound(
  message: AIMessage
): t.ProviderOutputItemsEvent['tool_calls'] | undefined {
  const metadata = message.response_metadata;
  const origin = metadata[OPENAI_RESPONSES_ORIGIN_KEY] as unknown;
  const output = metadata.output as unknown;
  if (typeof origin !== 'string' || !Array.isArray(output)) {
    return;
  }
  const createdAt =
    typeof metadata.created_at === 'number' ? metadata.created_at : undefined;
  const slices: t.ProviderOutputItemsEvent['tool_calls'] = [];
  let pending: OutputItem[] = [];
  let pendingChars = 2;
  let pendingReplayable = true;
  for (const item of output as OutputItem[]) {
    pending.push(item);
    if (pendingReplayable) {
      pendingReplayable = isReplayableItem(item);
      pendingChars = addSerializedChars(item, pendingChars + 1);
    }
    if (item.type !== 'function_call') {
      continue;
    }
    if (!pendingReplayable || pendingChars > MAX_PROVIDER_ITEMS_CHARS) {
      return;
    }
    slices.push({
      id: item.call_id,
      providerItems: {
        origin,
        ...(createdAt != null && { created_at: createdAt }),
        items: pending,
      },
    });
    pending = [];
    pendingChars = 2;
    pendingReplayable = true;
  }
  return slices.length > 0 ? slices : undefined;
}

/**
 * A stored call part can be in a different form than the items stored with it
 * (a host or the SDK rewrote the call after the model produced it, as the
 * live request carried it). The part is what the live request sent, so the
 * slice's `function_call` is rewritten to match it. Without parsed object
 * arguments (truncated in storage) the slice is kept as the model sent it.
 */
export function alignProviderItemsWithCall(
  providerItems: t.ProviderOutputItems | undefined,
  call: { id: string; name: string; args: unknown }
): t.ProviderOutputItems | undefined {
  if (
    providerItems == null ||
    call.args == null ||
    typeof call.args !== 'object' ||
    Array.isArray(call.args)
  ) {
    return providerItems;
  }
  /** One walk; the items are copied only from the first one rewritten. */
  const items = providerItems.items;
  let aligned: OutputItem[] | undefined;
  let args: string | undefined;
  for (let index = 0; index < items.length; index++) {
    const item = items[index];
    if (
      item.type === 'function_call' &&
      item.call_id === call.id &&
      item.name !== call.name
    ) {
      aligned ??= items.slice(0, index);
      args ??= JSON.stringify(call.args);
      aligned.push({ ...item, name: call.name, arguments: args });
    } else {
      aligned?.push(item);
    }
  }
  return aligned == null ? providerItems : { ...providerItems, items: aligned };
}

/**
 * Puts a stored tool round back as the provider output of its assistant
 * message. All-or-nothing: every call must carry its slice from the same
 * origin, in the message's call order.
 */
export function restoreResponsesToolRound(
  message: AIMessage,
  slices: ReadonlyArray<t.ProviderOutputItems | undefined>
): void {
  const toolCalls = message.tool_calls ?? [];
  const first = slices[0];
  if (
    first == null ||
    typeof first.origin !== 'string' ||
    slices.length !== toolCalls.length
  ) {
    return;
  }
  /** One walk: each item is checked, sized and matched to the next call. */
  const items: OutputItem[] = [];
  let callIndex = 0;
  for (const slice of slices) {
    if (
      slice == null ||
      slice.origin !== first.origin ||
      !Array.isArray(slice.items) ||
      slice.items.length === 0
    ) {
      return;
    }
    let chars = 2;
    for (const item of slice.items) {
      if (!isReplayableItem(item)) {
        return;
      }
      if (
        item.type === 'function_call' &&
        item.call_id !== toolCalls[callIndex++]?.id
      ) {
        return;
      }
      chars = addSerializedChars(item, chars + 1);
      if (chars > MAX_PROVIDER_ITEMS_CHARS) {
        return;
      }
      items.push(item);
    }
  }
  if (callIndex !== toolCalls.length) {
    return;
  }
  const responseMetadata = {
    ...message.response_metadata,
    output: items,
    [OPENAI_RESPONSES_ORIGIN_KEY]: first.origin,
    ...(first.created_at != null && { created_at: first.created_at }),
  };
  message.response_metadata = responseMetadata;
  message.lc_kwargs.response_metadata = responseMetadata;
}

function isStaleReasoningReference(
  item: OutputItem,
  createdAt: unknown,
  nowSeconds: number
): boolean {
  return (
    item.type === 'reasoning' &&
    (item.encrypted_content == null || item.encrypted_content === '') &&
    typeof createdAt === 'number' &&
    nowSeconds - createdAt > REASONING_REFERENCE_MAX_AGE_SECONDS
  );
}

function withProviderOutput(
  message: AIMessage,
  output: OutputItem[] | undefined
): AIMessage {
  const responseMetadata = { ...message.response_metadata };
  delete responseMetadata.output;
  delete responseMetadata[OPENAI_RESPONSES_ORIGIN_KEY];
  const hasToolCalls = (message.tool_calls?.length ?? 0) > 0;
  return new AIMessage({
    id: message.id,
    name: message.name,
    content:
      output == null && hasToolCalls && message.content === ''
        ? []
        : message.content,
    additional_kwargs: message.additional_kwargs,
    response_metadata:
      output == null
        ? responseMetadata
        : {
          ...responseMetadata,
          output,
          [OPENAI_RESPONSES_ORIGIN_KEY]:
              message.response_metadata[OPENAI_RESPONSES_ORIGIN_KEY],
        },
    tool_calls: message.tool_calls,
    invalid_tool_calls: message.invalid_tool_calls,
    usage_metadata: message.usage_metadata,
  });
}

/**
 * Replays provider output only to the origin that produced it, and never
 * under ZDR (LangChain rebuilds those items without ids). A tool call message
 * left without output drops its empty text so no empty assistant message is
 * sent. Applied per assistant message inside the request's existing
 * projection pass; returns the message itself when nothing changes.
 */
export function createResponsesOutputGate(
  origin: string,
  zdrEnabled: boolean,
  nowSeconds: number
): (message: AIMessage) => AIMessage {
  return (message) =>
    gateMessage(message, origin, zdrEnabled, nowSeconds) as AIMessage;
}

function gateMessage(
  message: BaseMessage,
  origin: string,
  zdrEnabled: boolean,
  nowSeconds: number
): BaseMessage {
  if (!isAIMessage(message)) {
    return message;
  }
  const metadata = message.response_metadata;
  const messageOrigin = metadata[OPENAI_RESPONSES_ORIGIN_KEY] as unknown;
  const output = metadata.output as OutputItem[] | undefined;
  if (messageOrigin == null) {
    const isEmptyToolRound =
      output == null &&
      message.content === '' &&
      (message.tool_calls?.length ?? 0) > 0;
    return isEmptyToolRound ? withProviderOutput(message, undefined) : message;
  }
  if (zdrEnabled || messageOrigin !== origin || !Array.isArray(output)) {
    return withProviderOutput(message, undefined);
  }
  /** Copied only from the first stale reference, so a current output is not reallocated per request. */
  let kept: OutputItem[] | undefined;
  for (let index = 0; index < output.length; index++) {
    const item = output[index];
    if (isStaleReasoningReference(item, metadata.created_at, nowSeconds)) {
      kept ??= output.slice(0, index);
    } else {
      kept?.push(item);
    }
  }
  return kept == null ? message : withProviderOutput(message, kept);
}

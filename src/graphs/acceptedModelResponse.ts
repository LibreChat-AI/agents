import { types } from 'node:util';
import { collapseToolCallChunks } from '@langchain/core/messages';
import type { ToolCall, ToolCallChunk } from '@langchain/core/messages/tool';
import type { AIMessageChunk, BaseMessage } from '@langchain/core/messages';
import type { ModelResponseEvent } from '@/types';
import {
  cloneToolArguments,
  serializeToolArguments,
} from '@/utils/acceptedToolArguments';
import { linkStreamLimitCanonical } from '@/llm/streamLimits';

const MAX_SNAPSHOT_BYTES = 4 * 1024 * 1024;
const MAX_SNAPSHOT_CALLS = 1024;

export class InvalidModelToolCallError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'InvalidModelToolCallError';
  }
}

const LAZY_CALL_FIELDS = ['tool_calls', 'invalid_tool_calls'] as const;

type LazyCalls = Pick<
  ReturnType<typeof collapseToolCallChunks>,
  (typeof LAZY_CALL_FIELDS)[number]
>;

/** Whether the field still has the shape `AIMessageChunk` gives it until it is first set. */
function isLazyCallField(owner: object, field: PropertyKey): boolean {
  if (!LAZY_CALL_FIELDS.some((lazy) => lazy === field)) {
    return false;
  }
  const descriptor = Object.getOwnPropertyDescriptor(owner, field);
  return descriptor?.get != null && descriptor.set != null;
}

function hasLazyCalls(owner: unknown): owner is object {
  return (
    owner !== null &&
    typeof owner === 'object' &&
    !types.isProxy(owner) &&
    LAZY_CALL_FIELDS.some((field) => isLazyCallField(owner, field))
  );
}

function getKwargs(message: object): unknown {
  return Object.getOwnPropertyDescriptor(message, 'lc_kwargs')?.value;
}

/**
 * `AIMessageChunk` works its calls out from `tool_call_chunks` on first read. This does the same
 * from the validated chunks, so no accessor runs, whoever defined it.
 */
function collapseLazyCalls(message: object): LazyCalls | undefined {
  if (
    types.isProxy(message) ||
    (!hasLazyCalls(message) && !hasLazyCalls(getKwargs(message)))
  ) {
    return undefined;
  }
  const chunks = snapshotToolRecords(message, 'tool_call_chunks');
  if (chunks.length === 0) {
    return undefined;
  }
  return collapseToolCallChunks(chunks as ToolCallChunk[]);
}

function settleLazyCallFields(owner: object, calls: LazyCalls): void {
  for (const field of LAZY_CALL_FIELDS) {
    if (isLazyCallField(owner, field)) {
      Object.defineProperty(owner, field, {
        value: calls[field],
        enumerable: true,
        writable: true,
        configurable: true,
      });
    }
  }
}

/**
 * Gives messages from state plain tool-call fields. A checkpoint restores `AIMessageChunk`s with
 * lazy ones, and the code that prunes, measures and projects history does not run accessors.
 */
export function settleLazyToolCalls(messages: readonly BaseMessage[]): void {
  for (const message of messages) {
    try {
      const calls = collapseLazyCalls(message);
      if (calls == null) continue;
      for (const owner of [message, getKwargs(message)]) {
        if (hasLazyCalls(owner)) settleLazyCallFields(owner, calls);
      }
    } catch {
      // Left as it is: the reader decides what to do with a message it cannot trust.
    }
  }
}

/** Detach executable calls before dispatch. Invalid diagnostics remain available
 * for ToolNode to synthesize paired error results; accepted projection rejects them.
 */
export function detachValidatedModelToolCalls(
  message: AIMessageChunk,
  partial = false
): void {
  try {
    const lazyCalls = collapseLazyCalls(message);
    if (lazyCalls != null) settleLazyCallFields(message, lazyCalls);
    // Inspect every collection before replacing any provider-owned data. Raw
    // fragments are read by accounting and handlers even when tool_calls is empty.
    const toolCalls = snapshotToolCalls(message, true, partial);
    const chunks = snapshotToolRecords(message, 'tool_call_chunks');
    const invalid = snapshotToolRecords(message, 'invalid_tool_calls');
    Object.defineProperties(message, {
      tool_calls: {
        value: toolCalls,
        enumerable: true,
        writable: true,
        configurable: true,
      },
      tool_call_chunks: {
        value: chunks,
        enumerable: true,
        writable: true,
        configurable: true,
      },
      invalid_tool_calls: {
        value: invalid,
        enumerable: true,
        writable: true,
        configurable: true,
      },
    });
  } catch (error) {
    throw new InvalidModelToolCallError(
      error instanceof Error
        ? error.message
        : 'Accepted model response contains non-serializable tool calls'
    );
  }
}

/** Inspect original descriptors before a getter, proxy, or custom instance can
 * be normalized away. The bound applies to each model message independently.
 */
function snapshotToolCalls(
  finalResponse: AIMessageChunk,
  allowInvalidDiagnostics: boolean,
  allowFragmentArgs = false
): ToolCall[] {
  // Read own data descriptors, not accessors supplied by a custom model. Invalid
  // diagnostics are rejected in O(1); cloning them can run getters and bypass
  // the valid-call snapshot's byte/count limits.
  if (types.isProxy(finalResponse)) {
    throw new Error(
      'Accepted model response contains non-serializable tool calls'
    );
  }
  const calls = Object.getOwnPropertyDescriptor(finalResponse, 'tool_calls');
  const diagnostics = Object.getOwnPropertyDescriptor(
    finalResponse,
    'invalid_tool_calls'
  );
  const readArray = (descriptor: PropertyDescriptor | undefined): unknown[] => {
    if (descriptor === undefined) return [];
    if (!('value' in descriptor)) {
      throw new Error(
        'Accepted model response contains non-serializable tool calls'
      );
    }
    const value: unknown = descriptor.value;
    if (value === undefined) return [];
    if (types.isProxy(value) || !Array.isArray(value)) {
      throw new Error(
        'Accepted model response contains non-serializable tool calls'
      );
    }
    return value;
  };
  if (readArray(diagnostics).length > 0 && !allowInvalidDiagnostics) {
    throw new Error('Accepted model response contains invalid tool calls');
  }
  const source = readArray(calls);
  if (!allowInvalidDiagnostics && source.length > MAX_SNAPSHOT_CALLS) {
    throw new Error('Accepted model response exceeds snapshot limits');
  }
  const toolCalls: ToolCall[] = [];
  let remaining = allowInvalidDiagnostics ? Infinity : MAX_SNAPSHOT_BYTES;
  for (let index = 0; index < source.length; index++) {
    const entry = Object.getOwnPropertyDescriptor(source, String(index));
    if (entry == null || !('value' in entry) || entry.enumerable !== true) {
      throw new Error(
        'Accepted model response contains non-serializable tool calls'
      );
    }
    const call: unknown = entry.value;
    if (call == null || typeof call !== 'object' || types.isProxy(call)) {
      throw new Error(
        'Accepted model response contains non-serializable tool calls'
      );
    }
    const name = Object.getOwnPropertyDescriptor(call, 'name');
    const originalId = Object.getOwnPropertyDescriptor(call, 'id');
    const originalArgs = Object.getOwnPropertyDescriptor(call, 'args');
    if (
      name == null ||
      !('value' in name) ||
      typeof name.value !== 'string' ||
      originalArgs == null ||
      !('value' in originalArgs) ||
      (originalId != null && !('value' in originalId))
    ) {
      throw new Error(
        'Accepted model response contains non-serializable tool calls'
      );
    }
    const providerId: unknown = originalId?.value;
    if (providerId !== undefined && typeof providerId !== 'string') {
      throw new Error(
        'Accepted model response contains non-serializable tool calls'
      );
    }
    let args: ToolCall['args'];
    if (allowInvalidDiagnostics) {
      // Callback streams may carry a not-yet-plannable argument string. It is
      // safe scalar data, but must not become an accepted executable call.
      args =
        allowFragmentArgs && typeof originalArgs.value === 'string'
          ? (originalArgs.value as unknown as ToolCall['args'])
          : cloneToolArguments(originalArgs.value);
    } else {
      remaining -=
        Buffer.byteLength(name.value, 'utf8') +
        (typeof providerId === 'string'
          ? Buffer.byteLength(providerId, 'utf8')
          : 0);
      const encoded = serializeToolArguments(originalArgs.value, remaining);
      remaining -= Buffer.byteLength(encoded, 'utf8');
      args = JSON.parse(encoded);
    }
    toolCalls.push({
      name: name.value,
      id: providerId,
      args,
      type: 'tool_call',
    });
  }
  return toolCalls;
}

/** Only the accepted final response becomes a host-visible model result. */
export function snapshotAcceptedModelResponse(
  finalResponse: AIMessageChunk,
  id: string,
  agentId: string,
  providerExecutedIds?: ReadonlySet<string>,
  clientDelegatedToolNames?: ReadonlySet<string>
): ModelResponseEvent {
  const toolCalls = snapshotToolCalls(finalResponse, false);
  const hasClientCall = toolCalls.some(
    (call) => clientDelegatedToolNames?.has(call.name) === true
  );
  if (
    hasClientCall &&
    (toolCalls.some(
      (call) =>
        clientDelegatedToolNames?.has(call.name) !== true ||
        (call.id != null && providerExecutedIds?.has(call.id) === true)
    ) ||
      (finalResponse.invalid_tool_calls?.length ?? 0) > 0)
  ) {
    throw new InvalidModelToolCallError(
      'Mixed client and graph-owned tool calls require separate model turns'
    );
  }
  return {
    type: 'model_response',
    id,
    agentId,
    ...(finalResponse.id != null ? { messageId: finalResponse.id } : {}),
    toolCalls,
    toolCallDispositions: toolCalls.map((call) => {
      if (hasClientCall) return 'client';
      return call.id != null && providerExecutedIds?.has(call.id) === true
        ? 'provider'
        : 'sdk';
    }),
    invalidToolCalls: [],
  };
}

/** These records contain only scalar fields, unlike parsed tool arguments. Never
 * spread or iterate provider records until their original descriptors pass.
 */
function snapshotToolRecords(
  message: object,
  field: 'tool_call_chunks' | 'invalid_tool_calls'
): Record<string, unknown>[] {
  function invalid(): never {
    throw new Error(
      'Accepted model response contains non-serializable tool calls'
    );
  }
  const descriptor = Object.getOwnPropertyDescriptor(message, field);
  if (descriptor == null) return [];
  if (!('value' in descriptor)) invalid();
  const source: unknown = descriptor.value;
  if (source === undefined) return [];
  if (source == null || types.isProxy(source) || !Array.isArray(source))
    invalid();
  const result: Record<string, unknown>[] = [];
  for (let index = 0; index < source.length; index++) {
    const entry = Object.getOwnPropertyDescriptor(source, String(index));
    if (entry == null || !('value' in entry)) invalid();
    const record: unknown = entry.value;
    if (record == null || typeof record !== 'object' || types.isProxy(record))
      invalid();
    const copy: Record<string, unknown> = {};
    for (const key of Reflect.ownKeys(record)) {
      if (typeof key !== 'string') invalid();
      const property = Object.getOwnPropertyDescriptor(record, key);
      if (property == null || !('value' in property)) invalid();
      const value: unknown = property.value;
      if (
        value != null &&
        (key === 'index'
          ? typeof value !== 'number' ||
            !Number.isSafeInteger(value) ||
            value < 0
          : typeof value !== 'string')
      )
        invalid();
      Object.defineProperty(copy, key, {
        value,
        enumerable: true,
        writable: true,
        configurable: true,
      });
    }
    result.push(copy);
  }
  return result;
}

function snapshotMessageKwargs(value: unknown, lazyCalls?: LazyCalls): object {
  if (value === null || typeof value !== 'object' || types.isProxy(value)) {
    throw new InvalidModelToolCallError('Invalid model response metadata');
  }
  const copy: object = Object.create(Object.getPrototypeOf(value));
  for (const key of Reflect.ownKeys(value)) {
    const field = Object.getOwnPropertyDescriptor(value, key)!;
    if (typeof key === 'string') {
      field.configurable = true;
      if ('value' in field) {
        field.writable = true;
      } else if (lazyCalls == null || !isLazyCallField(value, key)) {
        throw new InvalidModelToolCallError('Invalid model response metadata');
      }
    }
    Object.defineProperty(copy, key, field);
  }
  if (lazyCalls != null) settleLazyCallFields(copy, lazyCalls);
  return copy;
}

/** Providers can mutate and re-yield records. Inspect a per-emission snapshot,
 * leaving their originals intact, but keep producer/consumer charge identity.
 */
export function snapshotValidatedModelChunk(
  message: AIMessageChunk,
  partial = true
): AIMessageChunk {
  if (types.isProxy(message)) {
    throw new InvalidModelToolCallError(
      'Accepted model response contains non-serializable tool calls'
    );
  }
  const copy = Object.create(Object.getPrototypeOf(message)) as AIMessageChunk;
  const source: object = Object(message);
  let lazyCalls: LazyCalls | undefined;
  try {
    lazyCalls = collapseLazyCalls(source);
  } catch (error) {
    throw new InvalidModelToolCallError((error as Error).message);
  }
  // Thaw string-keyed fields for LangChain; preserve symbol descriptors as-is.
  for (const key of Reflect.ownKeys(source)) {
    const field = Object.getOwnPropertyDescriptor(source, key)!;
    if (typeof key === 'string') {
      field.configurable = true;
      if ('value' in field) {
        field.writable = true;
        if (key === 'lc_kwargs')
          field.value = snapshotMessageKwargs(field.value, lazyCalls);
      }
    }
    Object.defineProperty(copy, key, field);
  }
  if (lazyCalls != null) settleLazyCallFields(copy, lazyCalls);
  detachValidatedModelToolCalls(copy, partial);
  if (partial) linkStreamLimitCanonical(copy, message);
  return copy;
}

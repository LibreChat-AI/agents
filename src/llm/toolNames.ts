import { createHash } from 'node:crypto';
import { BaseChatModel } from '@langchain/core/language_models/chat_models';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import type { ChatModelStreamEvent } from '@langchain/core/language_models/event';
import type { ChatGenerationChunk, ChatResult } from '@langchain/core/outputs';
import type { BaseMessage } from '@langchain/core/messages';
import { GEMINI_PARTS } from '@/llm/google/utils/signatures';

type Rename = (name: string) => string;
type Fields = Record<string, unknown>;

const MIN_TOOL_NAME_MAX_LENGTH = 16;

const DIGEST_LENGTH = 12;

/** Keys that lead to another tool name in a definition, choice, or call. */
const NESTED_KEYS = [
  'function',
  'custom',
  'tool',
  'tools',
  'allowed_tools',
  'toolSpec',
  'functionDeclarations',
] as const;

const CALL_BLOCK_TYPES: ReadonlySet<unknown> = new Set([
  'tool_use',
  'tool_call',
  'tool_call_chunk',
  'invalid_tool_call',
  'function_call',
]);

const CALL_BLOCK_KEYS = ['functionCall', 'functionResponse', 'toolUse'] as const;

const CALL_LIST_KEYS = [
  'tool_calls',
  'tool_call_chunks',
  'invalid_tool_calls',
] as const;

const CHOICE_KEYS = [
  'tool_choice',
  'allowedFunctionNames',
  'allowed_function_names',
] as const;

function isRecord(value: unknown): value is Fields {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function assignFields(target: object, fields: Fields): void {
  for (const key of Object.keys(fields)) {
    Object.defineProperty(target, key, {
      value: fields[key],
      writable: true,
      enumerable: true,
      configurable: true,
    });
  }
}

/** Copies `source` with its class intact; returns it untouched without changes. */
function withFields<T extends object>(source: T, fields: Fields): T {
  if (Object.keys(fields).length === 0) return source;
  const copy = Object.create(
    Object.getPrototypeOf(source),
    Object.getOwnPropertyDescriptors(source)
  ) as T;
  assignFields(copy, fields);
  return copy;
}

function mapFields(
  source: object,
  keys: readonly string[],
  map: (value: unknown) => unknown
): Fields {
  const fields: Fields = {};
  for (const key of keys) {
    const value = (source as Fields)[key];
    if (value == null) continue;
    const mapped = map(value);
    if (mapped !== value) fields[key] = mapped;
  }
  return fields;
}

function mapList(
  list: readonly unknown[],
  map: (value: unknown) => unknown
): readonly unknown[] {
  const mapped = list.map(map);
  return mapped.some((entry, index) => entry !== list[index]) ? mapped : list;
}

/** Renames a tool definition, tool choice, or tool call in any provider shape. */
function renameTool(value: unknown, rename: Rename): unknown {
  if (typeof value === 'string') return rename(value);
  if (Array.isArray(value))
    return mapList(value, (entry) => renameTool(entry, rename));
  if (!isRecord(value)) return value;
  const fields = mapFields(value, NESTED_KEYS, (nested) =>
    typeof nested === 'object' ? renameTool(nested, rename) : nested
  );
  if (typeof value.name === 'string') {
    const name = rename(value.name);
    if (name !== value.name) fields.name = name;
  }
  return withFields(value, fields);
}

/** Other blocks can own a `name` too, such as a file's, so only calls qualify. */
function renameBlock(block: unknown, rename: Rename): unknown {
  if (!isRecord(block)) return block;
  if (CALL_BLOCK_TYPES.has(block.type)) return renameTool(block, rename);
  return withFields(
    block,
    mapFields(block, CALL_BLOCK_KEYS, (call) => renameTool(call, rename))
  );
}

function renameBlocks(value: unknown, rename: Rename): unknown {
  if (!Array.isArray(value)) return value;
  return mapList(value, (block) => renameBlock(block, rename));
}

function getRenamedFields(message: BaseMessage, rename: Rename): Fields {
  const renameCalls = (value: unknown): unknown => renameTool(value, rename);
  const renameAll = (value: unknown): unknown => renameBlocks(value, rename);
  const fields = {
    ...mapFields(message, CALL_LIST_KEYS, renameCalls),
    ...mapFields(message, ['content'], renameAll),
    ...mapFields(message, ['response_metadata'], (metadata) =>
      withFields(
        metadata as Fields,
        mapFields(metadata as Fields, ['output'], renameAll)
      )
    ),
    ...mapFields(message, ['additional_kwargs'], (kwargs) =>
      withFields(kwargs as Fields, {
        ...mapFields(
          kwargs as Fields,
          ['tool_calls', 'function_call'],
          renameCalls
        ),
        ...mapFields(kwargs as Fields, [GEMINI_PARTS], renameAll),
      })
    ),
  };
  /** On every other message type `name` identifies the author. */
  const type = message.getType();
  if (type !== 'tool' && type !== 'function') return fields;
  return { ...fields, ...mapFields(message, ['name'], renameCalls) };
}

/**
 * Maps tool names to what one provider accepts and back. A name within the
 * limit is sent as is. A longer one keeps its readable start and ends in a
 * digest of the full name, so the same tool gets the same short name on every
 * turn and names sharing a long prefix stay apart.
 */
class ToolNames {
  private readonly short = new Map<string, string>();
  private readonly full = new Map<string, string>();
  private readonly taken = new Set<string>();

  constructor(
    readonly limit: number,
    tools: readonly unknown[] = []
  ) {
    const long: string[] = [];
    renameTool(tools, (name) => {
      if (name.length > limit) long.push(name);
      else this.taken.add(name);
      return name;
    });
    /** Sorted so that a digest clash resolves the same way in any tool order. */
    for (const name of long.sort()) this.shorten(name);
  }

  readonly shorten: Rename = (name) => {
    if (name.length <= this.limit) return name;
    const known = this.short.get(name);
    if (known != null) return known;
    const start = name.slice(0, this.limit - DIGEST_LENGTH - 1);
    for (let attempt = 0; ; attempt++) {
      const digest = createHash('sha256')
        .update(attempt === 0 ? name : `${name}:${attempt}`, 'utf8')
        .digest('hex')
        .slice(0, DIGEST_LENGTH);
      const candidate = `${start}_${digest}`;
      if (this.taken.has(candidate)) continue;
      this.taken.add(candidate);
      this.short.set(name, candidate);
      this.full.set(candidate, name);
      return candidate;
    }
  };

  readonly restore: Rename = (name) => this.full.get(name) ?? name;

  /** Whether `text` could still grow into a short name. */
  isPartial(text: string): boolean {
    if (this.taken.has(text)) return false;
    for (const name of this.full.keys()) {
      if (name.startsWith(text)) return true;
    }
    return false;
  }
}

/**
 * Restores streamed names. Some OpenAI-compatible providers split a name over
 * several chunks, so a fragment is held until it completes a short name or can
 * no longer become one.
 */
class StreamNames {
  private readonly held = new Map<string, string>();

  constructor(private readonly names: ToolNames) {}

  restore(chunk: ChatGenerationChunk | undefined): void {
    if (chunk == null) return;
    const message = chunk.message as BaseMessage & {
      tool_call_chunks?: unknown;
    };
    const chunks = this.join(message.tool_call_chunks, 'chunk');
    if (chunks !== message.tool_call_chunks) {
      assignFields(message, { tool_call_chunks: chunks });
    }
    const kwargs = message.additional_kwargs;
    const calls = this.join(kwargs.tool_calls, 'raw');
    if (calls !== kwargs.tool_calls) {
      message.additional_kwargs = {
        ...kwargs,
        tool_calls: calls as typeof kwargs.tool_calls,
      };
    }
    restoreMessage(message, this.names);
  }

  private join(value: unknown, source: string): unknown {
    if (!Array.isArray(value)) return value;
    return mapList(value, (call) => {
      if (!isRecord(call)) return call;
      const key = `${source}:${String(call.index ?? call.id ?? '')}`;
      if (!isRecord(call.function)) return this.joinCall(call, call.args, key);
      const fn = this.joinCall(call.function, call.function.arguments, key);
      return fn === call.function ? call : withFields(call, { function: fn });
    });
  }

  private joinCall(call: Fields, args: unknown, key: string): Fields {
    const held = this.held.get(key) ?? '';
    const part = typeof call.name === 'string' ? call.name : '';
    if (held === '' && part === '') return call;
    const name = held + part;
    /** Arguments follow the whole name, so a fragment cannot grow past them. */
    if ((args == null || args === '') && this.names.isPartial(name)) {
      this.held.set(key, name);
      return withFields(call, { name: '' });
    }
    this.held.delete(key);
    return name === part ? call : withFields(call, { name });
  }
}

function restoreMessage(message: BaseMessage, names: ToolNames): void {
  const fields = getRenamedFields(message, names.restore);
  if (Object.keys(fields).length === 0) return;
  assignFields(message, fields);
  message.lc_kwargs = { ...message.lc_kwargs, ...fields };
}

function restoreEvent(
  event: ChatModelStreamEvent,
  names: ToolNames
): ChatModelStreamEvent {
  const renameAny = (value: unknown): unknown =>
    renameBlock(value, names.restore);
  if (event.event === 'content-block-delta') {
    return withFields(event, {
      delta: withFields(
        event.delta,
        mapFields(event.delta, ['fields'], renameAny)
      ),
    });
  }
  return withFields(event, mapFields(event, ['content'], renameAny));
}

/** Providers hand chunks to the run manager themselves, ahead of the caller. */
function withRestoredTokens(
  manager: CallbackManagerForLLMRun | undefined,
  stream: StreamNames,
  seen: WeakSet<object>
): CallbackManagerForLLMRun | undefined {
  if (manager == null) return undefined;
  const handleLLMNewToken: CallbackManagerForLLMRun['handleLLMNewToken'] = (
    token,
    idx,
    runId,
    parentRunId,
    tags,
    fields
  ) => {
    const chunk = fields?.chunk as ChatGenerationChunk | undefined;
    if (chunk != null && !seen.has(chunk)) {
      seen.add(chunk);
      stream.restore(chunk);
    }
    return manager.handleLLMNewToken(
      token,
      idx,
      runId,
      parentRunId,
      tags,
      fields
    );
  };
  return Object.assign(Object.create(manager) as CallbackManagerForLLMRun, {
    handleLLMNewToken,
  });
}

/** A tool can be forced when binding tools or on a single call. */
function shortenChoice<T extends object>(options: T, names: ToolNames): T {
  return withFields(
    options,
    mapFields(options, CHOICE_KEYS, (choice) =>
      renameTool(choice, names.shorten)
    )
  );
}

function wrapModel<T extends object>(model: T, names: ToolNames): T {
  const { bound } = model as { bound?: unknown };
  if (isRecord(bound)) {
    return withFields(model, { bound: wrapModel(bound, names) });
  }
  if (!(model instanceof BaseChatModel)) return model;

  const source: BaseChatModel = model;
  const shortenAll = (messages: BaseMessage[]): BaseMessage[] =>
    messages.map((message) =>
      withFields(message, getRenamedFields(message, names.shorten))
    );
  const overrides: Partial<BaseChatModel> = {
    /** Both can return a new instance built without these overrides. */
    withConfig: (config) => wrapModel(source.withConfig(config), names),
    _generate: async (messages, options, runManager): Promise<ChatResult> => {
      const result = await source._generate(
        shortenAll(messages),
        shortenChoice(options, names),
        withRestoredTokens(runManager, new StreamNames(names), new WeakSet())
      );
      for (const { message } of result.generations) {
        restoreMessage(message, names);
      }
      return result;
    },
  };
  /** The inherited one reads `_streamResponseChunks`, which is wrapped below. */
  if (
    source._streamChatModelEvents !==
    BaseChatModel.prototype._streamChatModelEvents
  ) {
    overrides._streamChatModelEvents = async function* (
      messages,
      options,
      runManager
    ): AsyncGenerator<ChatModelStreamEvent> {
      for await (const event of source._streamChatModelEvents(
        shortenAll(messages),
        shortenChoice(options, names),
        withRestoredTokens(runManager, new StreamNames(names), new WeakSet())
      )) {
        yield restoreEvent(event, names);
      }
    };
  }
  if (source.bindTools != null) {
    overrides.bindTools = (
      tools,
      kwargs
    ): ReturnType<NonNullable<BaseChatModel['bindTools']>> => {
      const bindNames = new ToolNames(names.limit, tools);
      const bound = source.bindTools!(
        renameTool(tools, bindNames.shorten) as typeof tools,
        kwargs && shortenChoice(kwargs, bindNames)
      );
      return wrapModel(bound, bindNames);
    };
  }
  if (
    source._streamResponseChunks !==
    BaseChatModel.prototype._streamResponseChunks
  ) {
    overrides._streamResponseChunks = async function* (
      messages,
      options,
      runManager
    ): AsyncGenerator<ChatGenerationChunk> {
      const stream = new StreamNames(names);
      const seen = new WeakSet<object>();
      for await (const chunk of source._streamResponseChunks(
        shortenAll(messages),
        shortenChoice(options, names),
        withRestoredTokens(runManager, stream, seen)
      )) {
        if (!seen.has(chunk)) {
          seen.add(chunk);
          stream.restore(chunk);
        }
        yield chunk;
      }
    };
  }
  return withFields(model, overrides as Fields);
}

/**
 * Returns a model that keeps every tool name it sends within `limit`
 * characters and reports the full names back. The mapping sits below LangChain
 * callbacks, so handlers, traces of the conversation, graph state, and tool
 * execution only ever see the full names.
 */
export function limitToolNames<T extends object>(model: T, limit: number): T {
  if (!Number.isInteger(limit) || limit < MIN_TOOL_NAME_MAX_LENGTH) {
    throw new RangeError(
      `toolNameMaxLength must be an integer of at least ${MIN_TOOL_NAME_MAX_LENGTH}`
    );
  }
  return wrapModel(model, new ToolNames(limit));
}

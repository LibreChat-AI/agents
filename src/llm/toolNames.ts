import { createHash } from 'node:crypto';
import { AIMessageChunk } from '@langchain/core/messages';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import { BaseChatModel } from '@langchain/core/language_models/chat_models';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import type { ChatModelStreamEvent } from '@langchain/core/language_models/event';
import type { ToolCallChunk } from '@langchain/core/messages/tool';
import type { BaseMessage } from '@langchain/core/messages';
import type { ChatResult } from '@langchain/core/outputs';
import { GEMINI_PARTS } from '@/llm/google/utils/signatures';

type Rename = (name: string) => string;
type Fields = Record<string, unknown>;
type Aliases = ReadonlyMap<string, string>;
type ToolNameMapping = {
  /** Longest name the provider accepts. Unset sends every name unchanged. */
  limit?: number;
  /** Other names the model may call a tool by, each with the tool's own name. */
  aliases?: Aliases;
};

const MIN_TOOL_NAME_MAX_LENGTH = 16;

const DIGEST_LENGTH = 12;

const NO_ALIASES: Aliases = new Map();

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
  'custom_tool_call',
]);

const CALL_BLOCK_KEYS = [
  'functionCall',
  'functionResponse',
  'toolUse',
] as const;

const CALL_LIST_KEYS = [
  'tool_calls',
  'tool_call_chunks',
  'invalid_tool_calls',
] as const;

/** Call options that name tools. */
const OPTION_KEYS = [
  'tools',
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
 * turn and names sharing a long prefix stay apart. An alias is only ever read
 * from a response, and never in place of a tool that really has that name.
 */
class ToolNames {
  private readonly short = new Map<string, string>();
  private readonly full = new Map<string, string>();
  private readonly taken = new Set<string>();
  private readonly bound = new Set<string>();

  constructor(
    readonly limit: number,
    readonly aliases: Aliases,
    tools?: unknown
  ) {
    if (tools != null) this.reserve(tools);
  }

  /** Short names must be known up front, since a long one may not take them. */
  private reserve(tools: unknown): void {
    const long: string[] = [];
    renameTool(tools, (name) => {
      this.bound.add(name);
      if (name.length > this.limit) long.push(name);
      else this.taken.add(name);
      return name;
    });
    /** Sorted so that a digest clash resolves the same way in any tool order. */
    for (const name of long.sort()) this.shorten(name);
  }

  /** Tools can be given, and one of them forced, on binding or on each call. */
  shortenOptions<T extends object>(options: T): T {
    const { tools } = options as Fields;
    if (tools != null) this.reserve(tools);
    return withFields(
      options,
      mapFields(options, OPTION_KEYS, (value) =>
        renameTool(value, this.shorten)
      )
    );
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

  readonly restore: Rename = (name) => {
    const full = this.full.get(name);
    if (full != null) return full;
    if (this.bound.has(name)) return name;
    return this.aliases.get(name) ?? name;
  };

  /** Whether `text` is a whole name that a response may hold. */
  isKnown(text: string): boolean {
    return (
      this.full.has(text) || this.bound.has(text) || this.aliases.has(text)
    );
  }

  /**
   * Whether `text` could still grow into a name that `restore` reads. An alias
   * usually starts the name of its own tool, so with aliases every name counts.
   */
  isPartial(text: string): boolean {
    if (this.full.has(text)) return false;
    const grows = (names: Iterable<string>): boolean => {
      for (const name of names) {
        if (name.length > text.length && name.startsWith(text)) return true;
      }
      return false;
    };
    if (grows(this.full.keys())) return true;
    if (this.aliases.size === 0) return false;
    return (
      grows(this.aliases.keys()) ||
      grows(this.aliases.values()) ||
      grows(this.bound)
    );
  }
}

/** The part of a streamed call that holds its name and arguments. */
function getCallBody(call: Fields): Fields {
  return isRecord(call.function) ? call.function : call;
}

function mergeCall(held: Fields | undefined, call: Fields): Fields {
  const merged: Fields = { ...held };
  for (const key of Object.keys(call)) {
    if (call[key] != null) merged[key] = call[key];
  }
  return merged;
}

/**
 * Restores streamed names. Some OpenAI-compatible providers split a name over
 * several chunks, so a call is held back while its name could still grow into a
 * short one, and released whole with its first arguments or at the end.
 */
class StreamNames {
  /** The provider and its callbacks hand over the same chunk separately. */
  private readonly restored = new WeakMap<object, ChatGenerationChunk>();
  private readonly heldChunks = new Map<unknown, Fields>();
  private readonly heldCalls = new Map<unknown, Fields>();

  constructor(private readonly names: ToolNames) {}

  restore(chunk: ChatGenerationChunk): ChatGenerationChunk {
    const known = this.restored.get(chunk);
    if (known != null) return known;
    const message = chunk.message as AIMessageChunk;
    const joined = this.getJoinedFields(message);
    const fields = {
      ...joined,
      ...getRenamedFields(withFields(message, joined), this.names.restore),
    };
    const restored =
      Object.keys(fields).length === 0
        ? chunk
        : withFields(chunk, {
          message: withFields(message, {
            ...fields,
            lc_kwargs: { ...message.lc_kwargs, ...fields },
          }),
        });
    this.restored.set(chunk, restored);
    return restored;
  }

  /** The calls still held when the stream ends. */
  flush(): ChatGenerationChunk | undefined {
    if (this.heldChunks.size === 0 && this.heldCalls.size === 0) return;
    const message = new AIMessageChunk({
      content: '',
      tool_call_chunks: [...this.heldChunks.values()] as ToolCallChunk[],
      additional_kwargs: { tool_calls: [...this.heldCalls.values()] as never },
    });
    return new ChatGenerationChunk({
      text: '',
      message: withFields(
        message,
        getRenamedFields(message, this.names.restore)
      ),
    });
  }

  private getJoinedFields(message: AIMessageChunk): Fields {
    const fields: Fields = {};
    const { tool_call_chunks: chunks, additional_kwargs: kwargs } = message;
    const joinedChunks = this.join(chunks, this.heldChunks);
    if (joinedChunks !== chunks) {
      const { tool_calls, invalid_tool_calls, tool_call_chunks } =
        new AIMessageChunk({
          content: '',
          tool_call_chunks: joinedChunks as typeof chunks,
        });
      Object.assign(fields, {
        tool_calls,
        invalid_tool_calls,
        tool_call_chunks,
      });
    }
    const calls = this.join(kwargs.tool_calls, this.heldCalls);
    if (calls !== kwargs.tool_calls) {
      fields.additional_kwargs = { ...kwargs, tool_calls: calls };
    }
    return fields;
  }

  private join(value: unknown, held: Map<unknown, Fields>): unknown {
    const calls: unknown[] = Array.isArray(value) ? value : [];
    const joined: unknown[] = [];
    for (const call of calls) {
      if (!isRecord(call)) {
        joined.push(call);
        continue;
      }
      const key = call.index ?? call.id;
      let earlier = held.get(key);
      held.delete(key);
      /** Some providers give every call of a response the same index. */
      if (earlier?.id != null && call.id != null && earlier.id !== call.id) {
        joined.push(earlier);
        earlier = undefined;
      }
      const whole = this.joinCall(earlier, call);
      const { name, args, arguments: input } = getCallBody(whole);
      /** Arguments follow the whole name, so it cannot grow past them. */
      const isOpen = (args ?? input ?? '') === '';
      if (
        isOpen &&
        typeof name === 'string' &&
        name !== '' &&
        this.names.isPartial(name)
      ) {
        held.set(key, whole);
      } else {
        joined.push(whole);
      }
    }
    const isSame =
      joined.length === calls.length &&
      joined.every((call, index) => call === calls[index]);
    return isSame ? value : joined;
  }

  private joinCall(earlier: Fields | undefined, call: Fields): Fields {
    if (earlier == null) return call;
    const before = getCallBody(earlier);
    const body = getCallBody(call);
    const joined = `${before.name ?? ''}${body.name ?? ''}`;
    /** Some providers repeat the whole name on every chunk instead. */
    const isRepeated =
      body.name === before.name &&
      !this.names.isKnown(joined) &&
      !this.names.isPartial(joined);
    const name = isRepeated ? before.name : joined;
    const whole = mergeCall(earlier, call);
    if (!isRecord(whole.function)) return { ...whole, name };
    return { ...whole, function: { ...mergeCall(before, body), name } };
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
  stream: StreamNames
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
    const chunk = fields?.chunk;
    return manager.handleLLMNewToken(
      token,
      idx,
      runId,
      parentRunId,
      tags,
      chunk != null && 'message' in chunk
        ? { ...fields, chunk: stream.restore(chunk) }
        : fields
    );
  };
  return Object.assign(Object.create(manager) as CallbackManagerForLLMRun, {
    handleLLMNewToken,
  });
}

/** Calls held until the end still have to reach the callbacks. */
async function reportHeld(
  manager: CallbackManagerForLLMRun | undefined,
  chunk: ChatGenerationChunk | undefined
): Promise<void> {
  if (chunk == null) return;
  await manager?.handleLLMNewToken(
    '',
    undefined,
    undefined,
    undefined,
    undefined,
    { chunk }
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
      const stream = new StreamNames(names);
      const result = await source._generate(
        shortenAll(messages),
        names.shortenOptions(options),
        withRestoredTokens(runManager, stream)
      );
      await reportHeld(runManager, stream.flush());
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
      const stream = new StreamNames(names);
      for await (const event of source._streamChatModelEvents(
        shortenAll(messages),
        names.shortenOptions(options),
        withRestoredTokens(runManager, stream)
      )) {
        yield restoreEvent(event, names);
      }
      await reportHeld(runManager, stream.flush());
    };
  }
  if (source.bindTools != null) {
    overrides.bindTools = (
      tools,
      kwargs
    ): ReturnType<NonNullable<BaseChatModel['bindTools']>> => {
      const bindNames = new ToolNames(names.limit, names.aliases, tools);
      const bound = source.bindTools!(
        renameTool(tools, bindNames.shorten) as typeof tools,
        kwargs && bindNames.shortenOptions(kwargs)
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
      for await (const chunk of source._streamResponseChunks(
        shortenAll(messages),
        names.shortenOptions(options),
        withRestoredTokens(runManager, stream)
      )) {
        yield stream.restore(chunk);
      }
      const last = stream.flush();
      if (last == null) return;
      yield last;
      await reportHeld(runManager, last);
    };
  }
  return withFields(model, overrides as Fields);
}

/**
 * Returns a model that keeps every tool name it sends within `limit`
 * characters and reports the full names back, also for a tool called by one of
 * its `aliases`. The mapping sits below LangChain callbacks, so handlers,
 * traces of the conversation, graph state, and tool execution only ever see
 * the full names.
 */
export function mapToolNames<T extends object>(
  model: T,
  { limit, aliases = NO_ALIASES }: ToolNameMapping
): T {
  if (limit == null) {
    if (aliases.size === 0) return model;
    return wrapModel(model, new ToolNames(Infinity, aliases));
  }
  if (!Number.isInteger(limit) || limit < MIN_TOOL_NAME_MAX_LENGTH) {
    throw new RangeError(
      `toolNameMaxLength must be an integer of at least ${MIN_TOOL_NAME_MAX_LENGTH}`
    );
  }
  return wrapModel(model, new ToolNames(limit, aliases));
}

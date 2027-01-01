import { ChatGenerationChunk } from '@langchain/core/outputs';
import { BaseChatModel } from '@langchain/core/language_models/chat_models';
import { RunnableBinding, RunnableSequence } from '@langchain/core/runnables';
import {
  AIMessage,
  AIMessageChunk,
  mergeContent,
} from '@langchain/core/messages';
import type { MessageContentComplex } from '@langchain/core/messages';
import type { ChatResult } from '@langchain/core/outputs';
import type { ProviderTextProtection } from '@/protection/providerText';
import type { ChatModel, ProviderName } from '@/types';
import {
  GEMINI_SIGNATURES,
  RESPONSES_POSITIONS,
  stringMap,
  safetyRatings,
  replayPositions,
  ResponsesTextProjection,
  keys,
  numericMetadata,
  usageMetadata,
  anthropicControls,
  withoutRefusalText,
  refusedField,
} from '@/llm/providerTextControls';
import {
  getStreamedToolCallAdapter,
  getStreamedToolCallSeal,
  STREAMED_TOOL_CALL_ADAPTER_METADATA_KEY,
  STREAMED_TOOL_CALL_SEAL_METADATA_KEY,
} from '@/tools/streamedToolCallSeals';
import {
  createRefusedFieldError,
  ProviderTextAttempt,
  ProviderTextProtectionError,
} from '@/protection/providerText';
import {
  OPENAI_TOOL_CALL_SIGNATURE_ORIGIN_KEY,
  isToolCallSignatureOrigin,
} from '@/llm/openai/streamMetadata';
import {
  GEMINI_PARTS,
  GEMINI_REPLAY_UNSUPPORTED,
  isGeminiReplayParts,
} from '@/llm/google/utils/signatures';
import {
  DROPPED_THINKING_KEY,
  FINAL_DROPPED_THINKING_KEY,
  isDroppedThinking,
} from '@/llm/droppedThinking';
import { isProviderTextInput } from '@/protection/providerTextInput';
import { createProviderTextChunk } from '@/llm/providerTextChunk';
import { preserveModelInvocationContext } from '@/llm/invocation';
import { ProviderTextBatch } from '@/llm/providerTextBatch';
import { getChatModelClass } from '@/llm/providers';
import { Providers } from '@/common';

const additionalKeys = new Set([
  'tool_calls',
  'function_call',
  'reasoning',
  'reasoning_content',
  'reasoning_details',
  'thinking',
  'signature',
]);
const metadataKeys = new Set([
  'finish_reason',
  'stop_reason',
  'stop_sequence',
  'model_name',
  'model',
  'model_provider',
  'system_fingerprint',
  'service_tier',
  'usage',
  'tokenUsage',
  'input_tokens',
  'output_tokens',
  'total_tokens',
  'index',
  'prompt',
  'completion',
  'output_version',
]);
const additionalControls: Readonly<
  Partial<Record<string, (value: unknown) => boolean>>
> = {
  id: (value) => typeof value === 'string',
  type: (value) => value === 'message',
  role: (value) => value === 'assistant',
  model: (value) => typeof value === 'string',
  stop_reason: (value) => value == null || typeof value === 'string',
  stop_sequence: (value) => value == null || typeof value === 'string',
  usage: usageMetadata,
  ...anthropicControls,
  [DROPPED_THINKING_KEY]: isDroppedThinking,
  [FINAL_DROPPED_THINKING_KEY]: isDroppedThinking,
};

const geminiControls: Readonly<
  Partial<Record<string, (value: unknown) => boolean>>
> = {
  [GEMINI_SIGNATURES]: stringMap,
  [GEMINI_PARTS]: isGeminiReplayParts,
  [GEMINI_REPLAY_UNSUPPORTED]: (value) => value === true,
  finishReason: (value) =>
    [
      'STOP',
      'MAX_TOKENS',
      'SAFETY',
      'RECITATION',
      'OTHER',
      'MALFORMED_FUNCTION_CALL',
      'FINISH_REASON_UNSPECIFIED',
    ].includes(String(value)),
  safetyRatings,
  avgLogprobs: (value) => typeof value === 'number' && Number.isFinite(value),
  index: (value) =>
    typeof value === 'number' && Number.isSafeInteger(value) && value >= 0,
};

const controlBlocks = new Set([
  'thinking',
  'redacted_thinking',
  'reasoning',
  'reasoning_content',
  'tool_use',
]);

type TextBlock = MessageContentComplex & {
  type: 'text';
  text: string;
  index?: number;
};

function copyMessage(
  message: AIMessage | AIMessageChunk,
  content: AIMessageChunk['content']
): AIMessageChunk {
  const copied = createProviderTextChunk(message, {
    content,
    id: message.id,
    name: message.name,
    additional_kwargs: withoutRefusalText(message.additional_kwargs),
    response_metadata: withoutRefusalText(message.response_metadata),
    tool_calls: message.tool_calls,
    tool_call_chunks:
      message instanceof AIMessageChunk ? message.tool_call_chunks : undefined,
    invalid_tool_calls: message.invalid_tool_calls,
    usage_metadata: message.usage_metadata,
  });
  // Core resets native diagnostics when no argument chunks are present.
  copied.invalid_tool_calls = message.invalid_tool_calls ?? [];
  copied.lc_kwargs.invalid_tool_calls = copied.invalid_tool_calls;
  return copied;
}

function hasKeys(
  value: unknown,
  keys: readonly string[]
): value is Record<string, unknown> {
  return (
    value != null &&
    typeof value === 'object' &&
    !Array.isArray(value) &&
    Object.keys(value).every((key) => keys.includes(key))
  );
}

function validateMetadata(
  metadata: AIMessageChunk['response_metadata'],
  google = false
): void {
  for (const key of Object.keys(metadata)) {
    const value: unknown = metadata[key];
    let valid: boolean;
    if (google && geminiControls[key] != null) {
      valid = geminiControls[key](value);
    } else if (additionalControls[key] != null) {
      valid = additionalControls[key](value);
    } else if (key === 'contentBlockIndex') {
      valid =
        typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
    } else if (key === STREAMED_TOOL_CALL_ADAPTER_METADATA_KEY) {
      valid = getStreamedToolCallAdapter(metadata) != null;
    } else if (key === STREAMED_TOOL_CALL_SEAL_METADATA_KEY) {
      valid =
        hasKeys(value, ['kind', 'id', 'index']) &&
        getStreamedToolCallSeal(metadata) != null;
    } else if (key === OPENAI_TOOL_CALL_SIGNATURE_ORIGIN_KEY) {
      valid = isToolCallSignatureOrigin(value);
    } else if (key === 'messageStart') {
      valid = hasKeys(value, ['role']) && value.role === 'assistant';
    } else if (key === 'messageStop') {
      valid =
        hasKeys(value, ['stopReason']) && typeof value.stopReason === 'string';
    } else if (key === 'metadata') {
      valid = hasKeys(value, ['usage', 'metrics']) && numericMetadata(value);
    } else if (
      key === 'usage' ||
      key === 'tokenUsage' ||
      key === 'estimatedTokenUsage'
    ) {
      valid = numericMetadata(value);
    } else {
      valid =
        metadataKeys.has(key) &&
        (value == null ||
          typeof value === 'string' ||
          (typeof value === 'number' && Number.isFinite(value)));
    }
    if (!valid) {
      throw createRefusedFieldError(
        refusedField(key, value, additionalControls[key])
      );
    }
  }
}

/** The staged frame may contain provider controls as well as raw prose. */
function batchControls(generation: ChatGenerationChunk): number {
  const message = generation.message as AIMessageChunk;
  if (
    (message.tool_calls?.length ?? 0) > 0 ||
    (message.tool_call_chunks?.length ?? 0) > 0 ||
    (message.invalid_tool_calls?.length ?? 0) > 0 ||
    Object.hasOwn(message.response_metadata, 'output') ||
    generation.text !== message.content
  )
    throw new ProviderTextProtectionError('unsupported');

  for (const key of Object.keys(message.additional_kwargs)) {
    if (
      !Object.hasOwn(additionalControls, key) ||
      additionalControls[key]?.(message.additional_kwargs[key]) !== true
    ) {
      throw new ProviderTextProtectionError('unsupported');
    }
  }
  validateMetadata(message.response_metadata);
  validateMetadata(generation.generationInfo ?? {});
  if (!numericMetadata(message.usage_metadata))
    throw new ProviderTextProtectionError('unsupported');

  let bytes =
    256 + ((message.id?.length ?? 0) + (message.name?.length ?? 0)) * 2;
  for (const record of [
    message.additional_kwargs,
    message.response_metadata,
    generation.generationInfo,
  ]) {
    if (record == null) continue;
    for (const [key, value] of Object.entries(record)) {
      bytes += key.length * 2 + metadataBytes(value);
    }
  }
  return bytes + metadataBytes(message.usage_metadata);
}

/** Called only for already validated scalar or bounded numeric metadata. */
function metadataBytes(value: unknown): number {
  if (typeof value === 'string') return value.length * 2 + 16;
  if (typeof value !== 'object' || value == null) return 16;
  let bytes = 64;
  for (const [key, entry] of Object.entries(value))
    bytes += key.length * 2 + metadataBytes(entry);
  return bytes;
}

function batchChunk(text: string): ChatGenerationChunk | undefined {
  return text === ''
    ? undefined
    : new ChatGenerationChunk({
      text,
      message: new AIMessageChunk({ content: text }),
    });
}

class Candidate {
  private block?: TextBlock;
  private stringContent = false;
  private readonly toolInputIndices = new Set<number>();
  private readonly responses: ResponsesTextProjection;

  constructor(
    private readonly attempt: ProviderTextAttempt,
    private readonly provider?: ProviderName
  ) {
    this.responses = new ResponsesTextProjection(attempt);
  }

  strip(generation: ChatGenerationChunk): ChatGenerationChunk;
  strip(
    generation: ChatGenerationChunk,
    batch: ProviderTextBatch | undefined
  ): ChatGenerationChunk | undefined;
  strip(
    generation: ChatGenerationChunk,
    batch?: ProviderTextBatch
  ): ChatGenerationChunk | undefined {
    const message = generation.message;
    if (!(message instanceof AIMessageChunk))
      throw new ProviderTextProtectionError('unsupported');
    if (batch != null) {
      if (typeof message.content !== 'string')
        throw new ProviderTextProtectionError('unsupported');
      batch.append(message.content);
      if (
        message.id == null &&
        message.name == null &&
        message.usage_metadata == null &&
        Object.keys(message.additional_kwargs).length === 0 &&
        Object.keys(message.response_metadata).length === 0 &&
        Object.keys(generation.generationInfo ?? {}).length === 0
      )
        return undefined;
      return new ChatGenerationChunk({
        text: '',
        message: copyMessage(message, ''),
        generationInfo: generation.generationInfo,
      });
    }
    this.attempt.observeChunk();
    const kwargs = withoutRefusalText(message.additional_kwargs);
    for (const key of Object.keys(kwargs)) {
      if (additionalKeys.has(key)) continue;
      const validate =
        (this.provider === Providers.GOOGLE
          ? geminiControls[key]
          : undefined) ??
        (key === RESPONSES_POSITIONS ? replayPositions : undefined) ??
        (key === '__openai_function_call_ids__' ? stringMap : undefined) ??
        additionalControls[key];
      if (validate == null || !validate(kwargs[key])) {
        throw createRefusedFieldError(refusedField(key, kwargs[key], validate));
      }
    }
    let content: AIMessageChunk['content'];
    if (typeof message.content === 'string') {
      if (message.content && this.block != null)
        throw new ProviderTextProtectionError('unsupported');
      this.stringContent ||= message.content.length > 0;
      const details = message.additional_kwargs.reasoning_details;
      this.attempt.append(
        message.content,
        this.provider === Providers.OPENROUTER &&
          Array.isArray(details) &&
          details.length > 0
      );
      content = '';
    } else {
      content = [];
      for (const block of message.content) {
        if (typeof block === 'string')
          throw new ProviderTextProtectionError('unsupported');
        if (block.type !== 'text') {
          this.admitControl(block, message);
          content.push(block);
          continue;
        }
        if (
          typeof block.text !== 'string' ||
          this.stringContent ||
          Object.keys(block).some(
            (key) =>
              !['type', 'text', 'index', 'annotations', 'phase'].includes(key)
          ) ||
          ('annotations' in block &&
            (!Array.isArray(block.annotations) ||
              block.annotations.length > 0)) ||
          ('phase' in block &&
            block.phase != null &&
            !['commentary', 'final_answer'].includes(String(block.phase)))
        ) {
          throw new ProviderTextProtectionError('unsupported');
        }
        if (this.block != null && this.block.index !== block.index) {
          throw new ProviderTextProtectionError('unsupported');
        }
        this.block ??= { ...block, text: '' } as TextBlock;
        this.attempt.append(block.text);
      }
    }
    const metadata = withoutRefusalText(
      this.responses.strip(message.response_metadata)
    );
    if (!Object.hasOwn(message.response_metadata, 'output'))
      validateMetadata(metadata, this.provider === Providers.GOOGLE);
    validateMetadata(
      generation.generationInfo ?? {},
      this.provider === Providers.GOOGLE
    );
    const stripped = copyMessage(message, content);
    stripped.response_metadata = metadata;
    stripped.lc_kwargs.response_metadata = metadata;
    return new ChatGenerationChunk({
      text: '',
      message: stripped,
      generationInfo: generation.generationInfo,
    });
  }

  private admitControl(
    block: MessageContentComplex,
    message: AIMessageChunk
  ): void {
    const control: {
      type?: string;
      index?: unknown;
      input?: unknown;
      id?: unknown;
      name?: unknown;
    } = block;
    const { type, index, input, id, name } = control;
    const part: unknown = block;
    if (
      this.provider === Providers.GOOGLE &&
      keys(part, ['functionCall', 'thoughtSignature']) &&
      keys(part.functionCall, ['name', 'args', 'id'])
    ) {
      const call = part.functionCall;
      if (
        typeof call.name !== 'string' ||
        (part.thoughtSignature != null &&
          typeof part.thoughtSignature !== 'string') ||
        message.tool_calls?.some(
          (tool) =>
            tool.name === call.name &&
            JSON.stringify(tool.args) === JSON.stringify(call.args)
        ) !== true
      ) {
        throw new ProviderTextProtectionError('unsupported');
      }
      return;
    }
    if (!Object.hasOwn(block, 'type')) {
      if (
        !hasKeys(block, ['index', 'input']) ||
        typeof index !== 'number' ||
        !Number.isSafeInteger(index) ||
        index < 0 ||
        typeof input !== 'string' ||
        !this.toolInputIndices.has(index) ||
        message.tool_call_chunks?.some(
          (call) => call.index === index && call.args === input
        ) !== true
      ) {
        throw new ProviderTextProtectionError('unsupported');
      }
      return;
    }
    if (type == null || !controlBlocks.has(type))
      throw new ProviderTextProtectionError('unsupported');
    if (type === 'tool_use' && index != null) {
      if (
        typeof index !== 'number' ||
        !Number.isSafeInteger(index) ||
        index < 0 ||
        message.tool_call_chunks?.some(
          (call) => call.index === index && call.id === id && call.name === name
        ) !== true
      ) {
        throw new ProviderTextProtectionError('unsupported');
      }
      if (!this.toolInputIndices.has(index)) {
        this.attempt.observeChunk();
        this.toolInputIndices.add(index);
      }
    }
  }

  async canonical(): Promise<ChatGenerationChunk | undefined> {
    const content = await this.attempt.release();
    const metadata = this.responses.canonical(content);
    if (!content && metadata == null) return undefined;
    return new ChatGenerationChunk({
      text: content,
      message: new AIMessageChunk({
        content:
          this.block == null ? content : [{ ...this.block, text: content }],
        response_metadata: metadata,
      }),
    });
  }
}

function clone<T extends object>(value: T): T {
  return Object.create(
    Object.getPrototypeOf(value),
    Object.getOwnPropertyDescriptors(value)
  ) as T;
}

function assertBindingShell(model: RunnableBinding<never, unknown>): void {
  if (
    model.constructor !== RunnableBinding ||
    (model.configFactories?.length ?? 0) > 0 ||
    model.invoke !== RunnableBinding.prototype.invoke ||
    model.batch !== RunnableBinding.prototype.batch ||
    model.stream !== RunnableBinding.prototype.stream ||
    model.transform !== RunnableBinding.prototype.transform ||
    model._streamIterator !== RunnableBinding.prototype._streamIterator
  ) {
    throw new ProviderTextProtectionError('unsupported');
  }
}

function assertInputStep(input: object): void {
  if (isProviderTextInput(input)) return;
  if (input instanceof RunnableBinding) {
    assertBindingShell(input);
    assertInputStep(input.bound);
    return;
  }
  throw new ProviderTextProtectionError('unsupported');
}

function hasStreamingInvocation(
  model: BaseChatModel,
  options?: BaseChatModel['ParsedCallOptions']
): boolean {
  if ('streaming' in model && model.streaming === true) return true;
  const params: unknown = model.invocationParams(options);
  if (params == null || typeof params !== 'object' || Array.isArray(params)) {
    throw new ProviderTextProtectionError('unsupported');
  }
  return 'stream' in params && params.stream != null && params.stream !== false;
}

function usesInternalStreaming(
  model: BaseChatModel,
  options?: BaseChatModel['ParsedCallOptions']
): boolean {
  if (hasStreamingInvocation(model, options)) return true;
  for (const key of ['completions', 'responses'] as const) {
    const delegate: unknown = Reflect.get(model, key);
    if (
      delegate instanceof BaseChatModel &&
      hasStreamingInvocation(delegate, options)
    )
      return true;
  }
  return false;
}

interface BatchInvocation {
  getAttempt: (signal?: AbortSignal) => ProviderTextAttempt;
  dispatchStart?: (attempt: ProviderTextAttempt) => void | Promise<void>;
}

/** Clone only known runnable shells. Never mutate a shared provider or its callback configuration. */
export function withProviderTextBoundary(
  model: ChatModel,
  policy: ProviderTextProtection,
  provider?: ProviderName,
  batchInvocation?: BatchInvocation
): ChatModel {
  const protectedModel = clone(model);
  if (model instanceof RunnableBinding) {
    assertBindingShell(model);
    Object.defineProperty(protectedModel, 'bound', {
      value: withProviderTextBoundary(
        model.bound as ChatModel,
        policy,
        provider,
        batchInvocation
      ),
    });
    return protectedModel;
  }
  if (model instanceof RunnableSequence) {
    if (
      model.constructor !== RunnableSequence ||
      model.invoke !== RunnableSequence.prototype.invoke ||
      model.batch !== RunnableSequence.prototype.batch ||
      model.stream !== RunnableSequence.prototype.stream ||
      model.transform !== RunnableSequence.prototype.transform ||
      model._streamIterator !== RunnableSequence.prototype._streamIterator
    ) {
      throw new ProviderTextProtectionError('unsupported');
    }
    const steps = model.steps;
    for (let index = 0; index < steps.length - 1; index++)
      assertInputStep(steps[index]);
    Object.defineProperty(protectedModel, 'last', {
      value: withProviderTextBoundary(
        steps[steps.length - 1] as ChatModel,
        policy,
        provider,
        batchInvocation
      ),
    });
    return protectedModel;
  }
  if (!(model instanceof BaseChatModel) || model.cache != null) {
    throw new ProviderTextProtectionError('unsupported');
  }
  if (
    model.transform !== BaseChatModel.prototype.transform ||
    model._streamIterator !== BaseChatModel.prototype._streamIterator ||
    model.generate !== BaseChatModel.prototype.generate ||
    model.generatePrompt !== BaseChatModel.prototype.generatePrompt ||
    model._generateUncached !== BaseChatModel.prototype._generateUncached
  ) {
    throw new ProviderTextProtectionError('unsupported');
  }
  if (
    model.stream !== BaseChatModel.prototype.stream ||
    model.invoke !== BaseChatModel.prototype.invoke
  ) {
    const openAI = getChatModelClass(Providers.OPENAI);
    if (
      model.stream !== openAI.prototype.stream ||
      model.invoke !== openAI.prototype.invoke
    ) {
      throw new ProviderTextProtectionError('unsupported');
    }
  }
  if (model.disableStreaming && usesInternalStreaming(model)) {
    throw new ProviderTextProtectionError('unsupported');
  }
  if (policy.batching != null && provider !== Providers.OPENAI) {
    throw new ProviderTextProtectionError('unsupported');
  }
  const protectedChat = clone(model);
  protectedChat._streamResponseChunks = async function* (
    messages,
    options,
    runManager
  ): AsyncGenerator<ChatGenerationChunk> {
    const attempt =
      batchInvocation?.getAttempt(options.signal) ??
      new ProviderTextAttempt(policy, options.signal);
    const candidate = new Candidate(attempt, provider);
    const batch =
      policy.batching == null
        ? undefined
        : new ProviderTextBatch(attempt, policy.batching, batchControls);
    let completed = false;
    let source: AsyncGenerator<ChatGenerationChunk> | undefined;
    try {
      if (batch != null) {
        const ready = batchInvocation?.dispatchStart?.(attempt);
        if (ready != null) await ready;
      }
      source = model._streamResponseChunks(
        messages,
        preserveModelInvocationContext(
          options,
          { ...options, signal: attempt.signal },
          runManager
        ),
        undefined
      );
      for (;;) {
        const next =
          batch == null
            ? await attempt.wait(source.next())
            : await batch.read(source);
        attempt.check();
        if (next !== 'flush' && next.done === true) break;
        const chunk =
          next === 'flush'
            ? batchChunk(await batch!.flush(false))
            : candidate.strip(next.value, batch);
        if (chunk == null) continue;
        attempt.check();
        if (batch != null && chunk.text !== '') attempt.markTextPublished();
        yield chunk;
        if (batch != null) attempt.check();
        const notification = runManager?.handleLLMNewToken(
          chunk.text,
          undefined,
          undefined,
          undefined,
          undefined,
          { chunk }
        );
        if (batch != null && notification != null)
          await attempt.wait(notification, false);
        else await notification;
      }
      const canonical =
        batch == null
          ? await candidate.canonical()
          : batchChunk(await batch.flush(true));
      attempt.check();
      if (canonical != null) {
        if (batch != null) attempt.markTextPublished();
        yield canonical;
        attempt.check();
        const notification = runManager?.handleLLMNewToken(
          canonical.text,
          undefined,
          undefined,
          undefined,
          undefined,
          { chunk: canonical }
        );
        if (batch != null && notification != null)
          await attempt.wait(notification, false);
        else await notification;
      }
      completed = true;
    } catch (error) {
      if (batch == null) throw error;
      attempt.check();
      const safe =
        error instanceof ProviderTextProtectionError
          ? error
          : new ProviderTextProtectionError('unavailable');
      attempt.stop(safe);
      throw safe;
    } finally {
      if (batch != null) {
        batch.close();
        if (!completed)
          attempt.stop(new ProviderTextProtectionError('cancelled'));
      }
      try {
        if (source != null)
          void attempt.wait(source.return(undefined)).catch(() => {});
      } finally {
        attempt.finish();
      }
    }
  };
  protectedChat._streamChatModelEvents =
    BaseChatModel.prototype._streamChatModelEvents;
  protectedChat._generate = async function (
    messages,
    options,
    runManager
  ): Promise<ChatResult> {
    if (policy.batching != null || usesInternalStreaming(model, options)) {
      throw new ProviderTextProtectionError('unsupported');
    }
    const attempt = new ProviderTextAttempt(policy, options.signal);
    try {
      const result = await attempt.wait(
        model._generate(
          messages,
          preserveModelInvocationContext(
            options,
            { ...options, signal: attempt.signal },
            runManager
          ),
          undefined
        )
      );
      attempt.check();
      const llmOutput =
        result.llmOutput && withoutRefusalText(result.llmOutput);
      if (llmOutput != null)
        validateMetadata(llmOutput, provider === Providers.GOOGLE);
      if (result.generations.length !== 1)
        throw new ProviderTextProtectionError('unsupported');
      const generation = result.generations[0];
      if (!(generation.message instanceof AIMessage))
        throw new ProviderTextProtectionError('unsupported');
      const message =
        generation.message instanceof AIMessageChunk
          ? generation.message
          : copyMessage(generation.message, generation.message.content);
      const candidate = new Candidate(attempt, provider);
      const stripped = candidate.strip(
        new ChatGenerationChunk({ ...generation, message })
      );
      const canonical = await candidate.canonical();
      attempt.check();
      const released =
        canonical == null
          ? stripped
          : new ChatGenerationChunk({
            text: canonical.text,
            message: copyMessage(
                stripped.message as AIMessageChunk,
                mergeContent(
                  stripped.message.content,
                  canonical.message.content
                )
            ),
            generationInfo: stripped.generationInfo,
          });
      if (canonical != null) {
        released.message.response_metadata = {
          ...released.message.response_metadata,
          ...canonical.message.response_metadata,
        };
        released.message.lc_kwargs.response_metadata =
          released.message.response_metadata;
      }
      return { ...result, llmOutput, generations: [released] };
    } finally {
      attempt.finish();
    }
  };
  return protectedChat;
}

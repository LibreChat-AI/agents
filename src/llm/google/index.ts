/* eslint-disable @typescript-eslint/ban-ts-comment */
import { AIMessageChunk } from '@langchain/core/messages';
import { ChatGenerationChunk } from '@langchain/core/outputs';
import { ChatGoogleGenerativeAI } from '@langchain/google-genai';
import { getEnvironmentVariable } from '@langchain/core/utils/env';
import {
  FunctionCallingMode,
  GoogleGenerativeAIRequestInputError,
} from '@google/generative-ai';
import type {
  GenerateContentRequest,
  CachedContent,
  ModelParams,
  RequestOptions,
  SafetySetting,
  ToolConfig,
} from '@google/generative-ai';
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager';
import type { BaseMessage, UsageMetadata } from '@langchain/core/messages';
import type { GeminiApiUsageMetadata, InputTokenDetails } from './types';
import type { GoogleClientOptions } from '@/types';
import {
  convertResponseContentToChatGenerationChunk,
  convertBaseMessagesToContent,
  dropUnsupportedModelTurnPrefill,
  mapGenerateContentResultToChatResult,
} from './utils/common';
import { smoothGenerationChunks } from '@/llm/stream/chunkAdapters';
import { resolveStreamDelay } from '@/llm/stream/smoother';
import { isGemini3PlusModel } from './utils/versions';
import { GoogleTransport } from './transport';
import { retryGoogleFailure } from './retry';

type GoogleToolConfigWithServerSideInvocations = ToolConfig & {
  includeServerSideToolInvocations?: boolean;
  functionCallingConfig?: Omit<
    NonNullable<ToolConfig['functionCallingConfig']>,
    'mode'
  > & {
    mode?:
      | NonNullable<ToolConfig['functionCallingConfig']>['mode']
      | 'VALIDATED';
  };
};

export class CustomChatGoogleGenerativeAI extends ChatGoogleGenerativeAI {
  _lc_stream_delay: number;
  private transport: GoogleTransport;
  thinkingConfig?: ChatGoogleGenerativeAI['thinkingConfig'];
  includeServerSideToolInvocations?: boolean;

  /**
   * Override to add gemini-3 model support for multimodal and function calling thought signatures
   */
  /** Gemini 3 and later accept image, audio, video and PDF input. */
  get _isMultimodalModel(): boolean {
    return (
      this.model.startsWith('gemini-1.5') ||
      this.model.startsWith('gemini-2') ||
      (this.model.startsWith('gemma-3-') &&
        !this.model.startsWith('gemma-3-1b')) ||
      isGemini3PlusModel(this.model)
    );
  }

  constructor(fields: GoogleClientOptions) {
    // The upstream type omits Hydrogen's XHIGH level; the API accepts it unchanged.
    const thinkingConfig =
      fields.thinkingConfig as ChatGoogleGenerativeAI['thinkingConfig'];
    super({
      ...fields,
      thinkingConfig,
      onFailedAttempt: fields.onFailedAttempt ?? retryGoogleFailure,
    });

    this._lc_stream_delay = resolveStreamDelay(fields._lc_stream_delay);
    this.model = fields.model.replace(/^models\//, '');

    this.maxOutputTokens = fields.maxOutputTokens ?? this.maxOutputTokens;

    if (this.maxOutputTokens != null && this.maxOutputTokens < 0) {
      throw new Error('`maxOutputTokens` must be a positive integer');
    }

    this.temperature = fields.temperature ?? this.temperature;
    if (
      this.temperature != null &&
      (this.temperature < 0 || this.temperature > 2)
    ) {
      throw new Error('`temperature` must be in the range of [0.0,2.0]');
    }

    this.topP = fields.topP ?? this.topP;
    if (this.topP != null && this.topP < 0) {
      throw new Error('`topP` must be a positive integer');
    }

    if (this.topP != null && this.topP > 1) {
      throw new Error('`topP` must be below 1.');
    }

    this.topK = fields.topK ?? this.topK;
    if (this.topK != null && this.topK < 0) {
      throw new Error('`topK` must be a positive integer');
    }

    this.stopSequences = fields.stopSequences ?? this.stopSequences;

    this.apiKey = fields.apiKey ?? getEnvironmentVariable('GOOGLE_API_KEY');
    if (this.apiKey == null || this.apiKey === '') {
      throw new Error(
        'Please set an API key for Google GenerativeAI ' +
          'in the environment variable GOOGLE_API_KEY ' +
          'or in the `apiKey` field of the ' +
          'ChatGoogleGenerativeAI constructor'
      );
    }

    this.safetySettings = fields.safetySettings ?? this.safetySettings;
    if (this.safetySettings && this.safetySettings.length > 0) {
      const safetySettingsSet = new Set(
        this.safetySettings.map((s) => s.category)
      );
      if (safetySettingsSet.size !== this.safetySettings.length) {
        throw new Error(
          'The categories in `safetySettings` array must be unique'
        );
      }
    }

    this.thinkingConfig = thinkingConfig ?? this.thinkingConfig;
    this.includeServerSideToolInvocations =
      fields.includeServerSideToolInvocations ??
      this.includeServerSideToolInvocations;

    this.streaming = fields.streaming ?? this.streaming;
    this.json = fields.json;

    this.transport = new GoogleTransport(
      this.apiKey,
      {
        model: this.model,
        safetySettings: this.safetySettings as SafetySetting[],
        generationConfig: {
          stopSequences: this.stopSequences,
          maxOutputTokens: this.maxOutputTokens,
          temperature: this.temperature,
          topP: this.topP,
          topK: this.topK,
          ...(this.json != null
            ? { responseMimeType: 'application/json' }
            : {}),
        },
      },
      {
        apiVersion: fields.apiVersion,
        baseUrl: fields.baseUrl,
        customHeaders: fields.customHeaders,
      }
    );
    // @ts-ignore - The parent keeps its transport private.
    this.client = this.transport;
    this.streamUsage = fields.streamUsage ?? this.streamUsage;
  }

  useCachedContent(
    cachedContent: CachedContent,
    modelParams?: ModelParams,
    requestOptions?: RequestOptions
  ): void {
    if (this.apiKey == null || this.apiKey === '') return;
    if (
      cachedContent.name == null ||
      cachedContent.name === '' ||
      cachedContent.model == null ||
      cachedContent.model === ''
    ) {
      throw new GoogleGenerativeAIRequestInputError(
        'Cached content must contain `name` and `model` fields.'
      );
    }
    if (
      modelParams?.model != null &&
      modelParams.model !== '' &&
      modelParams.model.replace(/^models\//, '') !==
        cachedContent.model.replace(/^models\//, '')
    ) {
      throw new GoogleGenerativeAIRequestInputError(
        'Different model specified in modelParams and cachedContent.'
      );
    }
    if (
      modelParams?.systemInstruction != null &&
      modelParams.systemInstruction !== '' &&
      cachedContent.systemInstruction != null &&
      cachedContent.systemInstruction !== '' &&
      modelParams.systemInstruction !== cachedContent.systemInstruction
    ) {
      throw new GoogleGenerativeAIRequestInputError(
        'Different systemInstruction specified in modelParams and cachedContent.'
      );
    }
    this.transport = new GoogleTransport(
      this.apiKey,
      {
        ...modelParams,
        model: cachedContent.model,
        systemInstruction: cachedContent.systemInstruction,
        tools: cachedContent.tools,
        toolConfig: cachedContent.toolConfig,
      },
      requestOptions,
      cachedContent.name
    );
    // @ts-ignore - The parent keeps its transport private.
    this.client = this.transport;
  }

  static lc_name(): 'LibreChatGoogleGenerativeAI' {
    return 'LibreChatGoogleGenerativeAI';
  }

  /**
   * Helper function to convert Gemini API usage metadata to LangChain format
   * Includes support for cached tokens and tier-based tracking for gemini-3-pro-preview
   */
  private _convertToUsageMetadata(
    usageMetadata: GeminiApiUsageMetadata | undefined,
    model: string
  ): UsageMetadata | undefined {
    if (!usageMetadata) {
      return undefined;
    }

    const output: UsageMetadata = {
      input_tokens: usageMetadata.promptTokenCount ?? 0,
      output_tokens:
        (usageMetadata.candidatesTokenCount ?? 0) +
        (usageMetadata.thoughtsTokenCount ?? 0),
      total_tokens: usageMetadata.totalTokenCount ?? 0,
    };

    // Gemini omits `cachedContentTokenCount` on a miss; a response that carries usage reports zero reads
    output.input_token_details = {
      ...output.input_token_details,
      cache_read: usageMetadata.cachedContentTokenCount ?? 0,
    };

    // gemini-3-pro-preview has bracket based tracking of tokens per request
    if (model === 'gemini-3-pro-preview') {
      const over200k = Math.max(
        0,
        (usageMetadata.promptTokenCount ?? 0) - 200000
      );
      const cachedOver200k = Math.max(
        0,
        (usageMetadata.cachedContentTokenCount ?? 0) - 200000
      );
      if (over200k > 0) {
        output.input_token_details = {
          ...output.input_token_details,
          over_200k: over200k,
        } as InputTokenDetails;
      }
      if (cachedOver200k) {
        output.input_token_details = {
          ...output.input_token_details,
          cache_read_over_200k: cachedOver200k,
        } as InputTokenDetails;
      }
    }

    return output;
  }

  invocationParams(
    options?: this['ParsedCallOptions']
  ): Omit<GenerateContentRequest, 'contents'> {
    const params = super.invocationParams(options);
    if (
      this.includeServerSideToolInvocations === true &&
      Array.isArray(params.tools) &&
      params.tools.length > 0
    ) {
      const toolConfig = params.toolConfig as
        | GoogleToolConfigWithServerSideInvocations
        | undefined;
      const functionCallingConfig = toolConfig?.functionCallingConfig;
      params.toolConfig = {
        ...toolConfig,
        ...(functionCallingConfig?.mode === FunctionCallingMode.AUTO
          ? {
            functionCallingConfig: {
              ...functionCallingConfig,
              mode: 'VALIDATED',
            },
          }
          : {}),
        includeServerSideToolInvocations: true,
      } as ToolConfig;
    }
    return params;
  }

  async _generate(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun
  ): Promise<import('@langchain/core/outputs').ChatResult> {
    const prompt = convertBaseMessagesToContent(
      messages,
      this._isMultimodalModel,
      this.useSystemInstruction,
      this.model
    );
    let actualPrompt = prompt;
    let systemInstruction: GenerateContentRequest['systemInstruction'];
    if (prompt?.[0].role === 'system') {
      [systemInstruction] = prompt;
      actualPrompt = prompt.slice(1);
    }
    actualPrompt = dropUnsupportedModelTurnPrefill(actualPrompt, this.model);
    const parameters = this.invocationParams(options);
    const request = {
      ...parameters,
      ...(systemInstruction != null ? { systemInstruction } : {}),
      contents: actualPrompt ?? [],
    };

    const res = await this.caller.callWithOptions(
      { signal: options.signal },
      async () =>
        this.transport.generateContent(request, { signal: options.signal })
    );

    const response = res.response;
    const usageMetadata = this._convertToUsageMetadata(
      response.usageMetadata as GeminiApiUsageMetadata | undefined,
      this.model
    );

    const generationResult = mapGenerateContentResultToChatResult(response, {
      usageMetadata,
      model: this.model,
    });

    await runManager?.handleLLMNewToken(
      generationResult.generations[0]?.text || '',
      undefined,
      undefined,
      undefined,
      undefined,
      undefined
    );
    return generationResult;
  }

  async *_streamResponseChunks(
    messages: BaseMessage[],
    options: this['ParsedCallOptions'],
    runManager?: CallbackManagerForLLMRun
  ): AsyncGenerator<ChatGenerationChunk> {
    const controller = new AbortController();
    const upstreamSignal = options.signal
      ? AbortSignal.any([options.signal, controller.signal])
      : controller.signal;
    try {
      yield* smoothGenerationChunks({
        chunks: this._streamProviderChunks(messages, {
          ...options,
          signal: upstreamSignal,
        }),
        delayMs: this._lc_stream_delay,
        signal: options.signal,
        runManager,
        abortUpstream: () => controller.abort(),
      });
    } finally {
      controller.abort();
    }
  }

  private async *_streamProviderChunks(
    messages: BaseMessage[],
    options: this['ParsedCallOptions']
  ): AsyncGenerator<ChatGenerationChunk> {
    const prompt = convertBaseMessagesToContent(
      messages,
      this._isMultimodalModel,
      this.useSystemInstruction,
      this.model
    );
    let actualPrompt = prompt;
    let systemInstruction: GenerateContentRequest['systemInstruction'];
    if (prompt?.[0].role === 'system') {
      [systemInstruction] = prompt;
      actualPrompt = prompt.slice(1);
    }
    actualPrompt = dropUnsupportedModelTurnPrefill(actualPrompt, this.model);
    const parameters = this.invocationParams(options);
    const request = {
      ...parameters,
      ...(systemInstruction != null ? { systemInstruction } : {}),
      contents: actualPrompt ?? [],
    };
    const stream = await this.caller.callWithOptions(
      { signal: options.signal },
      async () => {
        const { stream } = await this.transport.generateContentStream(request, {
          signal: options.signal,
        });
        return stream;
      }
    );

    let index = 0;
    let lastUsageMetadata: UsageMetadata | undefined;
    for await (const response of stream) {
      if (
        'usageMetadata' in response &&
        this.streamUsage !== false &&
        options.streamUsage !== false
      ) {
        lastUsageMetadata = this._convertToUsageMetadata(
          response.usageMetadata as GeminiApiUsageMetadata | undefined,
          this.model
        );
      }

      const chunk = convertResponseContentToChatGenerationChunk(response, {
        usageMetadata: undefined,
        model: this.model,
        index,
      });
      index += 1;
      if (!chunk) {
        continue;
      }

      yield chunk;
    }

    if (lastUsageMetadata) {
      yield new ChatGenerationChunk({
        text: '',
        message: new AIMessageChunk({
          content: '',
          usage_metadata: lastUsageMetadata,
        }),
      });
    }
  }
}

export {
  GEMINI_PARTS,
  GEMINI_REPLAY_UNSUPPORTED,
  captureGeminiReplayParts,
  restoreGeminiReplayParts,
  isGeminiReplayParts,
} from './utils/signatures';
export type { GeminiReplayPart } from './utils/signatures';

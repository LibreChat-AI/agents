import type { ChatOpenAICallOptions } from '@langchain/openai';
import type { Runnable } from '@langchain/core/runnables';
import type * as t from '@/types';
import {
  isOpenAILike,
  isLibreChatOpenAIModel,
  constructorChainHasLcName,
} from '@/utils';
import { getProviderFamily } from '@/llm/providerRegistry';
import { getChatModelClass } from '@/llm/providers';
import { mapToolNames } from '@/llm/toolNames';
import { Providers } from '@/common';

type InitializeModelParams<P extends t.ProviderName> = {
  provider: P;
  tools?: t.GraphTools;
  /** Other names the model may call a tool by, each with the tool's own name. */
  toolNameAliases?: ReadonlyMap<string, string>;
  disableToolCalling?: boolean;
} & (
  | {
      override: t.ChatModelInstance;
      clientOptions?: t.ProviderOptionsFor<P>;
    }
  | ([P] extends [keyof t.ProviderOptionsMap]
      ? {
          override?: t.ChatModelInstance;
          clientOptions?: t.ProviderOptionsFor<P>;
        }
      : object extends t.ProviderOptionsFor<P>
        ? {
            override?: t.ChatModelInstance;
            clientOptions?: t.ProviderOptionsFor<P>;
          }
        : {
            override?: undefined;
            clientOptions: t.ProviderOptionsFor<P>;
          })
);

const VERTEX_LC_NAMES: ReadonlySet<string> = new Set(['ChatVertexAI']);

/** Structural stand-in for `instanceof ChatVertexAI`: matches both builds of
 *  `@langchain/google-vertexai`, while this package's own vertex class reports
 *  `LibreChatVertexAI` and keeps failing this guard exactly as it did under
 *  `instanceof`. */
function isLangchainVertexModel(
  model: unknown
): model is import('@langchain/google-vertexai').ChatVertexAI {
  return constructorChainHasLcName(model, VERTEX_LC_NAMES);
}

/**
 * Creates a chat model instance for a given built-in or host-registered
 * provider, applies provider-specific field assignments, and optionally binds
 * tools.
 */
export function initializeModel<P extends t.ProviderName>({
  provider,
  clientOptions,
  tools,
  toolNameAliases,
  disableToolCalling,
  override,
}: InitializeModelParams<P>): Runnable {
  const { toolNameMaxLength, ...providerOptions } = (clientOptions ??
    {}) as t.ToolNameOptions;
  const model =
    override ??
    new (getChatModelClass(provider))(
      (toolNameMaxLength == null
        ? (clientOptions ?? {})
        : providerOptions) as t.ProviderOptionsFor<P>
    );

  if (isOpenAILike(provider) && isLibreChatOpenAIModel(model)) {
    const opts = clientOptions as t.OpenAIClientOptions | undefined;
    if (opts) {
      model.temperature = opts.temperature as number;
      model.topP = opts.topP as number;
      model.frequencyPenalty = opts.frequencyPenalty as number;
      model.presencePenalty = opts.presencePenalty as number;
      model.n = opts.n as number;
    }
  } else if (provider === Providers.VERTEXAI && isLangchainVertexModel(model)) {
    const opts = clientOptions as t.VertexAIClientOptions | undefined;
    if (opts) {
      model.temperature = opts.temperature as number;
      model.topP = opts.topP as number;
      model.topK = opts.topK as number;
      model.topLogprobs = opts.topLogprobs as number;
      model.frequencyPenalty = opts.frequencyPenalty as number;
      model.presencePenalty = opts.presencePenalty as number;
      model.maxOutputTokens = opts.maxOutputTokens as number;
    }
  }

  const served = mapToolNames(model, {
    limit: toolNameMaxLength,
    aliases: toolNameAliases,
  });

  if (!tools || tools.length === 0) {
    return served;
  }

  if (!('bindTools' in served) || typeof served.bindTools !== 'function') {
    throw new TypeError(
      `LLM provider does not support tool binding: ${provider}`
    );
  }

  const family = getProviderFamily(provider);
  const canDisableTools =
    family === 'openai' ||
    family === 'google' ||
    provider === Providers.MOONSHOT;
  if (disableToolCalling === true && canDisableTools)
    return served.bindTools(tools, { tool_choice: 'none' });
  const options =
    disableToolCalling !== true && isOpenAILike(provider)
      ? getToolCallOptions(clientOptions)
      : undefined;
  if (!options) return served.bindTools(tools);
  return served.bindTools(tools, options);
}

type ToolCallOptions = Pick<
  ChatOpenAICallOptions,
  'tool_choice' | 'parallel_tool_calls'
>;

/**
 * Reads `tool_choice` and `parallel_tool_calls` from OpenAI-compatible client
 * options. `ChatOpenAI` only honors them as call options, so constructor
 * fields would otherwise be dropped from the request.
 */
function getToolCallOptions(
  clientOptions: unknown
): ToolCallOptions | undefined {
  if (clientOptions == null || typeof clientOptions !== 'object') return;
  const { tool_choice: choice, parallel_tool_calls: parallel } =
    clientOptions as Record<string, unknown>;
  const options: ToolCallOptions = {};
  if (
    typeof choice === 'string' ||
    (choice != null && typeof choice === 'object' && !Array.isArray(choice))
  )
    options.tool_choice = choice as ToolCallOptions['tool_choice'];
  if (typeof parallel === 'boolean') options.parallel_tool_calls = parallel;
  return Object.keys(options).length > 0 ? options : undefined;
}

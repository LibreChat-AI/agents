import type { RunnableConfig } from '@langchain/core/runnables';
import type { BaseMessage } from '@langchain/core/messages';
import type { ToolFileDestination } from '@/messages/toolFiles';
import type * as t from '@/types';
import {
  carriesToolFiles,
  resolveToolFileDestination,
} from '@/messages/toolFiles';
import { usesNativeOpenAIResponses } from '@/llm/prepareProviderRequest';
import { initializeModel } from '@/llm/init';
import { isOpenAILike } from '@/utils/llm';

/**
 * Who will read the tool-result files of a history. Pruning asks before the
 * serving model exists, yet only a model knows whether it uses the Responses
 * API, so a history with files builds one to ask.
 */
export function resolveServingToolFiles({
  messages,
  provider,
  clientOptions,
  getOverride,
  getTools,
  config,
}: {
  messages: BaseMessage[];
  provider: t.ProviderName;
  clientOptions?: t.ClientOptions;
  getOverride?: () => t.ChatModel | undefined;
  getTools?: () => t.GraphTools | undefined;
  config?: RunnableConfig;
}): ToolFileDestination {
  if (!isOpenAILike(provider) || !messages.some(carriesToolFiles)) {
    return resolveToolFileDestination(provider, false);
  }
  try {
    const model =
      getOverride?.() ??
      initializeModel({ provider, clientOptions, tools: getTools?.() });
    return resolveToolFileDestination(
      provider,
      usesNativeOpenAIResponses(model, provider, config)
    );
  } catch {
    /** The model call itself reports a model that cannot be built. */
    return resolveToolFileDestination(provider, false);
  }
}

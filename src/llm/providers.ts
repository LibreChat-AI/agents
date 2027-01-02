import type { BaseChatModel } from '@langchain/core/language_models/chat_models';
import type { ProviderModelConstructor, ProviderName } from '@/types';
import type { StrictAlternationTarget } from '@/llm/endpointUrls';
import type { ProviderFamily } from '../provider-registration';
import {
  getRegisteredChatModelClass,
  providerRequiresStrictAlternation,
  registerBuiltInProviderLoader,
} from '@/llm/providerRegistry';
import { isCustomProviderEndpoint } from '@/llm/endpointUrls';
import { requireInternalModule } from '@/lazyRequire';
import { Providers } from '@/common';

/**
 * Built-in provider SDKs load on first model request, not at import time: eagerly
 * importing every provider cost hundreds of milliseconds of boot in hosts that
 * configure one or two of them. `createRequire` keeps resolution synchronous and
 * correct from both the CJS and ESM builds.
 */

type ProviderModelClass = new (config: never) => BaseChatModel;

type BuiltInProviderTraits = {
  family: ProviderFamily;
  manualToolStream?: boolean;
  strictAlternation?: boolean;
};

function initializeBuiltInProvider(
  provider: Providers,
  loadModel: () => ProviderModelClass,
  traits: BuiltInProviderTraits
): void {
  registerBuiltInProviderLoader({
    provider,
    loadModel,
    ...traits,
  });
}

const fromOpenAI = (name: string) => (): ProviderModelClass =>
  requireInternalModule<Record<string, ProviderModelClass>>('llm/openai/index')[
    name
  ];

initializeBuiltInProvider(Providers.XAI, fromOpenAI('ChatXAI'), {
  family: 'openai',
});
initializeBuiltInProvider(Providers.OPENAI, fromOpenAI('ChatOpenAI'), {
  family: 'openai',
});
initializeBuiltInProvider(Providers.AZURE, fromOpenAI('AzureChatOpenAI'), {
  family: 'openai',
});
initializeBuiltInProvider(
  Providers.VERTEXAI,
  () =>
    requireInternalModule<typeof import('@/llm/vertexai')>('llm/vertexai/index')
      .ChatVertexAI,
  { family: 'google', strictAlternation: true }
);
initializeBuiltInProvider(Providers.DEEPSEEK, fromOpenAI('ChatDeepSeek'), {
  family: 'openai',
  strictAlternation: true,
});
const loadMistral = (): ProviderModelClass =>
  requireInternalModule<typeof import('@/llm/mistral')>('llm/mistral/index')
    .CustomChatMistralAI;
initializeBuiltInProvider(Providers.MISTRALAI, loadMistral, {
  family: 'mistral',
  strictAlternation: true,
});
initializeBuiltInProvider(Providers.MISTRAL, loadMistral, {
  family: 'mistral',
  strictAlternation: true,
});
initializeBuiltInProvider(
  Providers.ANTHROPIC,
  () =>
    requireInternalModule<typeof import('@/llm/anthropic')>(
      'llm/anthropic/index'
    ).CustomAnthropic,
  { family: 'anthropic', manualToolStream: true }
);
initializeBuiltInProvider(
  Providers.OPENROUTER,
  () =>
    requireInternalModule<typeof import('@/llm/openrouter')>(
      'llm/openrouter/index'
    ).ChatOpenRouter,
  { family: 'openai', strictAlternation: true }
);
initializeBuiltInProvider(
  Providers.BEDROCK,
  () =>
    requireInternalModule<typeof import('@/llm/bedrock')>('llm/bedrock/index')
      .CustomChatBedrockConverse,
  { family: 'bedrock', manualToolStream: true, strictAlternation: true }
);
initializeBuiltInProvider(
  Providers.GOOGLE,
  () =>
    requireInternalModule<typeof import('@/llm/google')>('llm/google/index')
      .CustomChatGoogleGenerativeAI,
  { family: 'google', strictAlternation: true }
);
initializeBuiltInProvider(Providers.MOONSHOT, fromOpenAI('ChatMoonshot'), {
  family: 'generic',
  strictAlternation: true,
});

export const getChatModelClass = <P extends ProviderName>(
  provider: P
): ProviderModelConstructor<P> => getRegisteredChatModelClass(provider);

/**
 * True when consecutive user turns must be coalesced for this provider call:
 * either the provider is registered with strict alternation, or a tolerant
 * provider (OpenAI, Azure, Anthropic, xAI) is routed to a custom base URL or
 * proxy whose backend may enforce strict role alternation.
 */
export function requiresStrictAlternation(
  provider: ProviderName,
  target?: StrictAlternationTarget
): boolean {
  return (
    providerRequiresStrictAlternation(provider) ||
    isCustomProviderEndpoint(provider, target)
  );
}

export {
  getProviderFamily,
  providerRequiresStrictAlternation,
  providerUsesManualToolStream,
  registerProvider,
} from '@/llm/providerRegistry';
export type { StrictAlternationTarget } from '@/llm/endpointUrls';
export type {
  ProviderFamily,
  ProviderRegistrationOptions,
} from '../provider-registration';

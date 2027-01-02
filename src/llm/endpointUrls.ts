import type { ProviderName } from '@/types';
import { Providers } from '@/common';

const OFFICIAL_OPENAI_HOSTNAME = 'api.openai.com';
const OFFICIAL_ANTHROPIC_HOSTNAME = 'api.anthropic.com';
const OFFICIAL_XAI_HOSTNAME = 'api.x.ai';

const OPENAI_FIRST_PARTY_ALTERNATION_HOSTS = new Set([
  'api.openai.com',
  'eu.api.openai.com',
  'us.api.openai.com',
]);

const AZURE_FIRST_PARTY_HOST_SUFFIXES = [
  '.openai.azure.com',
  '.cognitiveservices.azure.com',
  '.api.cognitive.microsoft.com',
] as const;

/**
 * First-party Azure OpenAI host suffixes for alternation joining only.
 * Includes US Government and China clouds. `*.services.ai.azure.com` (Azure AI
 * Foundry) serves models of many makers (Mistral, Llama, DeepSeek, etc.) that
 * enforce strict role alternation, so it is intentionally excluded here and
 * stays joined.
 */
const AZURE_FIRST_PARTY_ALTERNATION_HOST_SUFFIXES = [
  '.openai.azure.com',
  '.openai.azure.us',
  '.openai.azure.cn',
  '.cognitiveservices.azure.com',
  '.api.cognitive.microsoft.com',
] as const;

interface EndpointConfigLike {
  baseURL?: unknown;
  baseUrl?: unknown;
}

interface EndpointModelLike {
  bound?: unknown;
  last?: unknown;
  steps?: unknown[];
  clientConfig?: EndpointConfigLike;
  configuration?: EndpointConfigLike;
  clientOptions?: EndpointConfigLike;
  azureOpenAIBasePath?: unknown;
  azureOpenAIEndpoint?: unknown;
  apiUrl?: unknown;
  anthropicApiUrl?: unknown;
  baseUrl?: unknown;
  hasHostClient?: unknown;
  createClient?: unknown;
  includeReasoningContent?: unknown;
  completions?: { includeReasoningContent?: unknown };
  fields?: { includeReasoningContent?: unknown };
}

export interface StrictAlternationTarget {
  model?: unknown;
  clientOptions?: unknown;
}

function readNonEmptyString(value: unknown): string | undefined {
  return typeof value === 'string' && value !== '' ? value : undefined;
}

function isOfficialHttpsHost(
  effectiveBaseURL: string | null | undefined,
  officialHost: string
): boolean {
  if (effectiveBaseURL == null || effectiveBaseURL === '') {
    return true;
  }
  let parsed: URL;
  try {
    parsed = new URL(effectiveBaseURL);
  } catch {
    return false;
  }
  return (
    parsed.protocol === 'https:' &&
    parsed.hostname === officialHost &&
    parsed.port === ''
  );
}

/**
 * True when an OpenAI client targets official `https://api.openai.com` on the
 * default port (or leaves the base URL unset with no non-official
 * `OPENAI_BASE_URL`). Custom hosts, proxies, non-default ports, and
 * unparseable URLs return `false`.
 */
export function isOfficialOpenAIBaseURL(
  baseURL: string | null | undefined
): boolean {
  const effectiveBaseURL =
    baseURL != null && baseURL !== '' ? baseURL : process.env.OPENAI_BASE_URL;
  return isOfficialHttpsHost(effectiveBaseURL, OFFICIAL_OPENAI_HOSTNAME);
}

/**
 * True when an Azure OpenAI client resolves to an instance-name endpoint or a
 * first-party `*.openai.azure.com`, `*.cognitiveservices.azure.com`, or
 * `*.api.cognitive.microsoft.com` base path. A custom `clientConfig.baseURL`
 * or a non-Azure `azureOpenAIBasePath` (such as Azure AI Foundry serverless
 * endpoints or proxies) returns `false`.
 */
export function isFirstPartyAzureEndpoint(args: {
  baseURL: string | null | undefined;
  azureOpenAIBasePath: string | undefined;
}): boolean {
  if (args.baseURL != null && args.baseURL !== '') {
    return false;
  }
  if (args.azureOpenAIBasePath == null || args.azureOpenAIBasePath === '') {
    return true;
  }
  let parsed: URL;
  try {
    parsed = new URL(args.azureOpenAIBasePath);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'https:') {
    return false;
  }
  return AZURE_FIRST_PARTY_HOST_SUFFIXES.some((suffix) =>
    parsed.hostname.endsWith(suffix)
  );
}

/**
 * True when an Anthropic client targets official `https://api.anthropic.com`
 * on the default port (or leaves the URL unset with no non-official
 * `ANTHROPIC_BASE_URL`).
 */
export function isOfficialAnthropicBaseURL(
  baseURL: string | null | undefined,
  options?: { ignoreEnv?: boolean }
): boolean {
  let effectiveBaseURL: string | undefined;
  if (baseURL != null && baseURL !== '') {
    effectiveBaseURL = baseURL;
  } else if (options?.ignoreEnv !== true) {
    effectiveBaseURL = process.env.ANTHROPIC_BASE_URL;
  }
  return isOfficialHttpsHost(effectiveBaseURL, OFFICIAL_ANTHROPIC_HOSTNAME);
}

/** True when an xAI client targets official `https://api.x.ai` on the default port. */
export function isOfficialXAIBaseURL(
  baseURL: string | null | undefined
): boolean {
  return isOfficialHttpsHost(baseURL, OFFICIAL_XAI_HOSTNAME);
}

function asEndpointObject(value: unknown): EndpointModelLike | undefined {
  return value != null && typeof value === 'object'
    ? (value as EndpointModelLike)
    : undefined;
}

function unwrapServingModel(model: unknown): EndpointModelLike | undefined {
  const seen = new Set<unknown>();
  let current = asEndpointObject(model);
  for (let depth = 0; depth < 20 && current != null; depth++) {
    if (seen.has(current)) {
      return current;
    }
    seen.add(current);
    const next =
      current.bound ??
      current.last ??
      (Array.isArray(current.steps)
        ? current.steps[current.steps.length - 1]
        : undefined);
    const unwrapped = asEndpointObject(next);
    if (unwrapped == null) {
      return current;
    }
    current = unwrapped;
  }
  return current;
}

function resolveOpenAIBaseURL(
  model: EndpointModelLike | undefined,
  options: EndpointModelLike | undefined
): string | undefined {
  return (
    readNonEmptyString(model?.clientConfig?.baseURL) ??
    readNonEmptyString(model?.configuration?.baseURL) ??
    readNonEmptyString(model?.baseUrl) ??
    readNonEmptyString(options?.configuration?.baseURL) ??
    readNonEmptyString(options?.clientConfig?.baseURL) ??
    readNonEmptyString(options?.baseUrl)
  );
}

function normalizeAlternationHostname(hostname: string): string {
  return hostname.endsWith('.') ? hostname.slice(0, -1) : hostname;
}

function isFirstPartyAlternationHttpsHost(
  effectiveBaseURL: string | null | undefined,
  matchesHost: (normalizedHost: string) => boolean
): boolean {
  if (effectiveBaseURL == null || effectiveBaseURL === '') {
    return true;
  }
  let parsed: URL;
  try {
    parsed = new URL(effectiveBaseURL);
  } catch {
    return false;
  }
  if (parsed.protocol !== 'https:' || parsed.port !== '') {
    return false;
  }
  return matchesHost(normalizeAlternationHostname(parsed.hostname));
}

function isFirstPartyOpenAIAlternationURL(
  baseURL: string | null | undefined
): boolean {
  const effectiveBaseURL =
    baseURL != null && baseURL !== '' ? baseURL : process.env.OPENAI_BASE_URL;
  return isFirstPartyAlternationHttpsHost(effectiveBaseURL, (host) =>
    OPENAI_FIRST_PARTY_ALTERNATION_HOSTS.has(host)
  );
}

/**
 * Alternation-only Azure endpoint check. Unlike {@link isFirstPartyAzureEndpoint}
 * (which gates OpenAI sequential tool-call stamping and rejects any non-empty
 * `baseURL`), this follows the Azure client's `getEndpoint` precedence
 * (`azureOpenAIBasePath` -> `azureOpenAIEndpoint` -> `baseURL`) and tests the
 * resolved URL's hostname (for example, LibreChat sets `configuration.baseURL`
 * to `https://<instance>.openai.azure.com/openai/v1` for the Azure Responses
 * API). `*.services.ai.azure.com` (Azure AI Foundry) serves models from many
 * makers and intentionally returns `false` so adjacent user turns stay joined.
 */
function isFirstPartyAzureAlternationEndpoint(args: {
  azureOpenAIBasePath: string | undefined;
  azureOpenAIEndpoint: string | undefined;
  baseURL: string | null | undefined;
}): boolean {
  const effectiveURL =
    readNonEmptyString(args.azureOpenAIBasePath) ??
    readNonEmptyString(args.azureOpenAIEndpoint) ??
    readNonEmptyString(args.baseURL);
  return isFirstPartyAlternationHttpsHost(effectiveURL, (host) =>
    AZURE_FIRST_PARTY_ALTERNATION_HOST_SUFFIXES.some(
      (suffix) => host.endsWith(suffix) && host.length > suffix.length
    )
  );
}

function isFirstPartyAnthropicAlternationURL(
  baseURL: string | null | undefined,
  options?: { ignoreEnv?: boolean }
): boolean {
  let effectiveBaseURL: string | undefined;
  if (baseURL != null && baseURL !== '') {
    effectiveBaseURL = baseURL;
  } else if (options?.ignoreEnv !== true) {
    effectiveBaseURL = process.env.ANTHROPIC_BASE_URL;
  }
  return isFirstPartyAlternationHttpsHost(
    effectiveBaseURL,
    (host) => host === OFFICIAL_ANTHROPIC_HOSTNAME
  );
}

function isFirstPartyXAIAlternationURL(
  baseURL: string | null | undefined
): boolean {
  return isFirstPartyAlternationHttpsHost(
    baseURL,
    (host) => host === OFFICIAL_XAI_HOSTNAME
  );
}

/**
 * True when a normally tolerant provider (OpenAI, Azure, Anthropic, xAI) is
 * pointed at a non-first-party base URL or proxy. Custom endpoints (vLLM,
 * Ollama, llama.cpp, LiteLLM, Azure AI Foundry serverless, gateways) can serve
 * models whose chat templates reject consecutive user turns.
 */
export function isCustomProviderEndpoint(
  provider: ProviderName,
  target?: StrictAlternationTarget
): boolean {
  const model = unwrapServingModel(target?.model);
  const options = asEndpointObject(target?.clientOptions);

  if (provider === Providers.OPENAI) {
    return !isFirstPartyOpenAIAlternationURL(
      resolveOpenAIBaseURL(model, options)
    );
  }

  if (provider === Providers.AZURE) {
    const azureOpenAIBasePath =
      readNonEmptyString(model?.azureOpenAIBasePath) ??
      readNonEmptyString(options?.azureOpenAIBasePath) ??
      readNonEmptyString(process.env.AZURE_OPENAI_BASE_PATH);
    const azureOpenAIEndpoint =
      readNonEmptyString(model?.azureOpenAIEndpoint) ??
      readNonEmptyString(options?.azureOpenAIEndpoint) ??
      readNonEmptyString(process.env.AZURE_OPENAI_ENDPOINT);
    const baseURL = resolveOpenAIBaseURL(model, options);
    return !isFirstPartyAzureAlternationEndpoint({
      azureOpenAIBasePath,
      azureOpenAIEndpoint,
      baseURL,
    });
  }

  if (provider === Providers.ANTHROPIC) {
    const baseURL =
      readNonEmptyString(model?.apiUrl) ??
      readNonEmptyString(model?.clientOptions?.baseURL) ??
      readNonEmptyString(options?.anthropicApiUrl) ??
      readNonEmptyString(options?.clientOptions?.baseURL);
    const hasHostClient =
      model?.hasHostClient === true ||
      typeof options?.createClient === 'function';
    return !isFirstPartyAnthropicAlternationURL(baseURL, {
      ignoreEnv: hasHostClient,
    });
  }

  if (provider === Providers.XAI) {
    return !isFirstPartyXAIAlternationURL(resolveOpenAIBaseURL(model, options));
  }

  return false;
}

/**
 * True when the model or its client options replay `reasoning_content` on
 * assistant turns during tool loops (`includeReasoningContent: true`).
 */
export function usesReasoningContentReplay(
  target?: StrictAlternationTarget
): boolean {
  const model = unwrapServingModel(target?.model);
  const options = asEndpointObject(target?.clientOptions);
  return (
    model?.includeReasoningContent === true ||
    model?.completions?.includeReasoningContent === true ||
    model?.fields?.includeReasoningContent === true ||
    options?.includeReasoningContent === true
  );
}

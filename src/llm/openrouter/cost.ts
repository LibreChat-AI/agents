import type { BaseMessage } from '@langchain/core/messages';
import type { ProviderCost } from '@/llm/providerCost';

export interface OpenRouterMetadata {
  provider?: string;
  provider_cost?: ProviderCost;
  usage?: OpenRouterUsage;
}

interface OpenRouterUsage {
  cost?: number;
  is_byok?: boolean;
  cost_details?: {
    upstream_inference_cost?: number;
    upstream_inference_prompt_cost?: number;
    upstream_inference_completions_cost?: number;
    upstream_inference_input_cost?: number;
    upstream_inference_output_cost?: number;
  };
}

function isAmount(value?: number): value is number {
  return value != null && Number.isFinite(value) && value >= 0;
}

/** Only BYOK users pay the upstream charge in addition to OpenRouter's fee. */
export function attachOpenRouterCost(
  message: BaseMessage,
  generationId = message.id,
  servedProvider?: string
): void {
  const metadata = message.response_metadata as OpenRouterMetadata;
  const { usage } = metadata;
  servedProvider ??= metadata.provider;
  if (!isAmount(usage?.cost)) return;
  if (usage.is_byok != null && typeof usage.is_byok !== 'boolean') return;
  const details = usage.cost_details;
  const upstream =
    usage.is_byok === true ? details?.upstream_inference_cost : 0;
  if (!isAmount(upstream)) return;
  const totalUSD = usage.cost + upstream;
  if (!Number.isFinite(totalUSD)) return;
  const inputUSD =
    details?.upstream_inference_prompt_cost ??
    details?.upstream_inference_input_cost;
  const outputUSD =
    details?.upstream_inference_completions_cost ??
    details?.upstream_inference_output_cost;
  metadata.provider_cost = {
    source: 'openrouter',
    totalUSD,
    ...(isAmount(inputUSD) && { inputUSD }),
    ...(isAmount(outputUSD) && { outputUSD }),
    ...(typeof usage.is_byok === 'boolean' && { isByok: usage.is_byok }),
    ...(generationId != null && generationId !== '' && { generationId }),
    ...(typeof servedProvider === 'string' &&
      servedProvider !== '' && { servedProvider }),
  };
}

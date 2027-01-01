import { z } from 'zod';
import type { BaseMessage } from '@langchain/core/messages';

const amount = z.number().nonnegative();
const providerCost = z.object({
  source: z.literal('openrouter'),
  totalUSD: amount,
  inputUSD: amount.optional(),
  outputUSD: amount.optional(),
  isByok: z.boolean().optional(),
  generationId: z.string().optional(),
  servedProvider: z.string().optional(),
});

/** USD spent on one request, including any separately billed upstream charge. */
export type ProviderCost = z.infer<typeof providerCost>;

/** Only pass the public cost fields to host callbacks and traces. */
export function getProviderCost(
  message?: Partial<BaseMessage>
): ProviderCost | undefined {
  const metadata = message?.response_metadata as
    | { provider_cost?: ProviderCost }
    | undefined;
  const cost = metadata?.provider_cost;
  return cost == null ? undefined : providerCost.safeParse(cost).data;
}

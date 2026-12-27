import { stampRetryable } from '@langchain/core/errors';
import {
  AsyncCaller,
  parseRetryAfterMs,
} from '@langchain/core/utils/async_caller';
import type { ErrorDetails } from '@google/generative-ai';

/** The longest wait LangChain's caller accepts before it gives up on a 429. */
export const LONGEST_WAIT_MS = 60_000;
const RETRY_INFO = 'type.googleapis.com/google.rpc.RetryInfo';
const QUOTA_FAILURE = 'type.googleapis.com/google.rpc.QuotaFailure';
const DAY_QUOTA = /per_?day|daily/i;
const MINUTE_QUOTA = /per_?minute/i;
/** A protobuf `Duration` as JSON writes it, such as `40s` or `0.5s`. */
const DURATION = /^(\d+(?:\.\d+)?)s$/;
/** Refusals no wait clears: no money left, or a plan without the model. */
const SPENT =
  /\bspend(?:ing)?\s+cap\b|credits?\s+(?:are\s+|is\s+)?depleted|\blimit:\s*0(?![\d.])/i;

export interface GoogleRefusal {
  message?: string;
  details?: ErrorDetails[];
}

/** A quota violation or a retry delay, out of `google.rpc` error details. */
type RefusalDetail = ErrorDetails & {
  retryDelay?: string;
  violations?: QuotaViolation[];
};

type QuotaViolation = { quotaId?: string; quotaValue?: string | number };

function violations(details: ErrorDetails[] | undefined): QuotaViolation[] {
  if (!Array.isArray(details)) return [];
  return (details as RefusalDetail[])
    .filter((detail) => detail['@type'] === QUOTA_FAILURE)
    .flatMap((detail) => detail.violations ?? []);
}

function bodyDelay(details: ErrorDetails[] | undefined): string | undefined {
  if (!Array.isArray(details)) return undefined;
  const delay = (details as RefusalDetail[]).find(
    (detail) => detail['@type'] === RETRY_INFO
  )?.retryDelay;
  return typeof delay === 'string' ? DURATION.exec(delay)?.[1] : undefined;
}

/**
 * Whether no wait clears a refusal: a daily quota, which Google may still answer
 * with a short delay, or an account or plan with nothing left.
 */
export function isSpent(refusal: GoogleRefusal | undefined): boolean {
  if (SPENT.test(refusal?.message ?? '')) return true;
  return violations(refusal?.details).some(
    ({ quotaId, quotaValue }) =>
      DAY_QUOTA.test(quotaId ?? '') || String(quotaValue) === '0'
  );
}

/**
 * The `retry-after` value a Google 429 stands for: the header, else the delay
 * its body carries (`google.rpc.RetryInfo`). `undefined` when Google names no
 * wait, or when waiting cannot help.
 */
export function retryAfter(
  refusal: GoogleRefusal | undefined,
  header?: string | null
): string | undefined {
  if (isSpent(refusal)) return undefined;
  if (header != null && parseRetryAfterMs(header) !== undefined) return header;
  return bodyDelay(refusal?.details);
}

class DefaultCaller extends AsyncCaller {
  static readonly handler = new DefaultCaller({}).onFailedAttempt;
}

type TransportError = {
  message: string;
  status?: number;
  headers?: { 'retry-after'?: string };
  errorDetails?: ErrorDetails[];
  retryAfterMs?: number;
};

/**
 * LangChain's own handling, with two cases of Google's. It words a per-minute
 * limit as "You exceeded your current quota", which LangChain reads as spent
 * money and never repeats, though the quota ids say it clears on its own. And a
 * spent refusal whose sentence still says when to try again is not repeated.
 */
export function retryGoogleFailure(error: unknown): void {
  const failure = error as TransportError;
  const wait = parseRetryAfterMs(failure.headers?.['retry-after']);
  const ids = violations(failure.errorDetails).map(
    (violation) => violation.quotaId ?? ''
  );
  if (
    failure.status === 429 &&
    wait !== undefined &&
    wait <= LONGEST_WAIT_MS &&
    ids.length > 0 &&
    ids.every((id) => MINUTE_QUOTA.test(id))
  ) {
    failure.retryAfterMs = wait;
    stampRetryable(failure, true);
    return;
  }
  DefaultCaller.handler?.(error);
  const refusal = {
    message: failure.message,
    details: failure.errorDetails,
  };
  if (failure.status === 429 && isSpent(refusal)) throw failure;
}

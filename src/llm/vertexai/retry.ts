import { failedAttemptHandler } from '@langchain/google-common/utils';
import { parseRetryAfterMs } from '@langchain/core/utils/async_caller';
import type { GoogleRefusal } from '@/llm/google/retry';
import { LONGEST_WAIT_MS, isSpent, retryAfter } from '@/llm/google/retry';

/** How `@langchain/google-common` words a refusal, with the response body appended. */
const VERTEX_BODY = /^Google request failed with status code 429: /;

function vertexRefusal(message: string): GoogleRefusal | undefined {
  if (!VERTEX_BODY.test(message)) return undefined;
  try {
    const body = JSON.parse(message.replace(VERTEX_BODY, ''));
    return (Array.isArray(body) ? body[0] : body)?.error;
  } catch {
    return undefined;
  }
}

type VertexError = Error & {
  response?: { status?: number; headers?: Headers };
  retryAfterMs?: number;
};

/**
 * Vertex repeats a 429 by `@langchain/google-common`'s own rules. Those stay,
 * except that a spent refusal is not repeated, and a wait Google names is
 * honored, or ends the attempts when it is longer than LangChain waits
 * elsewhere. A service account's error carries no body, only the headers.
 */
export function retryVertexFailure(error: unknown): void {
  failedAttemptHandler(error);
  const failure = error as VertexError;
  if (failure.response?.status !== 429) return;
  Object.assign(failure, { lc_error_code: 'MODEL_RATE_LIMIT' });
  const refusal = vertexRefusal(failure.message);
  if (isSpent(refusal)) throw failure;
  const wait = parseRetryAfterMs(
    retryAfter(refusal, failure.response.headers?.get('retry-after'))
  );
  if (wait === undefined) return;
  if (wait > LONGEST_WAIT_MS) throw failure;
  failure.retryAfterMs = wait;
}

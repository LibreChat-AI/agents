import type { BaseMessage } from '@langchain/core/messages';

/** Where a model response carries its dropped-thinking summary until `attemptInvoke` reports it. */
export const DROPPED_THINKING_KEY = 'dropped_thinking';
/**
 * The summary from a stream's last `message_delta`. It has its own key because LangChain merges
 * two values under one key, and this one replaces the first.
 */
export const FINAL_DROPPED_THINKING_KEY = 'final_dropped_thinking';

/** Langfuse generation metadata. Both values are scalars, so they can be filtered there. */
export const DROPPED_THINKING_COUNT_METADATA = 'droppedThinkingBlocks';
export const DROPPED_THINKING_REASONS_METADATA = 'droppedThinkingReasons';

const REASONS: readonly string[] = [
  'model_binding_mismatch',
  'organization_binding_mismatch',
  'prefix_binding_mismatch',
];
const PATH = /^[\w.]{1,128}$/;
const SUMMARY_KEYS: readonly string[] = [
  'count',
  'reasons',
  'firstPath',
  'model',
];

/** Holds no content: a count, known reasons, and a position in the request. */
export type DroppedThinking = {
  count: number;
  reasons: string[];
  firstPath?: string;
  /** Set only when another model took over mid-stream. */
  model?: string;
};

/**
 * Summarizes Anthropic's `input_transformations`. Entries of an unknown type or reason are
 * ignored, as Anthropic asks. Returns `undefined` when the response has no such list.
 */
export function summarizeDroppedThinking(
  transformations: unknown
): DroppedThinking | undefined {
  if (!Array.isArray(transformations)) {
    return undefined;
  }
  const summary: DroppedThinking = { count: 0, reasons: [] };
  for (const entry of transformations as unknown[]) {
    if (entry == null || typeof entry !== 'object') {
      continue;
    }
    const { type, reason, path } = entry as Record<string, unknown>;
    if (
      type !== 'thinking_dropped' ||
      typeof reason !== 'string' ||
      !REASONS.includes(reason)
    ) {
      continue;
    }
    summary.count++;
    if (!summary.reasons.includes(reason)) {
      summary.reasons.push(reason);
    }
    if (
      summary.firstPath == null &&
      typeof path === 'string' &&
      PATH.test(path)
    ) {
      summary.firstPath = path;
    }
  }
  return summary;
}

export function isDroppedThinking(value: unknown): value is DroppedThinking {
  if (value == null || typeof value !== 'object' || Array.isArray(value)) {
    return false;
  }
  const { count, reasons, firstPath, model } = value as Record<string, unknown>;
  return (
    Object.keys(value).every((key) => SUMMARY_KEYS.includes(key)) &&
    Number.isSafeInteger(count) &&
    (count as number) >= 0 &&
    Array.isArray(reasons) &&
    reasons.every((reason) => REASONS.includes(reason as string)) &&
    (firstPath == null ||
      (typeof firstPath === 'string' && PATH.test(firstPath))) &&
    (model == null || typeof model === 'string')
  );
}

/** What the provider dropped for this response, or `undefined` when it dropped nothing. */
export function getDroppedThinking(
  message: BaseMessage | undefined
): DroppedThinking | undefined {
  const kwargs = message?.additional_kwargs;
  const summary =
    kwargs?.[FINAL_DROPPED_THINKING_KEY] ?? kwargs?.[DROPPED_THINKING_KEY];
  if (!isDroppedThinking(summary) || summary.count === 0) {
    return undefined;
  }
  const model = summary.model ?? kwargs?.model;
  return typeof model === 'string' ? { ...summary, model } : summary;
}

/** Keeps the summary out of graph state, and so out of anything stored or sent again. */
export function removeDroppedThinking(message: BaseMessage): void {
  // A host's own model can return a message without this record.
  const kwargs = message.additional_kwargs as
    | BaseMessage['additional_kwargs']
    | undefined;
  if (
    kwargs == null ||
    !(DROPPED_THINKING_KEY in kwargs || FINAL_DROPPED_THINKING_KEY in kwargs)
  ) {
    return;
  }
  const {
    [DROPPED_THINKING_KEY]: _dropped,
    [FINAL_DROPPED_THINKING_KEY]: _final,
    ...rest
  } = kwargs;
  message.additional_kwargs = rest;
  message.lc_kwargs.additional_kwargs = rest;
}

export function getDroppedThinkingMetadata(
  message: BaseMessage | undefined
): Record<string, string | number> | undefined {
  const dropped = getDroppedThinking(message);
  return dropped == null
    ? undefined
    : {
      [DROPPED_THINKING_COUNT_METADATA]: dropped.count,
      [DROPPED_THINKING_REASONS_METADATA]: [...dropped.reasons]
        .sort()
        .join(','),
    };
}

/** What this package wrote on each span. Nothing a caller supplies is ever added here. */
const recorded = new WeakMap<object, Record<string, string | number>>();

export function markDroppedThinkingMetadata(
  span: object,
  metadata: Record<string, string | number>
): void {
  recorded.set(span, metadata);
}

/**
 * Whether an exported metadata entry is the one this package wrote on this span. The name and the
 * look of the value are not enough: a caller or a tool can use the same name.
 */
export function isDroppedThinkingMetadata(
  span: object,
  key: string,
  value: unknown
): boolean {
  const written = recorded.get(span);
  return (
    written != null &&
    Object.hasOwn(written, key) &&
    String(value).replace(/^"|"$/g, '') === String(written[key])
  );
}

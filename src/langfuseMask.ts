import { LangfuseOtelSpanAttributes } from '@langfuse/tracing';
import type { ReadableSpan } from '@opentelemetry/sdk-trace-base';
import type { AttributeValue } from '@opentelemetry/api';
import type { JsonValue } from '@/session/types';
import type * as t from '@/types';
import { isDroppedThinkingMetadata } from '@/llm/droppedThinking';

const A = LangfuseOtelSpanAttributes;

/** Text or JSON a run produced. Every key, string and number in it is masked. */
const SCANNED = new Set<string>([
  A.OBSERVATION_INPUT,
  A.OBSERVATION_OUTPUT,
  A.TRACE_INPUT,
  A.TRACE_OUTPUT,
  A.OBSERVATION_METADATA,
  A.TRACE_METADATA,
  A.OBSERVATION_MODEL_PARAMETERS,
  A.OBSERVATION_SKILLS_AVAILABLE,
  A.OBSERVATION_PROMPT_NAME,
  A.TRACE_NAME,
]);

/** Failure text. Nothing bounds what an error embeds, so it is never scanned. */
const REPLACED = new Set<string>([A.OBSERVATION_STATUS_MESSAGE]);

/** Operational values and host-owned identity, exported as configured. */
const KEPT = new Set<string>([
  A.TRACE_USER_ID,
  A.TRACE_SESSION_ID,
  A.TRACE_TAGS,
  A.TRACE_PUBLIC,
  A.TRACE_COMPAT_USER_ID,
  A.TRACE_COMPAT_SESSION_ID,
  A.OBSERVATION_TYPE,
  A.OBSERVATION_LEVEL,
  A.OBSERVATION_COMPLETION_START_TIME,
  A.OBSERVATION_MODEL,
  A.OBSERVATION_USAGE_DETAILS,
  A.OBSERVATION_COST_DETAILS,
  A.OBSERVATION_PROMPT_VERSION,
  A.ENVIRONMENT,
  A.RELEASE,
  A.VERSION,
  A.AS_ROOT,
  A.IS_APP_ROOT,
]);

/** Metadata also rides flattened, one attribute per entry. */
const METADATA_PREFIX = `${A.OBSERVATION_METADATA}.`;
const FLATTENED = [METADATA_PREFIX, `${A.TRACE_METADATA}.`];

/** Content blocks that carry media, which no text scan can read. */
const MEDIA = new Set([
  'audio',
  'base64',
  'document',
  'file',
  'image',
  'image_url',
  'input_audio',
  'input_file',
  'input_image',
  'media',
  'video',
  'video_url',
]);

/** Provider fields that hold media without a typed block around them. */
const MEDIA_KEYS = new Set([
  'fileData',
  'file_data',
  'inlineData',
  'inline_data',
]);

/**
 * Encoded bytes, which a pattern cannot read: a data URI, or a run this long
 * with no space or punctuation in it, which prose never has.
 *
 * A data URI is recognized by its shape, not by a media type grammar: `data:`,
 * a header of URI characters and quoted parameter values, a comma, and then
 * every character a URI may hold, since header and payload can both be
 * percent-encoded text. Prose such as "data: 12 rows, more" has a space
 * before its comma and is left to the scan.
 */
const ENCODED = /[A-Za-z0-9+/_-]{128,}={0,2}/g;
const DATA_URI =
  /(?<![\w])data:(?:[\w\-.~:/?#[\]@!$&'()*+;=%]|"[^"\r\n]{0,128}"){0,512},[\w\-.~:/?#[\]@!$&'()*+,;=%]*/gi;
const CONTAINER = /^\s*[[{]/;

const EXCEPTION = 'exception';
const EXCEPTION_TYPE = 'exception.type';
const EXCEPTION_TEXT = ['exception.message', 'exception.stacktrace'];

/** Strings up to this length are masked once per span, however often they repeat. */
const MEMO = 256;
const DEPTH = 32;

type MutableSpan = ReadableSpan & {
  name: string;
};

type Scan = {
  mask: t.LangfuseTextMask;
  redaction: string;
  seen: Map<string, string>;
};

async function apply(value: string, scan: Scan): Promise<string> {
  try {
    const masked = await scan.mask(value);
    return typeof masked === 'string' ? masked : scan.redaction;
  } catch {
    return scan.redaction;
  }
}

function decoded(value: string, redaction: string): string {
  const stripped = value.replace(DATA_URI, () => redaction);
  return stripped.length < 128
    ? stripped
    : stripped.replace(ENCODED, () => redaction);
}

function container(value: string): JsonValue | undefined {
  if (!CONTAINER.test(value)) {
    return undefined;
  }
  try {
    const parsed: JsonValue = JSON.parse(value);
    return parsed != null && typeof parsed === 'object' ? parsed : undefined;
  } catch {
    return undefined;
  }
}

/**
 * A string that holds JSON is walked like any other structure, so escapes a
 * provider wrote into tool arguments (`é`, `\n`) are decoded before the
 * mask reads them.
 */
async function rewrite(
  value: string,
  scan: Scan,
  depth: number
): Promise<string> {
  const nested = container(value);
  if (nested === undefined) {
    return apply(decoded(value, scan.redaction), scan);
  }
  if (depth >= DEPTH) {
    return scan.redaction;
  }
  return JSON.stringify(await walk(nested, scan, depth + 1));
}

async function text(value: string, scan: Scan, depth: number): Promise<string> {
  if (value === '') {
    return value;
  }
  if (value.length > MEMO) {
    return rewrite(value, scan, depth);
  }
  const seen = scan.seen.get(value);
  if (seen != null) {
    return seen;
  }
  const masked = await rewrite(value, scan, depth);
  scan.seen.set(value, masked);
  return masked;
}

async function numeric(value: number, scan: Scan): Promise<number | string> {
  const raw = String(value);
  const masked = await text(raw, scan, DEPTH);
  return masked === raw ? value : masked;
}

function isMedia(value: { [key: string]: JsonValue }): boolean {
  return typeof value.type === 'string' && MEDIA.has(value.type);
}

async function walk(
  value: JsonValue,
  scan: Scan,
  depth: number
): Promise<JsonValue> {
  if (typeof value === 'string') {
    return text(value, scan, depth);
  }
  if (typeof value === 'number') {
    return numeric(value, scan);
  }
  if (value == null || typeof value === 'boolean') {
    return value;
  }
  if (depth >= DEPTH) {
    return scan.redaction;
  }
  if (Array.isArray(value)) {
    const items: JsonValue[] = [];
    for (const item of value) {
      items.push(await walk(item, scan, depth + 1));
    }
    return items;
  }
  if (isMedia(value)) {
    return { type: value.type, data: scan.redaction };
  }
  const entries: [string, JsonValue][] = [];
  for (const [key, item] of Object.entries(value)) {
    entries.push([
      await text(key, scan, depth),
      MEDIA_KEYS.has(key) ? scan.redaction : await walk(item, scan, depth + 1),
    ]);
  }
  return Object.fromEntries(entries);
}

function quoted(value: string): string | undefined {
  if (!value.startsWith('"')) {
    return undefined;
  }
  try {
    const parsed: JsonValue = JSON.parse(value);
    return typeof parsed === 'string' ? parsed : undefined;
  } catch {
    return undefined;
  }
}

/** Langfuse stores attribute values as JSON text; a bare string is JSON too. */
async function serialized(value: string, scan: Scan): Promise<string> {
  const inner = quoted(value);
  return inner === undefined
    ? text(value, scan, 0)
    : JSON.stringify(await text(inner, scan, 0));
}

async function attribute(
  value: AttributeValue | undefined,
  scan: Scan
): Promise<AttributeValue | undefined> {
  if (typeof value === 'string') {
    return serialized(value, scan);
  }
  if (typeof value === 'number') {
    return numeric(value, scan);
  }
  if (value == null || typeof value === 'boolean') {
    return value;
  }
  const items: string[] = [];
  for (const item of value) {
    items.push(await serialized(String(item), scan));
  }
  return items;
}

function flattened(key: string): string | undefined {
  return FLATTENED.find((prefix) => key.startsWith(prefix));
}

/** A count and known reason names this package wrote itself, so there is nothing to mask. */
function isKeptMetadata(span: MutableSpan, key: string): boolean {
  return (
    key.startsWith(METADATA_PREFIX) &&
    isDroppedThinkingMetadata(
      span,
      key.slice(METADATA_PREFIX.length),
      span.attributes[key]
    )
  );
}

/**
 * The part that needs no scan, done before the first await: whatever is not
 * classified is removed, and failure text is replaced.
 */
function close(
  span: MutableSpan,
  redaction: string,
  kept: ReadonlySet<string>
): string[] {
  const pending: string[] = [];
  for (const key of Object.keys(span.attributes)) {
    if (REPLACED.has(key)) {
      span.attributes[key] = redaction;
      continue;
    }
    if (isKeptMetadata(span, key)) {
      continue;
    }
    if (SCANNED.has(key) || flattened(key) != null) {
      pending.push(key);
      continue;
    }
    if (KEPT.has(key) || kept.has(key)) {
      continue;
    }
    delete span.attributes[key];
  }
  if (span.status.message != null && span.status.message !== '') {
    span.status.message = redaction;
  }
  span.events.splice(
    0,
    span.events.length,
    ...span.events.filter((event) => event.name === EXCEPTION)
  );
  for (const event of span.events) {
    const type = event.attributes?.[EXCEPTION_TYPE];
    event.attributes = {
      ...(typeof type === 'string' ? { [EXCEPTION_TYPE]: type } : {}),
      ...Object.fromEntries(
        EXCEPTION_TEXT.filter((key) => event.attributes?.[key] != null).map(
          (key) => [key, redaction]
        )
      ),
    };
  }
  for (const link of span.links) {
    link.attributes = {};
  }
  return pending;
}

async function scanSpan(
  span: MutableSpan,
  pending: string[],
  scan: Scan
): Promise<void> {
  for (const key of pending) {
    const value = await attribute(span.attributes[key], scan);
    const prefix = flattened(key);
    if (prefix == null) {
      span.attributes[key] = value;
      continue;
    }
    delete span.attributes[key];
    const name = await text(key.slice(prefix.length), scan, DEPTH);
    span.attributes[`${prefix}${name}`] = value;
  }
  for (const event of span.events) {
    const type = event.attributes?.[EXCEPTION_TYPE];
    if (event.attributes != null && typeof type === 'string') {
      event.attributes[EXCEPTION_TYPE] = await text(type, scan, DEPTH);
    }
  }
  span.name = await text(span.name, scan, DEPTH);
}

/** What a span exports when the scan itself fails: no content at all. */
function blank(span: MutableSpan, pending: string[], redaction: string): void {
  for (const key of pending) {
    if (flattened(key) != null) {
      delete span.attributes[key];
      continue;
    }
    span.attributes[key] = redaction;
  }
  for (const key of Object.keys(span.attributes)) {
    if (flattened(key) != null && !isKeptMetadata(span, key)) {
      delete span.attributes[key];
    }
  }
  for (const event of span.events) {
    delete event.attributes?.[EXCEPTION_TYPE];
  }
  span.name = redaction;
}

/**
 * Applies the `masked` policy to a span before export. Every attribute is in
 * one of three classes: scanned (each key, string and number goes through
 * `mask`), kept (operational values, and the host's own `kept` attributes),
 * or replaced whole (failure text, media, encoded bytes). An attribute in
 * none of them is removed, so one a later SDK adds cannot export unread.
 *
 * `mask` supplies the span's scan, which is called one value at a time, in
 * order, and whose result is the text exported. A value it throws on, or a
 * result that is not a string, becomes `redaction`. With no `mask`, one that
 * cannot be created, or a walk that fails, the span exports no content: every
 * scanned position, its name included, is replaced.
 */
export async function maskLangfuseSpan(
  span: ReadableSpan,
  mask: (() => t.LangfuseTextMask) | undefined,
  redaction: string,
  kept: ReadonlySet<string>
): Promise<void> {
  const mutable = span as MutableSpan;
  const pending = close(mutable, redaction, kept);
  if (mask == null) {
    blank(mutable, pending, redaction);
    return;
  }
  try {
    await scanSpan(mutable, pending, {
      mask: mask(),
      redaction,
      seen: new Map(),
    });
  } catch {
    blank(mutable, pending, redaction);
  }
}
